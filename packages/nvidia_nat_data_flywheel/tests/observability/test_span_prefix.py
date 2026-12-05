# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import json

import pytest

from nat.builder.context import ContextState
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.data_models.intermediate_step import IntermediateStep
from nat.data_models.intermediate_step import IntermediateStepPayload
from nat.data_models.intermediate_step import IntermediateStepType
from nat.data_models.intermediate_step import StreamEventData
from nat.data_models.intermediate_step import TraceMetadata
from nat.data_models.intermediate_step import UsageInfo
from nat.data_models.invocation_node import InvocationNode
from nat.data_models.span import Span
from nat.data_models.span import SpanContext
from nat.data_models.token_usage import TokenUsageBaseModel
from nat.plugins.data_flywheel.observability.exporter.dfw_exporter import DFWExporter
from nat.plugins.data_flywheel.observability.processor import SpanToDFWRecordProcessor
from nat.plugins.data_flywheel.observability.processor.trace_conversion.adapter.elasticsearch.openai_converter import (
    convert_langchain_openai,  # yapf: disable
)
from nat.plugins.data_flywheel.observability.processor.trace_conversion.trace_adapter_registry import (
    TraceAdapterRegistry,  # yapf: disable
)
from nat.plugins.data_flywheel.observability.schema.provider.openai_trace_source import OpenAITraceSource
from nat.plugins.data_flywheel.observability.schema.sink.elasticsearch.dfw_es_record import DFWESRecord

_MESSAGES = [{"type": "human", "content": "What is 2 + 2?"}]
_CHAT_RESPONSES = [{"message": {"content": "4", "response_metadata": {"finish_reason": "stop"}}}]


@pytest.fixture(autouse=True)
def openai_adapter_registered():
    """Register the OpenAI trace adapter, which other tests may have cleared from the registry."""
    was_registered = DFWESRecord in TraceAdapterRegistry.list_registered_types().get(OpenAITraceSource, {})
    TraceAdapterRegistry.register_adapter(OpenAITraceSource)(convert_langchain_openai)
    yield
    if not was_registered:
        TraceAdapterRegistry.unregister_adapter(OpenAITraceSource, DFWESRecord)


class _CapturingDFWExporter(DFWExporter):

    def __init__(self, **kwargs):
        super().__init__(export_contract=DFWESRecord, **kwargs)
        self.exported: list[dict] = []

    async def export_processed(self, item: dict | list[dict]) -> None:
        self.exported.extend(item if isinstance(item, list) else [item])


def _llm_steps() -> tuple[IntermediateStep, IntermediateStep]:
    ancestry = InvocationNode(function_id="agent-1", function_name="my_agent")
    common = {"framework": LLMFrameworkEnum.LANGCHAIN, "name": "meta/llama-3.1-8b-instruct", "UUID": "llm-1"}
    start = IntermediateStep(parent_id="root",
                             function_ancestry=ancestry,
                             payload=IntermediateStepPayload(event_type=IntermediateStepType.LLM_START,
                                                             data=StreamEventData(input=_MESSAGES),
                                                             **common))
    end = IntermediateStep(
        parent_id="root",
        function_ancestry=ancestry,
        payload=IntermediateStepPayload(
            event_type=IntermediateStepType.LLM_END,
            data=StreamEventData(input=_MESSAGES, output="4"),
            metadata=TraceMetadata(chat_responses=_CHAT_RESPONSES),
            usage_info=UsageInfo(token_usage=TokenUsageBaseModel(prompt_tokens=5, completion_tokens=1, total_tokens=6)),
            **common))
    return start, end


@pytest.mark.parametrize("span_prefix", [None, "nat", "myapp"])
async def test_exporter_converts_llm_spans_written_with_the_configured_span_prefix(monkeypatch, span_prefix):
    """The exporter reads the span attributes back with the prefix the span exporter wrote them with.

    ``SpanExporter`` writes ``{NAT_SPAN_PREFIX}.event_type``, ``{NAT_SPAN_PREFIX}.metadata`` and so on, so a
    prefix other than ``nat`` must not make every LLM span look unsupported and export nothing.
    """
    if span_prefix is None:
        monkeypatch.delenv("NAT_SPAN_PREFIX", raising=False)
    else:
        monkeypatch.setenv("NAT_SPAN_PREFIX", span_prefix)

    exporter = _CapturingDFWExporter(context_state=ContextState.get(), batch_size=1, client_id="test-client")
    start, end = _llm_steps()

    async with exporter.start():
        exporter.export(start)
        exporter.export(end)
        for _ in range(50):
            if exporter.exported:
                break
            await asyncio.sleep(0.01)

    assert len(exporter.exported) == 1
    record = exporter.exported[0]
    assert record["client_id"] == "test-client"
    assert record["workload_id"] == "my_agent"
    assert record["request"]["model"] == "meta/llama-3.1-8b-instruct"
    assert record["request"]["messages"] == [{"content": "What is 2 + 2?", "role": "user"}]
    assert record["response"]["choices"][0]["message"]["content"] == "4"
    assert record["timestamp"] > 0


async def test_processor_reads_attributes_with_its_span_prefix(monkeypatch):
    """A processor given a span prefix reads every NAT span attribute under that prefix."""
    monkeypatch.delenv("NAT_SPAN_PREFIX", raising=False)
    processor = SpanToDFWRecordProcessor[DFWESRecord](client_id="test-client", span_prefix="myapp")
    span = Span(name="llm",
                context=SpanContext(),
                attributes={
                    "myapp.event_type": IntermediateStepType.LLM_START,
                    "myapp.framework": "langchain",
                    "myapp.subspan.name": "meta/llama-3.1-8b-instruct",
                    "myapp.function.name": "my_agent",
                    "myapp.event_timestamp": 1_700_000_000.5,
                    "myapp.usage.num_llm_calls": 3,
                    "myapp.metadata": json.dumps({"chat_responses": _CHAT_RESPONSES}),
                    "input.value": json.dumps(_MESSAGES),
                })

    record = await processor.process(span)

    assert isinstance(record, DFWESRecord)
    assert record.workload_id == "my_agent"
    assert record.request.model == "meta/llama-3.1-8b-instruct"
    assert record.timestamp == 1_700_000_000
    assert record.response.usage["num_llm_calls"] == 3
    assert record.response.choices[0].message.content == "4"

    # The default ``nat`` keys are not read when the processor is configured for another prefix
    nat_span = Span(name="llm", context=SpanContext(), attributes={"nat.event_type": IntermediateStepType.LLM_START})
    assert await processor.process(nat_span) is None
