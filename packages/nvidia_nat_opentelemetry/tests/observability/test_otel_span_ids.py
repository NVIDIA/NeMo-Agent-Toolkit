# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from nat.plugins.opentelemetry.otel_span import OtelSpan


def test_otel_span_ids_are_non_zero():
    s = OtelSpan(name="test", context=None, parent=None, attributes={})
    ctx = s.get_span_context()
    assert ctx.trace_id != 0
    assert ctx.span_id != 0
    assert len(f"{ctx.trace_id:032x}") == 32
    assert len(f"{ctx.span_id:016x}") == 16


def test_otel_span_add_event_and_record_exception_can_be_encoded():
    """Events added through ``add_event`` and ``record_exception`` are OpenTelemetry events, so they encode."""
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.trace import StatusCode

    s = OtelSpan(name="test", context=None, parent=None, attributes={})
    s.add_event("checkpoint", {"step": 1}, timestamp=1_000)
    try:
        raise ValueError("boom")
    except ValueError as error:
        s.record_exception(error, timestamp=2_000)

    assert [(event.name, event.timestamp) for event in s.events] == [("checkpoint", 1_000), ("exception", 2_000)]
    assert s.events[1].attributes["exception.type"] == "ValueError"
    assert s.status.status_code == StatusCode.ERROR

    encoded_events = encode_spans([s]).resource_spans[0].scope_spans[0].spans[0].events
    assert [(event.name, event.time_unix_nano) for event in encoded_events] == [("checkpoint", 1_000),
                                                                                ("exception", 2_000)]
    assert '"name": "exception"' in s.to_json()
