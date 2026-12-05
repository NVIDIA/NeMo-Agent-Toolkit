# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import json
import logging
from typing import TypeVar
from typing import cast

from pydantic import BaseModel

from nat.data_models.intermediate_step import IntermediateStepType
from nat.data_models.span import Span
from nat.observability.mixin.type_introspection_mixin import TypeIntrospectionMixin
from nat.observability.processor.processor import Processor
from nat.plugins.data_flywheel.observability.processor.trace_conversion import span_to_dfw_record
from nat.plugins.data_flywheel.observability.processor.trace_conversion.span_extractor import resolve_span_prefix
from nat.utils.type_utils import override

logger = logging.getLogger(__name__)

DFWRecordT = TypeVar("DFWRecordT", bound=BaseModel)


class DFWToDictProcessor(Processor[DFWRecordT, dict]):
    """Processor that converts a Data Flywheel record to a dictionary.

    Serializes Pydantic DFW record models to dictionaries using model_dump_json()
    for consistent field aliasing and proper JSON serialization.
    """

    @override
    async def process(self, item: DFWRecordT | None) -> dict:
        """Convert a DFW record to a dictionary.

        Args:
            item (DFWRecordT | None): The DFW record to convert.

        Returns:
            dict: The converted dictionary.
        """
        if item is None:
            logger.debug("Cannot process 'None' item, returning empty dict")
            return {}

        return json.loads(item.model_dump_json(by_alias=True))


class SpanToDFWRecordProcessor(Processor[Span, DFWRecordT | None], TypeIntrospectionMixin):
    """Processor that converts a Span to a Data Flywheel record.

    Extracts trace data from spans and uses the trace adapter registry to convert
    it to the target DFW record format.
    """

    def __init__(self, client_id: str, span_prefix: str | None = None):
        """Initialize the processor.

        Args:
            client_id (str): The client ID to include in the records.
            span_prefix (str | None): The prefix the span exporter writes the NAT span attributes with
                (``{prefix}.event_type``, ``{prefix}.metadata``, ...). Defaults to the ``NAT_SPAN_PREFIX``
                environment variable, or ``"nat"``, like ``SpanExporter``.
        """
        self._client_id = client_id
        self._span_prefix = resolve_span_prefix(span_prefix)

    @override
    async def process(self, item: Span) -> DFWRecordT | None:
        """Convert a Span to a DFW record.

        Args:
            item (Span): The Span to convert.

        Returns:
            DFWRecordT | None: The converted DFW record.
        """

        event_type = item.attributes.get(f"{self._span_prefix}.event_type")
        match event_type:
            case IntermediateStepType.LLM_START:
                # Extract the concrete type from Optional[DFWRecordT] to avoid passing Optional to converters
                target_type = self.extract_non_optional_type(self.output_type)
                dfw_record = span_to_dfw_record(span=item,
                                                to_type=target_type,
                                                client_id=self._client_id,
                                                span_prefix=self._span_prefix)
                return cast(DFWRecordT | None, dfw_record)
            case _:
                logger.debug("Unsupported event type: '%s'", event_type)
                return None
