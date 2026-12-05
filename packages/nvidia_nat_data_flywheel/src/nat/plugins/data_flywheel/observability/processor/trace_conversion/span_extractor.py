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

import logging
import os

from nat.data_models.intermediate_step import TokenUsageBaseModel
from nat.data_models.intermediate_step import UsageInfo
from nat.data_models.span import Span

logger = logging.getLogger(__name__)


def resolve_span_prefix(span_prefix: str | None = None) -> str:
    """Return the prefix of the NAT span attributes (``{prefix}.event_type``, ``{prefix}.metadata``, ...).

    ``SpanExporter`` writes those attributes with its span prefix, which defaults to the ``NAT_SPAN_PREFIX``
    environment variable, or ``"nat"``. Resolve a missing prefix the same way so the attributes are read back
    under the keys they were written with.

    Args:
        span_prefix (str | None): The span prefix, or ``None`` to use the default

    Returns:
        str: The span prefix
    """
    if span_prefix is None:
        span_prefix = os.getenv("NAT_SPAN_PREFIX", "nat").strip() or "nat"
    return span_prefix


def extract_token_usage(span: Span) -> TokenUsageBaseModel:
    """Extract token usage information from a span.

    Args:
        span (Span): The span to extract token usage from

    Returns:
        TokenUsageBaseModel: The token usage information
    """
    # Extract usage information from span attributes using structured models
    token_usage = TokenUsageBaseModel(prompt_tokens=span.attributes.get("llm.token_count.prompt", 0),
                                      completion_tokens=span.attributes.get("llm.token_count.completion", 0),
                                      total_tokens=span.attributes.get("llm.token_count.total", 0))

    return token_usage


def extract_usage_info(span: Span, span_prefix: str | None = None) -> UsageInfo:
    """Extract usage information from a span.

    Args:
        span (Span): The span to extract usage information from
        span_prefix (str | None): The prefix of the NAT span attributes, see `resolve_span_prefix`

    Returns:
        UsageInfo: The usage information
    """
    # Get additional usage metrics from span attributes
    span_prefix = resolve_span_prefix(span_prefix)
    token_usage = extract_token_usage(span)
    num_llm_calls = span.attributes.get(f"{span_prefix}.usage.num_llm_calls", 0)
    seconds_between_calls = span.attributes.get(f"{span_prefix}.usage.seconds_between_calls", 0)

    usage_info = UsageInfo(token_usage=token_usage,
                           num_llm_calls=num_llm_calls,
                           seconds_between_calls=seconds_between_calls)

    return usage_info


def extract_timestamp(span: Span, span_prefix: str | None = None) -> int:
    """Extract timestamp from a span.

    Args:
        span (Span): The span to extract timestamp from
        span_prefix (str | None): The prefix of the NAT span attributes, see `resolve_span_prefix`

    Returns:
        int: The timestamp
    """
    timestamp = span.attributes.get(f"{resolve_span_prefix(span_prefix)}.event_timestamp", 0)
    try:
        timestamp_int = int(float(str(timestamp)))
    except (ValueError, TypeError):
        logger.warning("Invalid timestamp in span '%s', using 0", span.name)
        timestamp_int = 0

    return timestamp_int
