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

import pytest

from nat.builder.workflow_builder import WorkflowBuilder
from nat.tool.document_search import MilvusDocumentSearchToolConfig


async def test_milvus_document_search_builds_with_langchain() -> None:
    pytest.importorskip("langchain_core.messages")
    config = MilvusDocumentSearchToolConfig(
        base_url="https://milvus.example.test",
        llm_name="collection_selector",
    )

    async with WorkflowBuilder() as builder:
        tool = await builder.add_function("milvus_search", config)
        schema = tool.single_output_schema.model_json_schema()

    assert set(schema["required"]) == {"collection_name", "documents"}
    assert schema["properties"]["collection_name"]["type"] == "string"
    assert schema["properties"]["documents"]["type"] == "string"
