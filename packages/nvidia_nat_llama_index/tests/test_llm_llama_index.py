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
# pylint: disable=unused-argument, not-async-context-manager

import os
import sys
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest

from nat.builder.framework_enum import LLMFrameworkEnum
from nat.data_models.llm import APITypeEnum
from nat.llm.aws_bedrock_llm import AWSBedrockModelConfig
from nat.llm.azure_openai_llm import AzureOpenAIModelConfig
from nat.llm.litellm_llm import LiteLlmModelConfig
from nat.llm.nim_llm import NIMModelConfig
from nat.llm.openai_llm import OpenAIModelConfig
from nat.plugins.llama_index.llm import aws_bedrock_llama_index
from nat.plugins.llama_index.llm import azure_openai_llama_index
from nat.plugins.llama_index.llm import litellm_llama_index
from nat.plugins.llama_index.llm import nim_llama_index
from nat.plugins.llama_index.llm import openai_llama_index

# ---------------------------------------------------------------------------
# NIM → Llama-Index wrapper tests
# ---------------------------------------------------------------------------


class TestNimLlamaIndex:
    """Tests for nim_llama_index."""

    @pytest.fixture
    def nim_cfg(self):
        return NIMModelConfig(model_name="nemotron-3b")

    @pytest.fixture
    def nim_cfg_bad_api(self):
        return NIMModelConfig(model_name="nemotron-3b", api_type=APITypeEnum.RESPONSES)

    @patch("llama_index.llms.nvidia.NVIDIA")
    async def test_basic_creation(self, mock_nv, nim_cfg, mock_builder):
        """Wrapper should instantiate llama_index.llms.nvidia.NVIDIA."""
        async with nim_llama_index(nim_cfg, mock_builder) as llm:
            mock_nv.assert_called_once()
            kwargs = mock_nv.call_args.kwargs
            assert kwargs["model"] == "nemotron-3b"
            assert llm is mock_nv.return_value

    @patch("llama_index.llms.nvidia.NVIDIA")
    async def test_api_type_validation(self, mock_nv, nim_cfg_bad_api, mock_builder):
        """Non-chat API types must raise."""
        with pytest.raises(ValueError):
            async with nim_llama_index(nim_cfg_bad_api, mock_builder):
                pass
        mock_nv.assert_not_called()

    @pytest.mark.parametrize("verify_ssl", [True, False], ids=["verify_ssl_true", "verify_ssl_false"])
    @patch("llama_index.llms.nvidia.NVIDIA")
    async def test_verify_ssl_passed_to_client(self,
                                               mock_nv,
                                               nim_cfg,
                                               mock_builder,
                                               mock_httpx_async_client,
                                               mock_httpx_sync_client,
                                               verify_ssl):
        """Test that verify_ssl is passed to both sync and async httpx clients as verify."""
        nim_cfg.verify_ssl = verify_ssl
        async with nim_llama_index(nim_cfg, mock_builder):
            mock_httpx_async_client.assert_called_once()
            assert mock_httpx_async_client.call_args.kwargs["verify"] is verify_ssl
            mock_httpx_sync_client.assert_called_once()
            assert mock_httpx_sync_client.call_args.kwargs["verify"] is verify_ssl


# ---------------------------------------------------------------------------
# OpenAI → Llama-Index wrapper tests
# ---------------------------------------------------------------------------


class TestOpenAILlamaIndex:
    """Tests for openai_llama_index."""

    @pytest.fixture
    def oa_cfg_chat(self):
        return OpenAIModelConfig(model_name="gpt-4o", base_url=None)

    @pytest.fixture
    def oa_cfg_responses(self):
        return OpenAIModelConfig(model_name="gpt-4o", api_type=APITypeEnum.RESPONSES, temperature=0.1)

    @pytest.mark.usefixtures("restore_environ")
    @patch("llama_index.llms.openai.OpenAI")
    async def test_chat_completion_branch(self, mock_openai, oa_cfg_chat, mock_builder):
        """CHAT_COMPLETION should create an OpenAI client, omitting base_url when None."""
        os.environ.pop("OPENAI_BASE_URL", None)  # Ensure env var doesn't interfere with test
        async with openai_llama_index(oa_cfg_chat, mock_builder) as llm:
            mock_openai.assert_called_once()
            kwargs = mock_openai.call_args.kwargs
            assert kwargs["model"] == "gpt-4o"
            assert "base_url" not in kwargs
            assert llm is mock_openai.return_value

    @patch("llama_index.llms.openai.OpenAIResponses")
    async def test_responses_branch(self, mock_resp, oa_cfg_responses, mock_builder):
        """RESPONSES API type should instantiate OpenAIResponses."""
        async with openai_llama_index(oa_cfg_responses, mock_builder) as llm:
            mock_resp.assert_called_once()
            kwargs = mock_resp.call_args.kwargs
            assert kwargs["model"] == "gpt-4o"
            assert kwargs["temperature"] == 0.1
            assert llm is mock_resp.return_value

    @pytest.mark.parametrize("verify_ssl", [True, False], ids=["verify_ssl_true", "verify_ssl_false"])
    @patch("llama_index.llms.openai.OpenAI")
    async def test_verify_ssl_passed_to_client(self,
                                               mock_openai,
                                               oa_cfg_chat,
                                               mock_builder,
                                               mock_httpx_async_client,
                                               mock_httpx_sync_client,
                                               verify_ssl):
        """Test that verify_ssl is passed to both sync and async httpx clients as verify."""
        oa_cfg_chat.verify_ssl = verify_ssl
        async with openai_llama_index(oa_cfg_chat, mock_builder):
            mock_httpx_async_client.assert_called_once()
            assert mock_httpx_async_client.call_args.kwargs["verify"] is verify_ssl
            mock_httpx_sync_client.assert_called_once()
            assert mock_httpx_sync_client.call_args.kwargs["verify"] is verify_ssl

    @patch("nat.plugins.llama_index.llm.patch_with_retry")
    @patch("llama_index.llms.openai.OpenAI")
    async def test_auto_retry_enabled_by_default(self,
                                                 mock_openai: MagicMock,
                                                 mock_patch_retry: MagicMock,
                                                 oa_cfg_chat: OpenAIModelConfig,
                                                 mock_builder: MagicMock):
        """When do_auto_retry is True (default), patch_with_retry is called."""
        mock_patch_retry.return_value = mock_openai.return_value
        async with openai_llama_index(oa_cfg_chat, mock_builder):
            pass
        mock_patch_retry.assert_called_once()

    @patch("nat.plugins.llama_index.llm.patch_with_retry")
    @patch("llama_index.llms.openai.OpenAI")
    async def test_auto_retry_disabled(self,
                                       mock_openai: MagicMock,
                                       mock_patch_retry: MagicMock,
                                       oa_cfg_chat: OpenAIModelConfig,
                                       mock_builder: MagicMock):
        """When do_auto_retry is False, patch_with_retry is not called."""
        oa_cfg_chat.do_auto_retry = False
        async with openai_llama_index(oa_cfg_chat, mock_builder):
            pass
        mock_patch_retry.assert_not_called()


# ---------------------------------------------------------------------------
# AWS Bedrock → Llama-Index wrapper tests
# ---------------------------------------------------------------------------


class TestBedrockLlamaIndex:
    """Tests for aws_bedrock_llama_index."""

    @pytest.fixture
    def br_cfg(self):
        return AWSBedrockModelConfig(model_name="ai21.j2-ultra")

    @pytest.fixture
    def br_cfg_bad_api(self):
        return AWSBedrockModelConfig(model_name="ai21.j2-ultra", api_type=APITypeEnum.RESPONSES)

    @patch("llama_index.llms.bedrock.Bedrock")
    async def test_basic_creation(self, mock_bedrock, br_cfg, mock_builder):
        async with aws_bedrock_llama_index(br_cfg, mock_builder) as llm:
            mock_bedrock.assert_called_once()
            assert mock_bedrock.call_args.kwargs["model"] == "ai21.j2-ultra"
            assert llm is mock_bedrock.return_value

    @patch("llama_index.llms.bedrock.Bedrock")
    async def test_api_type_validation(self, mock_bedrock, br_cfg_bad_api, mock_builder):
        with pytest.raises(ValueError):
            async with aws_bedrock_llama_index(br_cfg_bad_api, mock_builder):
                pass
        mock_bedrock.assert_not_called()

    @patch("llama_index.llms.bedrock.Bedrock")
    async def test_credentials_profile_passed_as_profile_name(self, mock_bedrock: MagicMock, mock_builder: MagicMock):
        """LlamaIndex reads the AWS profile from `profile_name` and drops unknown kwargs."""
        cfg = AWSBedrockModelConfig(model_name="ai21.j2-ultra", credentials_profile_name="my-profile")
        async with aws_bedrock_llama_index(cfg, mock_builder):
            kwargs = mock_bedrock.call_args.kwargs
            assert kwargs["profile_name"] == "my-profile"
            assert "credentials_profile_name" not in kwargs

    @patch("llama_index.llms.bedrock.Bedrock")
    async def test_no_profile_name_without_credentials_profile(self,
                                                               mock_bedrock: MagicMock,
                                                               br_cfg: AWSBedrockModelConfig,
                                                               mock_builder: MagicMock):
        async with aws_bedrock_llama_index(br_cfg, mock_builder):
            assert "profile_name" not in mock_bedrock.call_args.kwargs

    @pytest.mark.parametrize("round_trip", [False, True], ids=["as_loaded", "after_round_trip"])
    @patch("llama_index.llms.bedrock.Bedrock")
    async def test_default_region_not_forwarded(self,
                                                mock_bedrock: MagicMock,
                                                br_cfg: AWSBedrockModelConfig,
                                                mock_builder: MagicMock,
                                                round_trip: bool):
        """The "None" default must not reach boto3, even after the round trip that `nat serve` does."""
        if round_trip:
            br_cfg = AWSBedrockModelConfig.model_validate(br_cfg.model_dump(mode="json", by_alias=True,
                                                                            round_trip=True))
            assert "region_name" in br_cfg.model_fields_set
        async with aws_bedrock_llama_index(br_cfg, mock_builder):
            assert "region_name" not in mock_bedrock.call_args.kwargs

    @patch("llama_index.llms.bedrock.Bedrock")
    async def test_base_url_used_as_boto3_endpoint(self, mock_bedrock: MagicMock, mock_builder: MagicMock):
        """base_url is not a Bedrock argument, so it must be applied to the boto3 client handed to Bedrock."""
        boto3 = MagicMock()
        botocore_config = MagicMock()
        cfg = AWSBedrockModelConfig(model_name="ai21.j2-ultra",
                                    base_url="https://bedrock.internal:8443",
                                    region_name="us-west-2",
                                    credentials_profile_name="dev")
        modules = {"boto3": boto3, "botocore": MagicMock(), "botocore.config": botocore_config}
        with patch.dict(sys.modules, modules):
            async with aws_bedrock_llama_index(cfg, mock_builder):
                boto3.Session.assert_called_once_with(profile_name="dev", region_name="us-west-2")
                client_call = boto3.Session.return_value.client.call_args
                assert client_call.args == ("bedrock-runtime", )
                assert client_call.kwargs["endpoint_url"] == "https://bedrock.internal:8443"
                kwargs = mock_bedrock.call_args.kwargs
                assert kwargs["client"] is boto3.Session.return_value.client.return_value
                assert "base_url" not in kwargs

    @patch("llama_index.llms.bedrock.Bedrock")
    async def test_no_client_without_base_url(self, mock_bedrock: MagicMock, mock_builder: MagicMock):
        cfg = AWSBedrockModelConfig(model_name="ai21.j2-ultra")
        async with aws_bedrock_llama_index(cfg, mock_builder):
            assert "client" not in mock_bedrock.call_args.kwargs
            assert "base_url" not in mock_bedrock.call_args.kwargs

    @patch("llama_index.llms.bedrock.Bedrock")
    async def test_region_forwarded(self, mock_bedrock: MagicMock, mock_builder: MagicMock):
        cfg = AWSBedrockModelConfig(model_name="ai21.j2-ultra", region_name="us-west-2")
        async with aws_bedrock_llama_index(cfg, mock_builder):
            assert mock_bedrock.call_args.kwargs["region_name"] == "us-west-2"


# ---------------------------------------------------------------------------
# top_p / seed forwarding
# ---------------------------------------------------------------------------
# The LlamaIndex wrappers have no constructor argument for these options and drop unknown keyword arguments,
# so they have to be sent through ``additional_kwargs``.


class TestSamplingOptionsForwarded:
    """top_p and seed must reach the LlamaIndex client through additional_kwargs."""

    @patch("llama_index.llms.openai.OpenAI")
    async def test_openai(self, mock_openai: MagicMock, mock_builder: MagicMock):
        cfg = OpenAIModelConfig(model_name="gpt-4o", top_p=0.5, seed=7)
        async with openai_llama_index(cfg, mock_builder):
            kwargs = mock_openai.call_args.kwargs
            assert kwargs["additional_kwargs"] == {"top_p": 0.5, "seed": 7}
            assert "top_p" not in kwargs
            assert "seed" not in kwargs

    @patch("llama_index.llms.openai.OpenAIResponses")
    async def test_openai_responses_keeps_top_p_argument(self, mock_resp: MagicMock, mock_builder: MagicMock):
        cfg = OpenAIModelConfig(model_name="gpt-4o", api_type=APITypeEnum.RESPONSES, top_p=0.5)
        async with openai_llama_index(cfg, mock_builder):
            kwargs = mock_resp.call_args.kwargs
            assert kwargs["top_p"] == 0.5
            assert "additional_kwargs" not in kwargs

    @patch("llama_index.llms.openai.OpenAI")
    async def test_openai_without_options_adds_no_additional_kwargs(self,
                                                                    mock_openai: MagicMock,
                                                                    mock_builder: MagicMock):
        async with openai_llama_index(OpenAIModelConfig(model_name="gpt-4o"), mock_builder):
            assert "additional_kwargs" not in mock_openai.call_args.kwargs

    @patch("llama_index.llms.azure_openai.AzureOpenAI")
    async def test_azure_openai(self, mock_azure: MagicMock, mock_builder: MagicMock):
        cfg = AzureOpenAIModelConfig(azure_deployment="dep",
                                     azure_endpoint="https://x.openai.azure.com",
                                     top_p=0.4,
                                     seed=3)
        async with azure_openai_llama_index(cfg, mock_builder):
            kwargs = mock_azure.call_args.kwargs
            assert kwargs["additional_kwargs"] == {"top_p": 0.4, "seed": 3}
            assert "top_p" not in kwargs
            assert "seed" not in kwargs

    @patch("llama_index.llms.nvidia.NVIDIA")
    async def test_nim(self, mock_nv: MagicMock, mock_builder: MagicMock):
        cfg = NIMModelConfig(model_name="nemotron-3b", top_p=0.9)
        async with nim_llama_index(cfg, mock_builder):
            kwargs = mock_nv.call_args.kwargs
            assert kwargs["additional_kwargs"] == {"top_p": 0.9}
            assert "top_p" not in kwargs

    @patch("llama_index.llms.litellm.LiteLLM")
    async def test_litellm(self, mock_litellm: MagicMock, mock_builder: MagicMock):
        cfg = LiteLlmModelConfig(model_name="gpt-4o", top_p=0.8, seed=11, additional_kwargs={"user": "abc"})
        with patch("nat.llm.utils.http_client._handle_litellm_verify_ssl"):
            async with litellm_llama_index(cfg, mock_builder):
                kwargs = mock_litellm.call_args.kwargs
                assert kwargs["additional_kwargs"] == {"user": "abc", "top_p": 0.8, "seed": 11}
                assert "top_p" not in kwargs
                assert "seed" not in kwargs


# ---------------------------------------------------------------------------
# Registration decorator sanity check
# ---------------------------------------------------------------------------


@patch("nat.cli.type_registry.GlobalTypeRegistry")
def test_decorator_registration(mock_global_registry):
    """Ensure register_llm_client decorators registered the Llama-Index wrappers."""
    registry = MagicMock()
    mock_global_registry.get.return_value = registry

    registry._llm_client_map = {
        (NIMModelConfig, LLMFrameworkEnum.LLAMA_INDEX): nim_llama_index,
        (OpenAIModelConfig, LLMFrameworkEnum.LLAMA_INDEX): openai_llama_index,
        (AWSBedrockModelConfig, LLMFrameworkEnum.LLAMA_INDEX): aws_bedrock_llama_index,
    }

    assert registry._llm_client_map[(NIMModelConfig, LLMFrameworkEnum.LLAMA_INDEX)] is nim_llama_index
    assert registry._llm_client_map[(OpenAIModelConfig, LLMFrameworkEnum.LLAMA_INDEX)] is openai_llama_index
    assert registry._llm_client_map[(AWSBedrockModelConfig, LLMFrameworkEnum.LLAMA_INDEX)] is aws_bedrock_llama_index
