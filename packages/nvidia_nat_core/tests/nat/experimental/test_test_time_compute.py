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

from unittest.mock import AsyncMock
from unittest.mock import MagicMock

import pytest

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.data_models.ttc_strategy import TTCStrategyBaseConfig
from nat.experimental.test_time_compute.models.scoring_config import LLMBasedAgentScoringConfig
from nat.experimental.test_time_compute.models.scoring_config import LLMBasedPlanScoringConfig
from nat.experimental.test_time_compute.models.scoring_config import MotivationAwareScoringConfig
from nat.experimental.test_time_compute.models.search_config import SingleShotMultiPlanConfig
from nat.experimental.test_time_compute.models.selection_config import LLMBasedPlanSelectionConfig
from nat.experimental.test_time_compute.models.stage_enums import PipelineTypeEnum
from nat.experimental.test_time_compute.models.stage_enums import StageTypeEnum
from nat.experimental.test_time_compute.models.strategy_base import StrategyBase
from nat.experimental.test_time_compute.models.ttc_item import TTCItem
from nat.experimental.test_time_compute.scoring.llm_based_agent_scorer import LLMBasedAgentScorer
from nat.experimental.test_time_compute.scoring.llm_based_plan_scorer import LLMBasedPlanScorer
from nat.experimental.test_time_compute.scoring.motivation_aware_scorer import MotivationAwareScorer
from nat.experimental.test_time_compute.search.single_shot_multi_plan_planner import SingleShotMultiPlanPlanner
from nat.experimental.test_time_compute.selection.llm_based_plan_selector import LLMBasedPlanSelector
from nat.experimental.test_time_compute.selection.llm_based_plan_selector import register_llm_based_plan_selection


# ──────────────────────────────────────────────────────────────────────────────
# Minimal concrete classes to exercise StrategyBase
# ──────────────────────────────────────────────────────────────────────────────
class DummyConfig(TTCStrategyBaseConfig, name="dummy_ttc_config"):
    """Bare-bones config so we can instantiate a StrategyBase subclass."""


class DummyStrategy(StrategyBase):
    """
    Tiny concrete Strategy used only for testing.

    * Supports PLANNING and AGENT_EXECUTION pipelines.
    * Declares itself as a SEARCH-stage strategy.
    * `build_components` flips a flag so we can assert it ran.
    * `ainvoke` returns shallow copies with extra metadata.
    """

    def __init__(self, config: DummyConfig):
        super().__init__(config)
        self._built = False  # toggled by build_components

    # ---- abstract-method implementations -----------------------------------
    async def build_components(self, builder):
        # Real code would wire things up with `builder`.
        self._built = True

    async def ainvoke(self,
                      items: list[TTCItem],
                      original_prompt: str | None = None,
                      agent_context: str | None = None,
                      **kwargs) -> [TTCItem]:
        if items is None:
            items = []
        out = []
        for itm in items:
            data = itm.model_dump()
            # Overwrite or add the metadata field explicitly to avoid duplication
            data["metadata"] = {"invoked": True}
            out.append(TTCItem(**data))
        return out

    def supported_pipeline_types(self):
        return [PipelineTypeEnum.PLANNING, PipelineTypeEnum.AGENT_EXECUTION]

    def stage_type(self):
        return StageTypeEnum.SEARCH


# ──────────────────────────────────────────────────────────────────────────────
# Tests for stage_enums.py
# ──────────────────────────────────────────────────────────────────────────────
def test_pipeline_and_stage_enum_strings():
    """`__str__` should return the raw enum value for readability / logging."""
    assert str(PipelineTypeEnum.PLANNING) == "planning"
    assert str(PipelineTypeEnum.AGENT_EXECUTION) == "agent_execution"
    assert str(StageTypeEnum.SEARCH) == "search"
    assert str(StageTypeEnum.SCORING) == "scoring"


# ──────────────────────────────────────────────────────────────────────────────
# Tests for ttc_item.py
# ──────────────────────────────────────────────────────────────────────────────
def test_ttc_item_accepts_extra_fields_and_preserves_data():
    """
    • Unknown keys should be accepted (model_config.extra == 'allow').
    • Standard fields retain their values.
    """
    item = TTCItem(
        input="in-val",
        output="out-val",
        score=0.75,
        some_extra="hello world",
    )
    assert item.input == "in-val"
    assert item.output == "out-val"
    assert item.score == 0.75
    # Pydantic stores extras in .model_extra / .__pydantic_extra__
    assert item.model_extra["some_extra"] == "hello world"  # type: ignore[attr-defined]


# ──────────────────────────────────────────────────────────────────────────────
# Tests for strategy_base.py via DummyStrategy
# ──────────────────────────────────────────────────────────────────────────────
async def test_set_pipeline_type_validation():
    """Supported pipeline types pass; unsupported ones raise ValueError."""
    strat = DummyStrategy(DummyConfig())

    # Valid
    strat.set_pipeline_type(PipelineTypeEnum.PLANNING)
    assert strat.pipeline_type == PipelineTypeEnum.PLANNING

    # Invalid
    with pytest.raises(ValueError):
        strat.set_pipeline_type(PipelineTypeEnum.TOOL_USE)


async def test_build_components_and_ainvoke_roundtrip():
    """Smoke-test the full lifecycle: build → invoke."""
    strat = DummyStrategy(DummyConfig())

    # build_components should toggle _built
    assert not strat._built
    await strat.build_components(builder=None)
    assert strat._built

    # ainvoke should pass items through and attach metadata
    original_items = [TTCItem(input="foo"), TTCItem(input="bar")]
    new_items = await strat.ainvoke(original_items)

    assert len(new_items) == len(original_items)
    for new, old in zip(new_items, original_items):
        assert new.input == old.input
        assert new.metadata == {"invoked": True}


# ──────────────────────────────────────────────────────────────────────────────
# Tests for the llm_based_plan_selection registration
# ──────────────────────────────────────────────────────────────────────────────
async def test_llm_based_plan_selection_builds_with_the_given_builder():
    """The registered strategy resolves its selection LLM through the builder it is given."""
    config = LLMBasedPlanSelectionConfig(selection_llm="selector_llm")
    llm = MagicMock()
    builder = MagicMock(spec=Builder)
    builder.get_llm = AsyncMock(return_value=llm)

    async with register_llm_based_plan_selection(config, builder) as selector:
        assert isinstance(selector, LLMBasedPlanSelector)
        assert selector.llm_bound is llm

    builder.get_llm.assert_awaited_once_with("selector_llm", wrapper_type=LLMFrameworkEnum.LANGCHAIN)


# ──────────────────────────────────────────────────────────────────────────────
# Tests for the single_shot_multi_plan planner
# ──────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("num_plans, expected_temperatures", [(1, [0.75]), (3, [0.5, 0.75, 1.0])])
async def test_single_shot_multi_plan_temperatures(num_plans: int, expected_temperatures: list[float]):
    """Each plan is sampled at its own temperature, and a single plan uses the midpoint temperature."""
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage

    llm = MagicMock(spec=BaseChatModel)
    llm.bind.return_value.ainvoke = AsyncMock(return_value=AIMessage(content="PLAN: call the tool"))

    planner = SingleShotMultiPlanPlanner(
        SingleShotMultiPlanConfig(planning_llm="planner_llm",
                                  num_plans=num_plans,
                                  min_temperature=0.5,
                                  max_temperature=1.0))
    planner.llm_bound = llm

    plans = await planner.ainvoke([], original_prompt="What is 2 + 2?", agent_context="A calculator tool")

    assert [plan.plan for plan in plans] == ["call the tool"] * num_plans
    assert [call.kwargs["temperature"] for call in llm.bind.call_args_list] == pytest.approx(expected_temperatures)


# ──────────────────────────────────────────────────────────────────────────────
# Tests for the LLM-based scorers
# ──────────────────────────────────────────────────────────────────────────────
_SCORERS = [
    pytest.param(LLMBasedPlanScorer, LLMBasedPlanScoringConfig, id="llm_based_plan_scoring"),
    pytest.param(LLMBasedAgentScorer, LLMBasedAgentScoringConfig, id="llm_based_agent_scoring"),
    pytest.param(MotivationAwareScorer, MotivationAwareScoringConfig, id="motivation_aware_scoring"),
]


async def _score(scorer_cls: type[StrategyBase], config_cls: type[TTCStrategyBaseConfig], reply: str) -> float | None:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage

    llm = MagicMock(spec=BaseChatModel)
    llm.ainvoke = AsyncMock(return_value=AIMessage(content=reply))
    scorer = scorer_cls(config_cls(scoring_llm="scoring_llm"))
    scorer.llm_bound = llm

    item = TTCItem(input="What is 2 + 2?", output="4", plan="Add the two numbers.", metadata="Check the math.")
    [scored] = await scorer.ainvoke([item], original_prompt="What is 2 + 2?", agent_context="A calculator agent")
    return scored.score


_SCORE_REPLIES = [
    ("FINAL SCORE: 8.5", 8.5),
    ("FINAL SCORE: 8.5.", 8.5),
    ("The plan is sound. FINAL SCORE: 7.", 7.0),
    ("FINAL SCORE: 9/10", 9.0),
]


@pytest.mark.parametrize("scorer_cls, config_cls", _SCORERS)
@pytest.mark.parametrize("reply, expected_score", _SCORE_REPLIES)
async def test_scorer_parses_final_score(scorer_cls: type[StrategyBase],
                                         config_cls: type[TTCStrategyBaseConfig],
                                         reply: str,
                                         expected_score: float):
    """The score is read from the reply, also when a sentence-ending period follows it."""
    assert await _score(scorer_cls, config_cls, reply) == pytest.approx(expected_score)


@pytest.mark.parametrize("scorer_cls, config_cls", _SCORERS)
async def test_scorer_ignores_score_inside_think_block(scorer_cls: type[StrategyBase],
                                                       config_cls: type[TTCStrategyBaseConfig]):
    """A score a reasoning model writes inside its think block is not taken as the final score."""
    reply = "<think>A weak plan would get FINAL SCORE: 2, but this one is fine.</think>\nFINAL SCORE: 8"
    assert await _score(scorer_cls, config_cls, reply) == pytest.approx(8.0)
