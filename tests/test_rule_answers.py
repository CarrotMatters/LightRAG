import json
from unittest.mock import AsyncMock

import pytest

from lightrag import LightRAG
from lightrag.rule_answers import resolve_rule_answer

pytestmark = pytest.mark.offline
QUESTION = "连续盘点恰好七小时，需要登记加班吗？"
RULE = "盘点超过五小时须登记加班，其他时长未作规定。"


@pytest.mark.parametrize(
    "question,quote,kind",
    [
        (QUESTION, RULE, "answer"),
        (QUESTION.replace("七", "五"), RULE, "unknown"),
        (QUESTION.replace("七", "一"), RULE, "unknown"),
        (QUESTION.replace("盘点", "巡检"), RULE, "blocked"),
        (QUESTION.replace("登记加班", "领取补贴"), RULE, "blocked"),
        (QUESTION.replace("七", "7.1"), RULE.replace("五", "5.5"), "answer"),
        (QUESTION, RULE.replace("五", "十"), "unknown"),
        (QUESTION, RULE.replace("五", "二十一"), "unknown"),
        (QUESTION, "盘点超过五小时须登记加班。", None),
        ("How long does stocktaking take?", RULE, None),
        (
            "并非因场馆停电取消预订，能退保证金吗？",
            "仅因场馆停电取消预订时退还保证金。",
            "answer",
        ),
        (
            "因场馆停电取消预订，能退保证金吗？",
            "仅因场馆停电取消预订时退还保证金。",
            None,
        ),
        (
            "并非因用户生病取消预订，能退保证金吗？",
            "仅因场馆停电取消预订时退还保证金。",
            None,
        ),
    ],
)
def test_rule_scope_and_logic(question, quote, kind):
    result = resolve_rule_answer(question, [quote])
    assert (result.kind if result else None) == kind


def test_conflicting_or_mixed_rules_are_not_rewritten_by_model():
    assert (
        resolve_rule_answer(QUESTION, [RULE, RULE.replace("五", "八")]).kind
        == "blocked"
    )
    assert resolve_rule_answer(QUESTION, [RULE, "主管另有规定。"]).kind == "blocked"
    assert resolve_rule_answer(QUESTION, [RULE, RULE]).kind == "answer"


@pytest.mark.parametrize(
    "question,kind",
    [
        ("盘点七小时，要登记加班吗？", "answer"),
        ("连续盘点7.5小时需要登记加班吗?", "answer"),
        ("盘点五小时，需要登记加班吗？", "unknown"),
        ("盘点四小时，要登记加班吗？", "unknown"),
    ],
)
def test_plain_exact_duration_forms(question, kind):
    assert resolve_rule_answer(question, [RULE]).kind == kind


@pytest.mark.parametrize(
    "question",
    [
        "盘点约七小时，要登记加班吗？",
        "盘点至少七小时，要登记加班吗？",
        "盘点不到七小时，要登记加班吗？",
        "至少盘点七小时，要登记加班吗？",
        "盘点七小时左右，要登记加班吗？",
        "盘点五到七小时，要登记加班吗？",
        "盘点5-7小时，要登记加班吗？",
        "盘点不超过七小时，要登记加班吗？",
        "巡检七小时，要登记加班吗？",
    ],
)
def test_unsupported_ranges_or_other_activities_do_not_become_exact_values(question):
    assert resolve_rule_answer(question, [RULE]) is None


@pytest.fixture
def sdk(monkeypatch):
    retrieval = {"status": "success", "data": {"chunks": []}}
    retrieve = AsyncMock(return_value=retrieval)
    generate = AsyncMock(return_value="七小时无需登记。")
    monkeypatch.setattr(LightRAG, "aquery_data", retrieve)
    monkeypatch.setattr(
        LightRAG,
        "_build_global_config",
        lambda self: {"role_llm_funcs": {"query": generate}},
    )
    return object.__new__(LightRAG), retrieval, retrieve, generate


def prepare(retrieval, questions):
    citations = {}
    for i, (question, quote) in enumerate(questions):
        key = str(i)
        retrieval["data"]["chunks"].append(
            {"chunk_id": key, "content": quote, "file_path": f"policy-{i}.txt"}
        )
        citations.setdefault(question, []).append({"chunk_id": key, "quote": quote})
    return AsyncMock(return_value=citations)


@pytest.mark.asyncio
async def test_sdk_preserves_numeric_conclusion_without_calling_wrong_model(sdk):
    rag, retrieval, retrieve, generate = sdk
    checker = prepare(retrieval, [(QUESTION, RULE)])
    result = await rag.aquery_llm(
        QUESTION, evidence_checker=checker, evidence_rule_answers=True
    )
    assert "7小时超过5小时" in result["llm_response"]["content"]
    assert "需要登记加班" in result["llm_response"]["content"]
    assert "policy-0.txt" in result["llm_response"]["content"]
    assert not result["llm_response"]["llm_generated"]
    generate.assert_not_awaited()
    retrieve.assert_awaited_once()


@pytest.mark.asyncio
async def test_plain_duration_question_also_bypasses_generation(sdk):
    rag, retrieval, _, generate = sdk
    question = "盘点七小时，要登记加班吗？"
    checker = prepare(retrieval, [(question, RULE)])
    result = await rag.aquery_llm(
        question, evidence_checker=checker, evidence_rule_answers=True
    )
    assert "7小时超过5小时" in result["llm_response"]["content"]
    assert result["evidence"]["rule_answers"][0]["kind"] == "answer"
    generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicit_negative_refund_is_rendered_without_model_reinterpretation(sdk):
    rag, retrieval, _, generate = sdk
    question = "并非因场馆停电取消预订，能退保证金吗？"
    quote = "仅因场馆停电取消预订时退还保证金。"
    checker = prepare(retrieval, [(question, quote)])
    result = await rag.aquery_llm(
        question, evidence_checker=checker, evidence_rule_answers=True
    )
    assert "不能退还保证金" in result["llm_response"]["content"]
    assert result["evidence"]["status"] == "sufficient"
    generate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "quotes,kind", [([RULE], "unknown"), ([RULE, RULE.replace("五", "八")], "blocked")]
)
async def test_unknown_and_conflicting_rules_downgrade_even_an_optimistic_checker(
    sdk, quotes, kind
):
    rag, retrieval, _, generate = sdk
    question = QUESTION.replace("七", "五") if kind == "unknown" else QUESTION
    checker = prepare(retrieval, [(question, quote) for quote in quotes])
    result = await rag.aquery_llm(
        question, evidence_checker=checker, evidence_rule_answers=True
    )
    assert result["evidence"]["status"] == "insufficient"
    assert result["evidence"]["questions"][0]["citations"] == []
    assert result["evidence"]["rule_answers"][0]["kind"] == kind
    assert "policy-0.txt" in result["llm_response"]["content"]
    generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_mixed_questions_only_generate_the_unresolved_answer(sdk):
    rag, retrieval, _, generate = sdk
    other = "借用工具在哪里登记？"
    checker = prepare(retrieval, [(QUESTION, RULE), (other, "借用工具在服务台登记。")])
    generate.return_value = "在服务台登记。"
    result = await rag.aquery_llm(
        QUESTION + other,
        evidence_checker=checker,
        evidence_subquestions=[QUESTION, other],
        evidence_rule_answers=True,
    )
    assert [item["question"] for item in json.loads(generate.await_args.args[0])] == [
        other
    ]
    assert "7小时超过5小时" in result["llm_response"]["content"]
    assert "服务台" in result["llm_response"]["content"]


@pytest.mark.asyncio
async def test_default_still_uses_model_and_rule_flag_requires_checker(sdk):
    rag, retrieval, retrieve, generate = sdk
    checker = prepare(retrieval, [(QUESTION, RULE)])
    result = await rag.aquery_llm(QUESTION, evidence_checker=checker)
    generate.assert_awaited_once()
    assert "rule_answers" not in result["evidence"]
    retrieve.reset_mock()
    with pytest.raises(ValueError, match="require an evidence checker"):
        await rag.aquery_llm(QUESTION, evidence_rule_answers=True)
    retrieve.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["true", 1, None])
async def test_rule_flag_rejects_non_boolean_before_retrieval(sdk, flag):
    rag, _, retrieve, _ = sdk
    with pytest.raises(ValueError, match="boolean flag"):
        await rag.aquery_llm(
            QUESTION, evidence_checker=AsyncMock(), evidence_rule_answers=flag
        )
    retrieve.assert_not_awaited()
