"""Resolve exact Chinese rule forms; see docs/design/EvidenceRuleAnswers.md."""

from dataclasses import dataclass
from decimal import Decimal
import re
from collections.abc import Sequence

_NUMBER = r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十]+)"


@dataclass(frozen=True)
class RuleAnswer:
    kind: str
    text: str
    facts: tuple[str, ...]


def _number(value: str) -> Decimal | None:
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return Decimal(value)
    digits = dict(zip("零〇一二两三四五六七八九", [0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9]))
    if value in digits:
        return Decimal(digits[value])
    if re.fullmatch(r"[一二两三四五六七八九]?十[一二三四五六七八九]?", value):
        tens, units = value.split("十")
        return Decimal(
            (digits[tens] if tens else 1) * 10 + (digits[units] if units else 0)
        )
    return None


def _single(question: str, quote: str) -> RuleAnswer | None:
    q, source = (re.sub(r"\s+", "", text) for text in (question, quote))
    rule = re.fullmatch(
        rf"(.+?)超过({_NUMBER})小时(?:必须|需要|须|需)([^，,；;。]+)[，,；;]其他时长未作规定[。.]?",
        source,
    )
    query = re.fullmatch(
        rf"(.+?)恰好({_NUMBER})小时[，,]?(?:是否)?(?:还)?(?:需要|必须|须|需|要)(.+?)吗[？?]",
        q,
    )
    if rule and query is None:
        # An unqualified scalar duration is exact only when its activity matches
        # the source literally. Approximation/range modifiers cannot fit here.
        activity = re.escape(rule[1])
        if not rule[1].startswith("连续"):
            activity = f"(?:{activity}|连续{activity})"
        query = re.fullmatch(
            rf"({activity})({_NUMBER})小时[，,]?(?:是否)?(?:还)?(?:需要|必须|须|需|要)(.+?)吗[？?]",
            q,
        )
    if rule and query:
        threshold, duration = _number(rule[2]), _number(query[2])
        if threshold is None or duration is None:
            return None
        same_topic = rule[1] == query[1] or (
            not rule[1].startswith("连续") and rule[1] == query[1].removeprefix("连续")
        )
        facts = ("duration", rule[1], rule[3], str(threshold), str(duration))
        if not same_topic or rule[3] != query[3]:
            return RuleAnswer(
                "blocked", "所引规则的活动或动作与问题不符，无法据此确定。", facts
            )
        if duration > threshold:
            return RuleAnswer(
                "answer",
                f"{duration}小时超过{threshold}小时，按所引规则需要{rule[3]}。",
                facts,
            )
        return RuleAnswer(
            "unknown",
            f"{duration}小时未超过{threshold}小时；原文明确其他时长未作规定，无法确定是否需要{rule[3]}。",
            facts,
        )
    refund = re.fullmatch(r"仅([^。；]+?)时退还([^。；]+)[。.]?", source)
    if refund:
        negative_query = re.fullmatch(r"并非(.+?)[，,]能退(?:还)?(.+?)吗[？?]", q)
        if (
            negative_query
            and negative_query[1] == refund[1]
            and negative_query[2] == refund[2]
        ):
            return RuleAnswer(
                "answer",
                f"本次明确并非{refund[1]}，不满足所引规则的退款必要条件，不能退还{refund[2]}。",
                ("negative_refund", refund[1], refund[2]),
            )
    return None


def resolve_rule_answer(question: str, quotes: Sequence[str]) -> RuleAnswer | None:
    """Use only validated quotes. Mixed or conflicting recognized rules fail closed.

    None leaves ordinary questions on the existing generation path. A recognized
    unknown/blocked rule must not be delegated to generation. This resolver is
    deliberately limited to the exact forms tested in tests/test_rule_answers.py.
    """
    answers = [_single(question, quote) for quote in quotes]
    recognized = [answer for answer in answers if answer is not None]
    if not recognized:
        return None
    if (
        len(recognized) != len(answers)
        or len({(a.kind, a.facts) for a in recognized}) != 1
    ):
        return RuleAnswer(
            "blocked",
            "所引规则存在差异或包含未能核验的其他条件，无法自动确定答案。",
            (),
        )
    return recognized[0]
