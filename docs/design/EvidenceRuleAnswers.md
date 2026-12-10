# Optional exact-rule answers

`await rag.aquery_llm(query, evidence_checker=checker, evidence_rule_answers=True)`
enables a limited deterministic rendering path after citation validation. The
default is false and existing checkers keep the same contract. The option requires
a checker and inherits the non-streaming RAG restrictions of evidence checking.

## Why a separate rendering path

Passing a correct quote to a model does not preserve a computed conclusion. A
local-model query accepted the rule "more than five hours requires registration"
yet generated "seven hours does not require registration". This path recomputes
supported facts from the validated quote and question. It never trusts an answer
or a purported calculation supplied by the checker.

## Recognized forms

- A Chinese question about exactly Y hours (including an unqualified scalar such
  as `盘点七小时，要登记加班吗？`), and one complete quoted rule stating
  that activity beyond X hours requires an action and other durations are
  unspecified. Activity and action must match. Arabic integers/decimals and
  selected Chinese integers below 100 are supported, in hours only. No unit
  conversion, synonym inference or free-text policy interpretation is performed.
  The unqualified scalar form requires a literal activity match to the source.
  Approximation or interval wording such as `约`, `至少`, `不到`, `左右` or `5-7`
  does not become an exact duration. Those unmatched forms retain the ordinary
  model path, with its existing limitations; this is not interval reasoning.
- A quoted necessary refund condition `only CONDITION then refund OBJECT`, and a
  question explicitly stating `not CONDITION` with the identical condition and
  object text. This supports a negative conclusion. Satisfying a necessary
  condition alone does not create a deterministic affirmative answer.

`rule_answers.py` is deliberately a small parser, not a general rule engine.
Phrases outside these forms retain the model path, including unrecognized policy
wording, permissions, and software questions. This option cannot make those
answers universally reliable.

## Rendering and uncertainty

Known supported rule conclusions are composed directly into the response, with
their original citations. They are excluded from the model prompt. When all
supported questions are resolved this way, no generation call is made and
`llm_response.llm_generated` is false. Ordinary unresolved questions may still
generate in a mixed request; that text retains the usual model limitations.

Recognized unknown, out-of-scope, mixed or conflicting rule evidence produces a
non-definitive notice, removes the item's accepted citations and recomputes the
overall evidence status. It does not fall back to the model. Original validated
citations remain in `evidence.rule_answers` for auditing, and are displayed as
sources for the uncertainty notice. No evidence is fabricated or reclassified
as a definitive answer merely to avoid an empty response.

Multiple recognized quotes must agree on the canonical facts and conclusion.
An unrecognized additional quote beside a recognized rule blocks automatic
resolution because it could introduce an exception. This is intentionally
conservative and can decline cases a human could resolve.

When the checker supplied no accepted quote, existing insufficient-evidence
behavior remains; the renderer cannot recover evidence discarded upstream.
Retrieval and the semantic checker's accuracy remain separate requirements.

## Validation and historical experiments

`tests/test_rule_answers.py` covers the normal SDK route, no model invocation for
verified conclusions, negative necessary conditions, uncertainty downgrade,
conflicting/mixed evidence, decimal boundaries and default compatibility.

This change follows the earlier published feature commit. Historical frozen
experiments hash the old SDK source; reproduce them at that commit or their
recorded source snapshot. Their manifests should fail rather than silently run
the changed source and present a historical result as reproducible.
