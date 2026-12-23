"""Mark a submitted sample paper.

Objective questions are marked exactly: the chosen option is either the key or
it is not, and there is nothing for a model to decide.

Written answers are marked against the paper's own marking criteria, one
criterion at a time. The mark is the share of criteria the answer meets, so the
student can see which ideas earned marks and which were missing, and the same
answer marks the same way twice. A written question cannot exist without
criteria (the table enforces it), so there is no path where a mark comes from a
model's overall impression of an answer.

Token use is reported with the result so the cost of a graded paper is measured
rather than estimated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from .config import get_settings

# A written answer's mark is awarded in half marks, the way a paper is marked by
# hand, and never exceeds the question's own marks.
MARK_STEP = 0.5


@dataclass
class QuestionMark:
    question_id: str
    awarded: float
    max_marks: int
    feedback: str
    criteria_hit: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class GradedPaper:
    marks: List[QuestionMark]
    awarded_marks: float
    total_marks: int
    tokens: Dict[str, Optional[int]] = field(default_factory=dict)


class GradingUnavailable(RuntimeError):
    """Raised when a written answer could not be marked at all."""


class CriterionJudge:
    """Decides which marking criteria an answer meets.

    The default judge asks the configured model, with the question, the model
    answer and the criteria in front of it, and requires one yes/no per
    criterion in order. Tests pass their own callable.
    """

    def __init__(self, judge: Optional[Callable[[Dict[str, Any]], Sequence[bool]]] = None) -> None:
        self._judge = judge
        self.tokens: Dict[str, Optional[int]] = {"prompt_tokens": 0, "completion_tokens": 0}

    def judge(self, question: Dict[str, Any], answer: str) -> List[bool]:
        if self._judge is not None:
            return list(self._judge(question))
        return self._judge_with_model(question, answer)

    def _judge_with_model(self, question: Dict[str, Any], answer: str) -> List[bool]:
        import dspy

        criteria = [str(c) for c in (question.get("marking_criteria") or [])]

        class JudgeCriteria(dspy.Signature):
            """Decide, criterion by criterion, which ideas this student's answer contains.

            Judge only what the answer says. Do not give credit for what the student
            probably meant. An answer that states a criterion in different words still
            meets it; an answer that merely repeats the question does not.
            """

            question: str = dspy.InputField()
            model_answer: str = dspy.InputField()
            criteria: list[str] = dspy.InputField(desc="The marking criteria, in order.")
            answer: str = dspy.InputField()
            met: list[bool] = dspy.OutputField(desc="One true/false per criterion, same order and same length.")

        lm = dspy.LM("groq/openai/gpt-oss-120b", api_key=get_settings().groq_api_key, temperature=0)
        judge = dspy.Predict(JudgeCriteria)
        try:
            with dspy.context(lm=lm):
                result = judge(
                    question=str(question.get("question_text") or ""),
                    model_answer=str(question.get("model_answer") or ""),
                    criteria=criteria,
                    answer=answer,
                )
        except Exception as exc:  # network, rate limit, bad key
            raise GradingUnavailable(str(exc)) from exc

        self._record_usage(lm)
        met = list(getattr(result, "met", []) or [])
        if len(met) != len(criteria):
            # A judge that does not answer every criterion is not trusted to
            # invent the rest: the paper fails rather than awards a made-up mark.
            raise GradingUnavailable("the judge did not answer every criterion")
        return [bool(m) for m in met]

    def _record_usage(self, lm: Any) -> None:
        try:
            entry = lm.history[-1]
            usage = entry.get("usage") or {}
            self.tokens["prompt_tokens"] = (self.tokens["prompt_tokens"] or 0) + int(usage.get("prompt_tokens") or 0)
            self.tokens["completion_tokens"] = (self.tokens["completion_tokens"] or 0) + int(
                usage.get("completion_tokens") or 0
            )
        except Exception:
            # Usage reporting must never fail a marked paper.
            pass


def _round_to_step(value: float) -> float:
    return round(value / MARK_STEP) * MARK_STEP


def grade_paper(
    questions: Sequence[Dict[str, Any]],
    answers: Dict[str, str],
    judge: Optional[Callable[[Dict[str, Any]], Sequence[bool]]] = None,
) -> GradedPaper:
    """Mark one student's answers against a paper's questions.

    `questions` are the paper's rows including the answer key, which only the
    backend holds. `answers` maps question id to the student's answer: the
    chosen option id for an objective question, their written text otherwise.
    """
    criterion_judge = CriterionJudge(judge)
    marks: List[QuestionMark] = []
    total_marks = 0

    for question in questions:
        question_id = str(question["id"])
        max_marks = int(question["marks"])
        total_marks += max_marks
        answer = (answers.get(question_id) or "").strip()

        if question["question_type"] == "objective":
            correct = str(question.get("correct_option_id") or "")
            is_right = bool(answer) and answer == correct
            marks.append(
                QuestionMark(
                    question_id=question_id,
                    awarded=float(max_marks) if is_right else 0.0,
                    max_marks=max_marks,
                    feedback=(
                        "Correct."
                        if is_right
                        else ("No answer given." if not answer else "Not correct.")
                    )
                    + (f" {question.get('explanation')}" if question.get("explanation") else ""),
                    criteria_hit=[],
                )
            )
            continue

        criteria = [str(c) for c in (question.get("marking_criteria") or [])]
        if not answer:
            marks.append(
                QuestionMark(
                    question_id=question_id,
                    awarded=0.0,
                    max_marks=max_marks,
                    feedback="No answer given.",
                    criteria_hit=[{"criterion": c, "met": False} for c in criteria],
                )
            )
            continue

        met = criterion_judge.judge(question, answer)
        met_count = sum(1 for m in met if m)
        awarded = _round_to_step(float(max_marks) * met_count / max(len(criteria), 1))
        awarded = min(awarded, float(max_marks))

        hit = [{"criterion": c, "met": bool(m)} for c, m in zip(criteria, met)]
        missing = [h["criterion"] for h in hit if not h["met"]]
        if met_count == len(criteria):
            feedback = f"Full marks. {question.get('model_answer') or ''}".strip()
        elif met_count == 0:
            feedback = "None of the expected points came through. " + (
                f"Model answer: {question.get('model_answer')}" if question.get("model_answer") else ""
            )
        else:
            feedback = "Missing: " + "; ".join(missing) + "."
            if question.get("model_answer"):
                feedback += f" Model answer: {question['model_answer']}"
        marks.append(
            QuestionMark(
                question_id=question_id,
                awarded=awarded,
                max_marks=max_marks,
                feedback=feedback.strip(),
                criteria_hit=hit,
            )
        )

    return GradedPaper(
        marks=marks,
        awarded_marks=round(sum(m.awarded for m in marks), 2),
        total_marks=total_marks,
        tokens=dict(criterion_judge.tokens),
    )
