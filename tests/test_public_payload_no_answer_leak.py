"""Pre-answer question payload must not carry the key, explanation or hint."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.question_bank import to_public_question
import app.routers.question_bank_router as qb

ROW = {
    "id": "q1", "concept_id": "c1", "question_type": "mcq_single",
    "question_text": "Which?", "options_json": [{"id": k, "text": k} for k in "ABCD"],
    "correct_option_id": "B", "answer_spec": {"x": 1},
    "explanation": "The answer is B because...", "hint": "Think of B",
    "difficulty": "easy", "cognitive_level": "recall", "marks": 1,
}


def test_public_question_has_no_key_explanation_or_hint():
    out = to_public_question(ROW)
    assert out["explanation"] is None and out["hint"] is None
    flat = repr(out)
    for banned in ("correct_option", "answer_spec", "because", "Think of B"):
        assert banned not in flat


def test_public_columns_exclude_sensitive_fields():
    cols = set(qb.PUBLIC_QUESTION_COLUMNS.split(","))
    assert not cols & {"explanation", "hint", "correct_option_id", "correct_option_ids", "answer_spec", "generation_spec"}


def test_postsubmit_scoring_preserves_explanation():
    from app.question_bank import score_block
    result = score_block([ROW], {ROW['id']: 'B'})[0]
    assert result['is_correct'] is True
    assert result['explanation'] == ROW['explanation']
