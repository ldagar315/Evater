"""Offline Class 10 release builder. Pure functions, no database."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import pytest
from etl import class10_release as r


def _row(i, **kw):
    base = {
        "draft_id": f"g10-science-ch03-source-exercise-{i:02d}", "class_level": 10, "subject": "Science",
        "chapter_number": 3, "chapter_name": "Example Chapter", "topic": "reactivity-series",
        "question_type": "mcq", "question_text": f"Which option is correct for question number {i}?",
        "options": [{"id": k, "text": f"option {k} {i}"} for k in "ABCD"], "correct_option_id": "B",
        "model_answer": "Because B follows from the source text.", "marks": 1, "difficulty": "easy",
        "source_url": "https://ncert.nic.in/textbook/pdf/example.pdf", "source_pages": [4], "source_question": f"ex-{i}",
        "provenance": "reworked", "rights_basis": "unresolved", "answer_check": "recomputed by hand",
        "exam_scope": "core", "review_state": "review", "publication_approved": False,
    }
    base.update(kw)
    return base


def _write(tmp_path, rows, subject="science", ch="ch03"):
    d = tmp_path / subject / ch
    d.mkdir(parents=True, exist_ok=True)
    (d / "bank.json").write_text(json.dumps(rows))
    return tmp_path


def test_stage_only_learner_gradable_types_and_nothing_is_published(tmp_path):
    rows = [_row(1), _row(2), _row(3, question_type="short_answer", options=[], correct_option_id=None)]
    built = r.build(_write(tmp_path, rows))
    assert built["report"]["staged_questions"] == 2 and built["report"]["archive_only_skipped"] == 1
    assert {q["status"] for q in built["question_bank"]} == {"review"}
    assert {c["status"] for c in built["chapters"]} == {"draft"} and built["curriculum_versions"][0]["status"] == "draft"
    assert built["approved_question_ids"] == []
    assert r.stage_sql(built).rstrip().endswith("ROLLBACK;")
    assert r.stage_sql(built, commit=True).rstrip().endswith("COMMIT;")


def test_ids_are_deterministic_and_never_class_8(tmp_path):
    a = r.build(_write(tmp_path, [_row(1)]))
    assert a["question_bank"][0]["id"] == r.build(tmp_path)["question_bank"][0]["id"]
    from etl.class8_science_catalog import CURRICULUM_VERSION_ID, chapter_id
    assert r.curriculum_id("Science") != CURRICULUM_VERSION_ID and r.chapter_id("Science", 3) != chapter_id(3)


def test_approval_needs_flag_and_established_rights(tmp_path):
    rows = [_row(1, publication_approved=True), _row(2, publication_approved=True, rights_basis="written permission 2026-11-30"),
            _row(3, rights_basis="written permission 2026-11-30")]
    built = r.build(_write(tmp_path, rows))
    assert len(built["approved_question_ids"]) == 1


@pytest.mark.parametrize("patch,msg", [
    ({"class_level": 8}, "class_level"), ({"source_url": "http://x"}, "https"), ({"chapter_number": 14}, "out of range"),
    ({"answer_check": ""}, "answer_check"), ({"correct_option_id": "Z"}, ""), ({"subject": "English"}, "unknown subject"),
])
def test_bad_rows_fail_closed(tmp_path, patch, msg):
    with pytest.raises(Exception, match=msg):
        r.build(_write(tmp_path, [_row(1, **patch)]))


def test_duplicate_ids_and_stems_rejected(tmp_path):
    with pytest.raises(r.Class10ReleaseError, match="duplicate draft_id"):
        r.build(_write(tmp_path, [_row(1), _row(1)]))
    with pytest.raises(r.Class10ReleaseError, match="duplicate"):
        r.build(_write(tmp_path, [_row(1), _row(2, question_text=_row(1)["question_text"], options=_row(1)["options"])]))


def test_publish_sql_requires_approved_rows_in_selected_chapters(tmp_path):
    built = r.build(_write(tmp_path, [_row(1, publication_approved=True, rights_basis="permission")]))
    sql = r.publish_sql(built, chapters=[("science", 3)])
    assert "status='published'" in sql and sql.rstrip().endswith("ROLLBACK;")
    with pytest.raises(r.Class10ReleaseError):
        r.publish_sql(built, chapters=[("science", 4)])


def test_numerical_rows_follow_the_live_grader(tmp_path):
    from app.question_bank import _score_deterministic_question as score
    num = _row(1, question_type="numerical", options=[], correct_option_id=None,
               question_text="A resistor of 4 ohm carries 3 A. Find the potential difference in volts.",
               answer_spec={"expected_value": 12, "tolerance": 0.01, "unit": "volts"})
    built = r.build(_write(tmp_path, [num, _row(2)]))
    q = next(x for x in built["question_bank"] if x["question_type"] == "numerical")
    live = {"question_type": "numerical", "answer_spec": q["answer_spec"], "marks": q["marks"], "options": []}
    assert score(live, "12")["is_correct"] and score(live, "12.005")["is_correct"] and not score(live, "13")["is_correct"]
    assert not score(live, "12 V")["is_correct"]  # units cannot be typed: put them in the question text


@pytest.mark.parametrize("spec,msg", [({}, "expected_value"), ({"expected_value": 2.5}, "tolerance"), ({"expected_value": 3, "unit": "cm"}, "unit")])
def test_numerical_guards(tmp_path, spec, msg):
    row = _row(1, question_type="numerical", options=[], correct_option_id=None, answer_spec=spec,
               question_text="Find the value of the quantity described in this question.")
    with pytest.raises(r.Class10ReleaseError, match=msg):
        r.build(_write(tmp_path, [row]))


def _match_row(i=1, **kw):
    prompts = [{"id": f"p{n}", "text": t} for n, t in enumerate(["Mg", "O2", "MgO"], 1)]
    base = _row(i, question_type="matching", options=[], correct_option_id=None, marks=3,
                question_text="Balance Mg + O2 -> MgO. Choose the smallest whole-number coefficient for each formula.",
                render_config={"prompts": prompts, "choices": [{"id": str(k), "text": str(k)} for k in range(1, 5)],
                               "prompt_style": "chemical_formula"},
                answer_spec={"pairs": {"p1": "2", "p2": "1", "p3": "2"}})
    base.update(kw)
    return base


def test_matching_row_stages_with_normalised_formulas_and_pairs(tmp_path):
    built = r.build(_write(tmp_path, [_match_row()]))
    q = built["question_bank"][0]
    assert q["question_type"] == "matching" and q["status"] == "review" and built["report"]["archive_only_skipped"] == 0
    assert [p["text"] for p in q["render_config"]["prompts"]] == ["Mg", "O\u2082", "MgO"]
    assert "\u2192" in q["question_text"] and q["answer_spec"]["pairs"] == {"p1": "2", "p2": "1", "p3": "2"}


@pytest.mark.parametrize("kw,msg", [
    ({"answer_spec": {"pairs": {"p1": "2", "p2": "1"}}}, "cover every prompt"),
    ({"answer_spec": {"pairs": {"p1": "2", "p2": "1", "p3": "9"}}}, "existing choice ids"),
    ({"marks": 2}, "multiple of the number of prompts"),
    ({"marks": 4}, "multiple of the number of prompts"),
    ({"options": [{"id": "A", "text": "x"}]}, "no options"),
    ({"render_config": {"prompts": [{"id": "p1", "text": "a"}], "choices": []}}, "needs render_config"),
])
def test_matching_rejects_bad_rows(tmp_path, kw, msg):
    with pytest.raises(r.Class10ReleaseError, match=msg):
        r.build(_write(tmp_path, [_match_row(**kw)]))


def test_normalize_formula_is_idempotent():
    assert r.normalize_formula("Ca(OH)2 + H2O -> C12H22O11") == "Ca(OH)\u2082 + H\u2082O \u2192 C\u2081\u2082H\u2082\u2082O\u2081\u2081"
    assert r.normalize_formula(r.normalize_formula("H2")) == "H\u2082"


def test_matching_grader_partial_marks_and_no_leak():
    from app.question_bank import _score_deterministic_question, to_public_question
    q = r.build.__globals__  # noqa: F841 (keep import path exercised)
    row = {"id": "q", "concept_id": "c", "question_type": "matching", "question_text": "t", "options_json": [], "difficulty": "easy",
           "cognitive_level": "apply", "marks": 3, "render_config": {"prompts": [], "choices": []},
           "answer_spec": {"pairs": {"p1": "2", "p2": "1", "p3": "2"}}}
    assert _score_deterministic_question(row, {"p1": "2", "p2": "1", "p3": "2"})["marks_awarded"] == 3
    assert _score_deterministic_question(row, {"p1": "2", "p2": "1", "p3": "3"})["marks_awarded"] == 2
    assert _score_deterministic_question(row, None)["marks_awarded"] == 0
    assert "pairs" not in repr(to_public_question(row))


def test_balancing_converter_builds_stageable_unapproved_rows(tmp_path):
    from etl.balancing_to_bank import to_row
    c = {"id": "x-1", "formula_order": ["HCl", "Ca", "CaCl2", "H2"], "answer_coefficients": [2, 1, 1, 1], "source_url": "https://example.org/b.epub",
         "attribution": "Siyavula, CC BY 4.0", "answer_check": "nullspace", "source_task": "t"}
    row = to_row(c, 2, "Acids, Bases and Salts", "acid-reactions", "HCl + Ca -> CaCl2 + H2", adapted=True)
    built = r.build(_write(tmp_path, [row]))
    q = built["question_bank"][0]
    assert "balancing only" in q["question_text"] and q["render_config"]["prompts"][2]["text"] == "CaCl\u2082"
    assert built["report"]["approved_for_publish"] == 0 and q["status"] == "review"


def test_matching_summaries_use_formula_and_choice_text_not_ids():
    from app.question_bank import _score_deterministic_question
    row = {"id": "q", "concept_id": "c", "question_type": "matching", "question_text": "t", "options_json": [], "difficulty": "easy",
           "cognitive_level": "apply", "marks": 3,
           "render_config": {"prompts": [{"id": "p1", "text": "Mg"}, {"id": "p2", "text": "O\u2082"}, {"id": "p3", "text": "MgO"}],
                             "choices": [{"id": str(k), "text": str(k)} for k in range(1, 5)]},
           "answer_spec": {"pairs": {"p1": "2", "p2": "1", "p3": "2"}}}
    res = _score_deterministic_question(row, {"p1": "2", "p2": "1"})
    assert res["answer_summary"] == "Mg: 2; O\u2082: 1; MgO: not chosen"
    assert res["correct_answer_summary"] == "Mg: 2; O\u2082: 1; MgO: 2" and res["marks_awarded"] == 2
    assert "p1" not in res["correct_answer_summary"]


def test_converter_cli_uses_explicit_paths_and_exclusions(tmp_path):
    from etl.balancing_to_bank import main
    cand = [{"id": "a-1", "formula_order": ["N2", "H2", "NH3"], "answer_coefficients": [1, 3, 2], "source_url": "https://example.org/b.epub",
             "attribution": "Siyavula, CC BY 4.0. No endorsement implied.", "answer_check": "nullspace", "source_item": "t"},
            {"id": "a-2", "formula_order": ["Mg", "O2", "MgO"], "answer_coefficients": [2, 1, 2], "source_url": "https://example.org/b.epub",
             "attribution": "Siyavula, CC BY 4.0.", "answer_check": "nullspace", "source_item": "t"}]
    src = tmp_path / "cands.json"; src.write_text(json.dumps(cand))
    out = tmp_path / "class10"
    assert main(["--out", str(out), "--batch", f"{src}|1|Chemical Reactions and Equations|balancing|0", "--exclude", "a-1"]) == 0
    built = r.build(out)
    assert built["report"]["staged_questions"] == 1 and "creativecommons.org/licenses/by/4.0" in built["question_bank"][0]["source_attribution_display"]


def test_converter_preserves_explicit_free_source_credit():
    from etl.balancing_to_bank import attribution
    c = {"attribution": "Siyavula Education, Everything Maths and Sciences. Source freely available at www.siyavula.com. CC BY 4.0. No endorsement implied.", "source_url": "https://www.siyavula.com/book.epub"}
    notice = attribution(c, False)
    assert "Source freely available at www.siyavula.com." in notice
    assert notice.count("No endorsement implied.") == 1
    assert "Changed by Evater:" in notice
