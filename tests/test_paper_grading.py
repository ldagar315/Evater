from backend.app.paper_grading import grade_paper


def _objective(**over):
    q = {
        "id": "q1",
        "question_type": "objective",
        "question_text": "Which gas do plants take in?",
        "marks": 1,
        "options_json": [{"id": "a", "text": "Oxygen"}, {"id": "b", "text": "Carbon dioxide"}],
        "correct_option_id": "b",
        "explanation": "Plants take in carbon dioxide for photosynthesis.",
    }
    q.update(over)
    return q


def _written(**over):
    q = {
        "id": "q2",
        "question_type": "short",
        "question_text": "Why does a puri puff?",
        "marks": 3,
        "model_answer": "Steam forms inside the dough and pushes it outward.",
        "marking_criteria": [
            "mentions steam or water turning to vapour",
            "mentions the dough expanding or puffing",
            "mentions heat from the oil",
        ],
    }
    q.update(over)
    return q


def test_objective_marks_exactly():
    graded = grade_paper([_objective()], {"q1": "b"})
    assert graded.marks[0].awarded == 1.0
    assert graded.awarded_marks == 1.0
    assert graded.total_marks == 1


def test_objective_wrong_and_blank_score_zero():
    wrong = grade_paper([_objective()], {"q1": "a"})
    blank = grade_paper([_objective()], {})
    assert wrong.marks[0].awarded == 0.0
    assert blank.marks[0].awarded == 0.0
    assert "No answer given" in blank.marks[0].feedback


def test_written_marks_follow_criteria_not_impression():
    seen = {}

    def judge(question):
        seen["criteria"] = question["marking_criteria"]
        return [True, False, True]

    graded = grade_paper([_written()], {"q2": "Steam pushes the dough out as the oil heats it."}, judge=judge)
    assert seen["criteria"] == _written()["marking_criteria"]
    # two of three criteria met, so two of three marks, in half-mark steps
    assert graded.marks[0].awarded == 2.0
    assert graded.awarded_marks == 2.0


def test_written_rounds_to_half_marks():
    def judge(question):
        return [True, False, False, False, False, False]

    question = _written(marks=5, marking_criteria=[f"criterion {i}" for i in range(6)])
    graded = grade_paper([question], {"q2": "something"}, judge=judge)
    # 5 marks over 6 criteria is 0.83, awarded in half marks as 1.0
    assert graded.marks[0].awarded == 1.0


def test_written_full_marks_shows_model_answer():
    graded = grade_paper([_written()], {"q2": "full answer"}, judge=lambda q: [True, True, True])
    assert graded.marks[0].awarded == 3.0
    assert "Full marks" in graded.marks[0].feedback
    assert "Steam forms" in graded.marks[0].feedback


def test_written_missing_answer_is_zero_without_judging():
    def judge(question):
        raise AssertionError("an unanswered question must not be sent to the judge")

    graded = grade_paper([_written()], {}, judge=judge)
    assert graded.marks[0].awarded == 0.0
    assert len(graded.marks[0].criteria_hit) == 3


def test_missing_points_are_named_in_feedback():
    graded = grade_paper([_written()], {"q2": "Steam forms."}, judge=lambda q: [True, False, False])
    assert "Missing" in graded.marks[0].feedback
    assert "mentions the dough expanding or puffing" in graded.marks[0].feedback


def test_paper_totals_add_up():
    graded = grade_paper(
        [_objective(), _written()],
        {"q1": "b", "q2": "full answer"},
        judge=lambda q: [True, True, True],
    )
    assert graded.total_marks == 4
    assert graded.awarded_marks == 4.0
