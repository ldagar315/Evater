"""The paper of the day, and what happens when a student submits it.

Two endpoints:

    GET  /api/v1/sample-papers/today      the published paper, without the answer key
    GET  /api/v1/sample-papers/{id}/submission  the caller's own saved answers and marks
    POST /api/v1/sample-papers/{id}/submit  mark the answers and return the marks

The answer key never leaves the backend: the paper read selects question columns
explicitly and never asks for correct_option_id, model_answer, marking_criteria
or explanation, and the read that does need them uses the service client.

A submission is per student per paper, so re-submitting replaces the previous
marks instead of stacking attempts.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..auth import AuthContext, require_user
from ..paper_grading import GradingUnavailable, grade_paper
from ..supabase_client import create_supabase_client, create_supabase_service_client

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require_user)])

PAPER_COLUMNS = "id,slug,title,class_level,subject,publish_date,duration_minutes,total_marks,status"
QUESTION_PUBLIC_COLUMNS = "id,paper_id,position,section,question_type,question_text,options_json,marks"
QUESTION_KEY_COLUMNS = QUESTION_PUBLIC_COLUMNS + ",correct_option_id,model_answer,marking_criteria,explanation"


class SamplePaperQuestion(BaseModel):
    id: str
    position: int
    section: str
    question_type: str
    question_text: str
    options_json: Optional[Any] = None
    marks: int


class SamplePaper(BaseModel):
    id: str
    slug: str
    title: str
    class_level: int
    subject: str
    publish_date: str
    duration_minutes: int
    total_marks: int


class TodayPaperResponse(BaseModel):
    paper: Optional[SamplePaper] = None
    questions: List[SamplePaperQuestion] = Field(default_factory=list)


class SamplePaperSubmission(BaseModel):
    answers: Dict[str, str] = Field(default_factory=dict)


class QuestionMarkResponse(BaseModel):
    question_id: str
    awarded: float
    max_marks: int
    feedback: str
    criteria_hit: List[Dict[str, Any]] = Field(default_factory=list)


class MarkedPaperResponse(BaseModel):
    submission_id: str
    awarded_marks: float
    total_marks: int
    marks: List[QuestionMarkResponse]
    tokens: Dict[str, Optional[int]] = Field(default_factory=dict)


class SavedSubmission(BaseModel):
    submission_id: str
    answers: Dict[str, str] = Field(default_factory=dict)
    awarded_marks: float
    total_marks: int
    submitted_at: str
    marks: List[QuestionMarkResponse] = Field(default_factory=list)


class SavedSubmissionResponse(BaseModel):
    submission: Optional[SavedSubmission] = None


def _today_paper_row() -> Optional[Dict[str, Any]]:
    service = create_supabase_service_client()
    result = (
        service.table("sample_papers")
        .select(PAPER_COLUMNS)
        .eq("status", "published")
        .lte("publish_date", date.today().isoformat())
        .order("publish_date", desc=True)
        .limit(1)
        .execute()
    )
    rows = result.data or []
    return rows[0] if rows else None


@router.get("/sample-papers/today", response_model=TodayPaperResponse)
def get_today_paper(auth: AuthContext = Depends(require_user)) -> TodayPaperResponse:
    paper = _today_paper_row()
    if not paper:
        return TodayPaperResponse(paper=None, questions=[])

    client = create_supabase_client(auth.jwt)
    questions = (
        client.table("sample_paper_questions")
        .select(QUESTION_PUBLIC_COLUMNS)
        .eq("paper_id", paper["id"])
        .order("position")
        .execute()
    )
    return TodayPaperResponse(
        paper=SamplePaper(**paper),
        questions=[SamplePaperQuestion(**q) for q in (questions.data or [])],
    )


@router.get("/sample-papers/{paper_id}/submission", response_model=SavedSubmissionResponse)
def get_saved_submission(
    paper_id: str,
    auth: AuthContext = Depends(require_user),
) -> SavedSubmissionResponse:
    """The caller's own submission for this paper, so a reload can restore it.

    Answers and marks only. The answer key is not read here.
    """
    service = create_supabase_service_client()
    rows = (
        service.table("sample_paper_submissions")
        .select("id,answers,status,total_marks,awarded_marks,submitted_at")
        .eq("paper_id", paper_id)
        .eq("user_id", auth.user.id)
        .limit(1)
        .execute()
    ).data or []
    if not rows:
        return SavedSubmissionResponse(submission=None)

    submission = rows[0]
    marks = (
        service.table("sample_paper_marks")
        .select("question_id,awarded,max_marks,feedback,criteria_hit")
        .eq("submission_id", submission["id"])
        .execute()
    ).data or []
    answers = submission.get("answers") or {}
    return SavedSubmissionResponse(
        submission=SavedSubmission(
            submission_id=submission["id"],
            answers={str(key): str(value) for key, value in answers.items()},
            awarded_marks=float(submission.get("awarded_marks") or 0),
            total_marks=int(submission.get("total_marks") or 0),
            submitted_at=str(submission.get("submitted_at") or ""),
            marks=[QuestionMarkResponse(**mark) for mark in marks],
        )
    )


@router.post("/sample-papers/{paper_id}/submit", response_model=MarkedPaperResponse)
def submit_paper(
    paper_id: str,
    submission: SamplePaperSubmission,
    auth: AuthContext = Depends(require_user),
) -> MarkedPaperResponse:
    service = create_supabase_service_client()

    paper_rows = (
        service.table("sample_papers")
        .select(PAPER_COLUMNS)
        .eq("id", paper_id)
        .eq("status", "published")
        .limit(1)
        .execute()
    ).data or []
    if not paper_rows:
        raise HTTPException(status_code=404, detail="Paper not found.")
    paper = paper_rows[0]

    # The answer key is read with the service client only, and only here.
    questions = (
        service.table("sample_paper_questions")
        .select(QUESTION_KEY_COLUMNS)
        .eq("paper_id", paper_id)
        .order("position")
        .execute()
    ).data or []
    if not questions:
        raise HTTPException(status_code=409, detail="This paper has no questions yet.")

    try:
        graded = grade_paper(questions, submission.answers)
    except GradingUnavailable as exc:
        logger.warning("sample paper grading unavailable paper=%s: %s", paper_id, exc)
        raise HTTPException(
            status_code=503,
            detail="We could not mark the written answers just now. Your answers are saved; try submitting again.",
        )

    submitted = (
        service.table("sample_paper_submissions")
        .upsert(
            {
                "paper_id": paper_id,
                "user_id": auth.user.id,
                "answers": submission.answers,
                "status": "graded",
                "total_marks": graded.total_marks,
                "awarded_marks": graded.awarded_marks,
                "graded_at": "now()",
            },
            on_conflict="paper_id,user_id",
        )
        .execute()
    ).data or []
    if not submitted:
        raise HTTPException(status_code=500, detail="Could not save the submission.")
    submission_id = submitted[0]["id"]

    service.table("sample_paper_marks").delete().eq("submission_id", submission_id).execute()
    service.table("sample_paper_marks").insert(
        [
            {
                "submission_id": submission_id,
                "question_id": mark.question_id,
                "awarded": mark.awarded,
                "max_marks": mark.max_marks,
                "feedback": mark.feedback,
                "criteria_hit": mark.criteria_hit,
            }
            for mark in graded.marks
        ]
    ).execute()

    logger.info(
        "sample paper graded paper=%s user=%s awarded=%s/%s tokens=%s",
        paper_id,
        auth.user.id,
        graded.awarded_marks,
        graded.total_marks,
        graded.tokens,
    )

    return MarkedPaperResponse(
        submission_id=submission_id,
        awarded_marks=graded.awarded_marks,
        total_marks=graded.total_marks,
        marks=[QuestionMarkResponse(**mark.__dict__) for mark in graded.marks],
        tokens=graded.tokens,
    )
