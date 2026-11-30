from __future__ import annotations

import logging
import secrets
from time import perf_counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from ..auth import AuthContext, require_user
from ..models import (
    QuestionBankAnswer,
    QuestionBankBlockResponse,
    QuestionBankBlockSubmission,
    QuestionFlagResponse,
    ReviewTestRequest,
    QuestionBankTestRequest,
    QuestionBankTestResponse,
    ChapterListResponse,
    ConceptTestRequest,
    PracticeTargetResponse,
)
from ..question_bank import (
    QuestionBankError,
    pick_review_focus,
    build_routing_decision,
    score_block,
    select_question_block,
    to_public_question,
    update_mastery,
)
from .leaderboard_router import _parallel, award_completed_practice
from ..supabase_client import create_supabase_service_client, run_with_retry

logger = logging.getLogger(__name__)
router = APIRouter(dependencies=[Depends(require_user)])
capabilities_router = APIRouter()


@capabilities_router.get("/practice-capabilities")
def practice_capabilities() -> Dict[str, int]:
    # Public deployment contract only. No account, curriculum or bank data.
    return {"concept_test_contract": 1}


# explanation and hint are deliberately excluded: they can reveal the answer, so they
# are only served after submit via the service-role answer_rows select.
PUBLIC_QUESTION_COLUMNS = (
    "id,chapter_id,concept_id,question_type,question_text,options_json,"
    "difficulty,cognitive_level,skill_tags,misconception_tags,question_style,"
    "estimated_time_seconds,marks,media_json,option_media_json,render_config,source_attribution_display"
)


def _user_id(auth: AuthContext) -> str:
    return str(auth.user.id)


def _one(data: Any) -> Dict[str, Any] | None:
    if isinstance(data, list):
        return data[0] if data else None
    return data if isinstance(data, dict) else None


def _mastery_map(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row["concept_id"]): row for row in rows}


def _submitted_value(answer: QuestionBankAnswer) -> Any:
    return answer.answer if answer.answer is not None else answer.selected_option_id


def _submitted_json(answer: QuestionBankAnswer) -> Dict[str, Any]:
    value = _submitted_value(answer)
    return value if isinstance(value, dict) else {"value": value}


def _question_response(
    test_id: str,
    block_number: int,
    block_size: int,
    question_count: int,
    questions: List[Dict[str, Any]],
    routing: Dict[str, Any],
) -> QuestionBankTestResponse:
    return QuestionBankTestResponse(
        test_id=test_id,
        block_number=block_number,
        block_size=block_size,
        question_count=question_count,
        questions=[to_public_question(question) for question in questions],
        routing=routing,
    )


def _load_published_questions(client: Any, chapter_id: str) -> List[Dict[str, Any]]:
    response = (
        client.table("question_bank")
        .select(PUBLIC_QUESTION_COLUMNS)
        .eq("chapter_id", chapter_id)
        .eq("status", "published")
        .execute()
    )
    return response.data or []


def _load_published_questions_for_concepts(client: Any, concept_ids: List[str]) -> List[Dict[str, Any]]:
    if not concept_ids:
        return []
    response = (
        client.table("question_bank")
        .select(PUBLIC_QUESTION_COLUMNS)
        .in_("concept_id", [str(value) for value in concept_ids])
        .eq("status", "published")
        .execute()
    )
    return response.data or []


def _load_mastery_all_chapters(
    client: Any,
    user_id: str,
    chapter_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    query = (
        client.table("concept_mastery")
        .select(
            "concept_id,chapter_id,mastery_score,attempt_count,correct_count,"
            "last_difficulty,last_attempted_at,misconception_signals"
        )
        .eq("user_id", user_id)
    )
    if chapter_ids:
        query = query.in_("chapter_id", [str(value) for value in chapter_ids])
    return query.execute().data or []


def _load_mastery(client: Any, user_id: str, chapter_id: str) -> List[Dict[str, Any]]:
    response = (
        client.table("concept_mastery")
        .select("concept_id,mastery_score,attempt_count,correct_count,last_difficulty")
        .eq("user_id", user_id)
        .eq("chapter_id", chapter_id)
        .execute()
    )
    return response.data or []


@router.get("/chapters", response_model=ChapterListResponse)
def list_question_bank_chapters(
    subject: Optional[str] = None,
    grade: int = Query(8, ge=1, le=12),
    auth: AuthContext = Depends(require_user),
) -> ChapterListResponse:
    """Return the published chapters for one grade (default 8) available for practice.

    Defaults to Science for backward compatibility; pass ?subject=<name> (for
    example Mathematics) to list chapters for another subject.
    """
    # Authentication is enforced by require_user; the catalogue itself is
    # public question-bank data and is read with the server-only client.
    client_started = perf_counter()
    client = create_supabase_service_client()
    query_started = perf_counter()
    # The chapters -> curriculum_versions FK makes this a many-to-one join.
    # !inner is required: a published chapter must not leak from a draft,
    # retired, other-grade or other-subject curriculum. One PostgREST read
    # replaces the old two serial catalogue reads, without caching status.
    chapter_response = (
        client.table("chapters")
        .select("id,sequence_number,title,description,curriculum_version_id,"
                "curriculum_versions!inner(id)")
        .eq("curriculum_versions.grade", grade)
        .eq("curriculum_versions.subject", subject or "Science")
        .eq("curriculum_versions.status", "published")
        .eq("status", "published")
        .order("sequence_number")
        .execute()
    )
    query_finished = perf_counter()
    # Successful catalogue requests only. Durations and bounded subject labels,
    # never JWTs, user IDs, request headers, rows, keys, or exceptions. This is
    # phase measurement, not evidence that cold starts or network time vanished.
    logger.info(
        "chapter_catalogue_timing auth_ms=%s client_ms=%.1f query_ms=%.1f subject=%s",
        "unknown" if auth.validation_ms is None else f"{auth.validation_ms:.1f}",
        (query_started - client_started) * 1000,
        (query_finished - query_started) * 1000,
        subject if subject in {"Science", "Mathematics"} else "other" if subject else "Science",
    )
    # Keep the existing public response shape and never expose join metadata.
    return {"chapters": [
        {key: row[key] for key in (
            "id", "sequence_number", "title", "description", "curriculum_version_id"
        )}
        for row in (chapter_response.data or [])
    ]}


@router.post("/questions/{question_id}/flag", response_model=QuestionFlagResponse)
def flag_question_bank_question(
    question_id: UUID,
    auth: AuthContext = Depends(require_user),
) -> QuestionFlagResponse:
    """Record a student's review flag without asking them to classify the issue."""
    client = create_supabase_service_client()
    question_response = (
        client.table("question_bank")
        .select("id")
        .eq("id", str(question_id))
        .eq("status", "published")
        .execute()
    )
    if not _one(question_response.data):
        raise HTTPException(status_code=404, detail="Published question not found.")

    client.table("question_review_flags").upsert(
        [{"user_id": _user_id(auth), "question_id": str(question_id)}],
        on_conflict="user_id,question_id",
        ignore_duplicates=True,
    ).execute()
    return QuestionFlagResponse(question_id=question_id, flagged=True)


def _next_review_at(status: str) -> str:
    days = {"needs_review": 1, "on_track": 3, "challenge_next": 7}.get(status, 3)
    return (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()


def _update_question_performance(
    client: Any,
    user_id: str,
    test: Dict[str, Any],
    submitted_by_id: Dict[str, QuestionBankAnswer],
    results: List[Dict[str, Any]],
    chapter_by_question: Optional[Dict[str, str]] = None,
) -> None:
    """Maintain student-by-question counters for future adaptive selection.

    The raw question_attempts rows remain the source of truth. This compact
    cache makes repeated misses and consecutive wrong answers cheap to query
    without changing what the student sees during the current test.
    """
    question_ids = [str(result["question_id"]) for result in results]
    existing_rows = (
        client.table("student_question_performance")
        .select("*")
        .eq("user_id", user_id)
        .in_("question_id", question_ids)
        .execute()
    ).data or []
    existing_by_question_id = {str(row["question_id"]): row for row in existing_rows}
    now = datetime.now(timezone.utc).isoformat()
    rows = []

    for result in results:
        question_id = str(result["question_id"])
        submitted = submitted_by_id[question_id]
        previous = existing_by_question_id.get(question_id, {})
        is_correct = bool(result["is_correct"])
        attempt_count = int(previous.get("attempt_count") or 0) + 1
        correct_count = int(previous.get("correct_count") or 0) + int(is_correct)
        wrong_count = int(previous.get("wrong_count") or 0) + int(not is_correct)
        consecutive_wrong_count = 0 if is_correct else int(previous.get("consecutive_wrong_count") or 0) + 1

        rows.append(
            {
                "user_id": user_id,
                "question_id": question_id,
                "chapter_id": (chapter_by_question or {}).get(question_id, str(test["chapter_id"])),
                "attempt_count": attempt_count,
                "correct_count": correct_count,
                "wrong_count": wrong_count,
                "consecutive_wrong_count": consecutive_wrong_count,
                "last_answer_correct": is_correct,
                "last_selected_option_id": submitted.selected_option_id,
                "last_answer_json": _submitted_json(submitted),
                "last_response_time_ms": submitted.response_time_ms,
                "first_attempted_at": previous.get("first_attempted_at") or now,
                "last_attempted_at": now,
                "last_correct_at": now if is_correct else previous.get("last_correct_at"),
                "last_wrong_at": now if not is_correct else previous.get("last_wrong_at"),
                "next_review_at": _next_review_at("on_track" if is_correct else "needs_review"),
                "updated_at": now,
            }
        )

    client.table("student_question_performance").upsert(
        rows,
        on_conflict="user_id,question_id",
    ).execute()


def _published_concept(client: Any, chapter_id: str, concept_id: str) -> Dict[str, Any]:
    chapter = _one(client.table("chapters").select("id").eq("id", chapter_id).eq("status", "published").execute().data)
    concept = _one(client.table("concepts").select("id,title").eq("id", concept_id).eq("chapter_id", chapter_id).eq("status", "published").execute().data)
    if not chapter or not concept:
        raise HTTPException(status_code=404, detail="Published concept not found in this chapter.")
    return concept


def _concept_questions(client: Any, chapter_id: str, concept_id: str) -> List[Dict[str, Any]]:
    # Keep both constraints, including for later blocks. Never broaden to the chapter.
    return (client.table("question_bank").select(PUBLIC_QUESTION_COLUMNS)
            .eq("chapter_id", chapter_id).eq("concept_id", concept_id)
            .eq("status", "published").order("id").execute()).data or []


@router.get("/practice-target", response_model=PracticeTargetResponse)
def practice_target(chapter_id: UUID, concept_id: UUID, auth: AuthContext = Depends(require_user)) -> PracticeTargetResponse:
    client = create_supabase_service_client()
    concept = _published_concept(client, str(chapter_id), str(concept_id))
    rows = (client.table("question_bank").select("id").eq("chapter_id", str(chapter_id))
            .eq("concept_id", str(concept_id)).eq("status", "published").execute()).data or []
    return PracticeTargetResponse(chapter_id=chapter_id, concept_id=concept_id,
                                  title=concept["title"], published_question_count=len(rows))


@router.post("/concept-tests", response_model=QuestionBankTestResponse)
def create_concept_test(request: ConceptTestRequest, auth: AuthContext = Depends(require_user)) -> QuestionBankTestResponse:
    # A distinct endpoint fails visibly against old servers, which ignore extra
    # JSON fields on /tests. A rolling deploy must never silently widen the scope.
    # Single-block only: even an old submit server sees no remaining questions
    # to select, so mixed versions cannot widen the scope on later blocks.
    if request.block_size != request.question_count:
        raise HTTPException(status_code=422, detail="Concept practice requires one complete block.")
    return _create_question_bank_test(request, auth, str(request.concept_id))


@router.post("/tests", response_model=QuestionBankTestResponse)
def create_question_bank_test(request: QuestionBankTestRequest, auth: AuthContext = Depends(require_user)) -> QuestionBankTestResponse:
    return _create_question_bank_test(request, auth)


def _create_question_bank_test(
    request: QuestionBankTestRequest,
    auth: AuthContext,
    concept_id: Optional[str] = None,
) -> QuestionBankTestResponse:
    """Create a deterministic/adaptive test from the published question bank."""
    request_started = perf_counter()
    user_id = _user_id(auth)
    # Every student-owned query below is still scoped with user_id.
    client = create_supabase_service_client()
    client_finished = perf_counter()

    try:
        chapter_response = (
            client.table("chapters")
            .select("id,title,curriculum_version_id")
            .eq("id", str(request.chapter_id))
            .eq("status", "published")
            .execute()
        )
        if not _one(chapter_response.data):
            raise HTTPException(status_code=404, detail="Published chapter not found.")

        chapter_finished = perf_counter()
        if concept_id:
            _published_concept(client, str(request.chapter_id), concept_id)
        questions = (_concept_questions(client, str(request.chapter_id), concept_id) if concept_id
                     else _load_published_questions(client, str(request.chapter_id)))
        questions_finished = perf_counter()
        if len(questions) < request.question_count:
            raise HTTPException(
                status_code=409,
                detail=f"This {'concept' if concept_id else 'chapter'} has {len(questions)} published questions; {request.question_count} are required.",
            )

        mastery_rows = _load_mastery(client, user_id, str(request.chapter_id))
        mastery_finished = perf_counter()
        previous_questions = (
            client.table("question_attempts")
            .select("question_id")
            .eq("user_id", user_id)
            .eq("chapter_id", str(request.chapter_id))
            .order("created_at", desc=True)
            .limit(20)
            .execute()
        ).data or []
        history_finished = perf_counter()
        seen_ids = [str(row["question_id"]) for row in previous_questions]
        seed = secrets.randbelow(2**62 - 1) + 1
        first_block_size = min(request.block_size, request.question_count)
        selection = select_question_block(
            questions=questions,
            mastery={key: float(value.get("mastery_score") or 0) for key, value in _mastery_map(mastery_rows).items()},
            seen_question_ids=seen_ids,
            seed=seed,
            count=first_block_size,
            mode=request.mode,
            block_number=1,
        )

        selection_finished = perf_counter()
        test_insert = (
            client.table("test_attempts")
            .insert(
                {
                    "user_id": user_id,
                    "chapter_id": str(request.chapter_id),
                    "mode": request.mode,
                    "question_count": request.question_count,
                    "block_size": request.block_size,
                    "current_block": 1,
                    "seed": seed,
                    "routing_profile": {
                        "difficulty": selection["difficulty"],
                        "focus_concept_ids": selection["focus_concept_ids"],
                        "mode": request.mode,
                        **({"selected_concept_id": concept_id} if concept_id else {}),
                    },
                }
            )
            .execute()
        )
        test_row = _one(test_insert.data)
        if not test_row:
            raise RuntimeError("Supabase did not return the created test attempt.")

        attempt_finished = perf_counter()
        test_id = str(test_row["id"])
        client.table("test_questions").insert(
            [
                {
                    "test_attempt_id": test_id,
                    "question_id": question["id"],
                    "block_number": 1,
                    "display_order": index + 1,
                    "selection_reason": selection["selection_reason"],
                }
                for index, question in enumerate(selection["questions"])
            ]
        ).execute()

        questions_insert_finished = perf_counter()
        routing = {
            "difficulty": selection["difficulty"],
            "focus_concept_ids": selection["focus_concept_ids"],
            "status": "on_track",
            **({"selected_concept_id": concept_id} if concept_id else {}),
        }
        response = _question_response(
            test_id=test_id,
            block_number=1,
            block_size=request.block_size,
            question_count=request.question_count,
            questions=selection["questions"],
            routing=routing,
        )
        response_finished = perf_counter()
        # Success-only phase measurements. Never log request bodies, IDs, seeds,
        # answers, tokens, query results or exception text here. No public timing
        # header or response field: the student-facing contract is unchanged.
        logger.info(
            "practice_start_timing auth_ms=%s client_ms=%.1f chapter_ms=%.1f "
            "questions_ms=%.1f mastery_ms=%.1f history_ms=%.1f selection_ms=%.1f "
            "attempt_insert_ms=%.1f questions_insert_ms=%.1f response_ms=%.1f total_ms=%.1f scope=%s",
            "unknown" if getattr(auth, "validation_ms", None) is None else f"{auth.validation_ms:.1f}",
            (client_finished - request_started) * 1000,
            (chapter_finished - client_finished) * 1000,
            (questions_finished - chapter_finished) * 1000,
            (mastery_finished - questions_finished) * 1000,
            (history_finished - mastery_finished) * 1000,
            (selection_finished - history_finished) * 1000,
            (attempt_finished - selection_finished) * 1000,
            (questions_insert_finished - attempt_finished) * 1000,
            (response_finished - questions_insert_finished) * 1000,
            (response_finished - request_started) * 1000,
            "concept" if concept_id else "chapter",
        )
        return response
    except HTTPException:
        raise
    except QuestionBankError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("Question-bank configuration error: %s", exc)
        raise HTTPException(status_code=500, detail="Question-bank service is not configured.") from exc
    except Exception as exc:
        logger.exception("Failed to create question-bank test")
        raise HTTPException(status_code=500, detail="Could not create test.") from exc


@router.post("/review-tests", response_model=QuestionBankTestResponse)
def create_question_bank_review_test(
    request: ReviewTestRequest,
    auth: AuthContext = Depends(require_user),
) -> QuestionBankTestResponse:
    """Create a cross-chapter review test from the student's weakest concepts.

    Uses the concept_mastery history written by ordinary chapter practice:
    concepts with enough attempts rank weakest-first, and the block is drawn
    from published questions across those concepts' chapters. Review tests
    carry chapter_id NULL on test_attempts (see the review_tests migration);
    per-question rows keep their own chapter ids.
    """
    user_id = _user_id(auth)
    client = create_supabase_service_client()

    try:
        mastery_rows = _load_mastery_all_chapters(client, user_id)
        focus = pick_review_focus(mastery_rows)
        if not focus:
            raise HTTPException(
                status_code=409,
                detail="Review tests need a little practice history first. Complete a chapter practice, then come back.",
            )
        concept_ids = [item["concept_id"] for item in focus]
        questions = _load_published_questions_for_concepts(client, concept_ids)
        if len(questions) < request.question_count:
            raise HTTPException(
                status_code=409,
                detail="Not enough published questions across your weak concepts yet. More chapter practice will unlock this.",
            )
        mastery_by_concept = {
            str(row["concept_id"]): float(row.get("mastery_score") or 0) for row in mastery_rows
        }
        previous_questions = (
            client.table("question_attempts")
            .select("question_id")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .limit(20)
            .execute()
        ).data or []
        seed = secrets.randbelow(2**62 - 1) + 1
        first_block_size = min(request.block_size, request.question_count)
        routing = {
            "difficulty": "medium",
            "focus_concept_ids": concept_ids,
            "mode": "review",
        }
        selection = select_question_block(
            questions=questions,
            mastery=mastery_by_concept,
            seen_question_ids=[str(row["question_id"]) for row in previous_questions],
            seed=seed,
            count=first_block_size,
            mode="review",
            block_number=1,
            routing=routing,
        )

        test_insert = (
            client.table("test_attempts")
            .insert(
                {
                    "user_id": user_id,
                    "chapter_id": None,
                    "mode": "review",
                    "question_count": request.question_count,
                    "block_size": request.block_size,
                    "current_block": 1,
                    "seed": seed,
                    "routing_profile": {
                        "difficulty": selection["difficulty"],
                        "focus_concept_ids": selection["focus_concept_ids"],
                        "mode": "review",
                        "review_concept_ids": concept_ids,
                    },
                }
            )
            .execute()
        )
        test_row = _one(test_insert.data)
        if not test_row:
            raise RuntimeError("Supabase did not return the created review test.")

        test_id = str(test_row["id"])
        client.table("test_questions").insert(
            [
                {
                    "test_attempt_id": test_id,
                    "question_id": question["id"],
                    "block_number": 1,
                    "display_order": index + 1,
                    "selection_reason": selection["selection_reason"],
                }
                for index, question in enumerate(selection["questions"])
            ]
        ).execute()

        return _question_response(
            test_id=test_id,
            block_number=1,
            block_size=request.block_size,
            question_count=request.question_count,
            questions=selection["questions"],
            routing=routing,
        )
    except HTTPException:
        raise
    except QuestionBankError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("Question-bank configuration error: %s", exc)
        raise HTTPException(status_code=500, detail="Question-bank service is not configured.") from exc
    except Exception as exc:
        logger.exception("Failed to create review test")
        raise HTTPException(status_code=500, detail="Could not create review test.") from exc


@router.post("/tests/{test_id}/blocks/{block_number}/submit", response_model=QuestionBankBlockResponse)
def submit_question_bank_block(
    test_id: UUID,
    block_number: int,
    request: QuestionBankBlockSubmission,
    auth: AuthContext = Depends(require_user),
) -> QuestionBankBlockResponse:
    """Score one block, update mastery, and route the next block."""
    user_id = _user_id(auth)
    # Authentication is complete before this handler runs. Use the trusted
    # backend client for the transaction while retaining explicit user_id
    # predicates on student-owned rows.
    client = create_supabase_service_client()
    test_id_text = str(test_id)
    leaderboard_award: Dict[str, int] | None = None

    try:
        test_response = run_with_retry(
            lambda: (
                client.table("test_attempts")
                .select("*")
                .eq("id", test_id_text)
                .eq("user_id", user_id)
                .execute()
            )
        )
        test = _one(test_response.data)
        if not test:
            raise HTTPException(status_code=404, detail="Test attempt not found.")
        if test["status"] != "in_progress":
            raise HTTPException(status_code=409, detail="This test is no longer accepting answers.")
        if int(test["current_block"]) != block_number:
            raise HTTPException(status_code=409, detail="This test block is not the current block.")

        test_questions = run_with_retry(
            lambda: (
                client.table("test_questions")
                .select("id,question_id,display_order")
                .eq("test_attempt_id", test_id_text)
                .eq("block_number", block_number)
                .order("display_order")
                .execute()
            )
        ).data or []
        expected_question_ids = [str(row["question_id"]) for row in test_questions]
        submitted_by_id = {str(answer.question_id): answer for answer in request.answers}
        if len(submitted_by_id) != len(request.answers) or set(submitted_by_id) != set(expected_question_ids):
            raise HTTPException(status_code=400, detail="Submit exactly one answer for each question in this block.")

        service_client = client
        # Independent reads run concurrently: each Supabase call is a separate
        # HTTPS round trip from the Modal container to the database region, so
        # parallelising them takes real time off the student's wait.
        prefetch = _parallel(
            existing_attempts=lambda: run_with_retry(
                lambda: (
                    client.table("question_attempts")
                    .select("test_question_id")
                    .in_("test_question_id", [str(row["id"]) for row in test_questions])
                    .execute()
                )
            ).data
            or [],
            answer_rows=lambda: run_with_retry(
                lambda: (
                    service_client.table("question_bank")
                .select(
                    "id,chapter_id,concept_id,question_text,options_json,correct_option_id,explanation,"
                    "question_type,difficulty,cognitive_level,skill_tags,misconception_tags,question_style,"
                    "estimated_time_seconds,marks,media_json,option_media_json,render_config,answer_spec"
                )
                    .in_("id", expected_question_ids)
                    .execute()
                )
            ).data
            or [],
        )
        answer_rows = prefetch["answer_rows"]
        answer_rows_by_id = {str(row["id"]): row for row in answer_rows}
        if set(answer_rows_by_id) != set(expected_question_ids):
            raise HTTPException(status_code=409, detail="One or more published questions are no longer available.")

        # Review tests span chapters: test_attempts.chapter_id is NULL, so every
        # chapter-scoped write below resolves the chapter from the question row.
        is_review = test.get("mode") == "review" or test.get("chapter_id") is None
        chapter_by_question = (
            {str(row["id"]): str(row["chapter_id"]) for row in answer_rows} if is_review else {}
        )
        chapter_by_concept = (
            {str(row["concept_id"]): str(row["chapter_id"]) for row in answer_rows} if is_review else {}
        )

        recovered = False
        if prefetch["existing_attempts"]:
            # Idempotent retry: an earlier submit recorded this block's attempts
            # but its response never reached the student (deploy restart, cold
            # start, network drop). Without recovery the test is stranded: every
            # retry hits a 409 and the student can never finish it. Rebuild the
            # outcome from the stored attempts - they are the authoritative
            # first write - and let the idempotent follow-up work (mastery
            # upsert, completion update, once-only leaderboard award) replay.
            stored_attempts = run_with_retry(
                lambda: (
                    client.table("question_attempts")
                    .select("test_question_id,answer_json")
                    .in_("test_question_id", [str(row["id"]) for row in test_questions])
                    .execute()
                )
            ).data or []
            if len(stored_attempts) != len(test_questions):
                raise HTTPException(status_code=409, detail="This test block was already submitted.")
            stored_by_test_question = {str(row["test_question_id"]): row for row in stored_attempts}
            answers = {
                str(test_question["question_id"]): (
                    (stored_by_test_question[str(test_question["id"])].get("answer_json") or {}).get("value")
                )
                for test_question in test_questions
            }
            recovered = True
        else:
            answers = {
                question_id: _submitted_value(submitted_by_id[question_id])
                for question_id in expected_question_ids
            }
        results = score_block(
            [answer_rows_by_id[question_id] for question_id in expected_question_ids],
            answers,
        )
        result_by_id = {str(result["question_id"]): result for result in results}

        if recovered:
            logger.info("Recovered already-recorded block %s for test %s", block_number, test_id_text)
        else:
            client.table("question_attempts").insert(
                [
                    {
                        "test_attempt_id": test_id_text,
                        "test_question_id": test_question["id"],
                        "user_id": user_id,
                        "chapter_id": chapter_by_question.get(str(test_question["question_id"]), test["chapter_id"]),
                        "question_id": test_question["question_id"],
                        "selected_option_id": submitted_by_id[str(test_question["question_id"])].selected_option_id,
                        "answer_json": _submitted_json(submitted_by_id[str(test_question["question_id"])]),
                        "is_correct": result_by_id[str(test_question["question_id"])]["is_correct"],
                        "marks_awarded": result_by_id[str(test_question["question_id"])]["marks_awarded"],
                        "response_time_ms": submitted_by_id[str(test_question["question_id"])].response_time_ms,
                    }
                    for test_question in test_questions
                ]
            ).execute()

        # Independent follow-up work runs concurrently: the performance cache,
        # the mastery read, the completion totals, and the leaderboard award
        # do not depend on each other, so they share one parallel batch
        # instead of each waiting its own round trip.
        current_block = int(test["current_block"])
        answered_count = current_block * int(test["block_size"])
        remaining = max(int(test["question_count"]) - answered_count, 0)

        def _performance_update() -> None:
            try:
                _update_question_performance(
                    client=client,
                    user_id=user_id,
                    test=test,
                    submitted_by_id=submitted_by_id,
                    results=results,
                    chapter_by_question=chapter_by_question,
                )
            except Exception:
                # Raw question_attempts is authoritative; a cache failure
                # should never make a completed student's score disappear.
                logger.exception("Failed to update student question performance cache")

        side_tasks = {
            "performance": _performance_update,
            "mastery_rows": lambda: run_with_retry(
                lambda: (
                    _load_mastery_all_chapters(
                        client,
                        user_id,
                        sorted({chapter_by_question[str(row["question_id"])] for row in test_questions}),
                    )
                    if is_review
                    else _load_mastery(client, user_id, str(test["chapter_id"]))
                )
            ),
        }
        if remaining:
            side_tasks["all_selected"] = lambda: run_with_retry(
                lambda: (
                    client.table("test_questions")
                    .select("question_id")
                    .eq("test_attempt_id", test_id_text)
                    .execute()
                )
            ).data or []
            side_tasks["published_questions"] = lambda: run_with_retry(
                lambda: (
                    _load_published_questions_for_concepts(
                        client,
                        (test.get("routing_profile") or {}).get("review_concept_ids") or [],
                    )
                    if is_review
                    else (
                        _concept_questions(client, str(test["chapter_id"]), str(test["routing_profile"]["selected_concept_id"]))
                        if (test.get("routing_profile") or {}).get("selected_concept_id")
                        else _load_published_questions(client, str(test["chapter_id"]))
                    )
                )
            )
        else:
            side_tasks["all_attempts"] = lambda: run_with_retry(
                lambda: (
                    client.table("question_attempts")
                    .select("marks_awarded")
                    .eq("test_attempt_id", test_id_text)
                    .execute()
                )
            ).data or []
            side_tasks["all_test_questions"] = lambda: run_with_retry(
                lambda: (
                    client.table("test_questions")
                    .select("question_id")
                    .eq("test_attempt_id", test_id_text)
                    .execute()
                )
            ).data or []
            if test.get("mode") == "practice":
                # Overlapped with the completion writes below so the league
                # calls do not add their own serial wait. Runs in the request
                # lifecycle, so the "+N league points" line keeps working.
                def _leaderboard_award() -> Dict[str, int] | None:
                    try:
                        return award_completed_practice(
                            service_client,
                            test_id=test_id_text,
                            user_id=user_id,
                            completed_at=datetime.now(timezone.utc),
                        )
                    except Exception:
                        # Practice completion and mastery remain available even
                        # if the optional league write needs a retry later.
                        logger.exception("Failed to award seasonal leaderboard points")
                        return None

                side_tasks["leaderboard"] = _leaderboard_award

        side_results = _parallel(**side_tasks)
        mastery_rows = side_results["mastery_rows"]
        mastery_updates = update_mastery(results, _mastery_map(mastery_rows))
        existing_mastery = _mastery_map(mastery_rows)
        mastery_now = datetime.now(timezone.utc).isoformat()
        mastery_rows_to_write = []
        for mastery_update in mastery_updates:
            existing = existing_mastery.get(str(mastery_update["concept_id"]), {})
            mastery_rows_to_write.append({
                "user_id": user_id,
                "chapter_id": chapter_by_concept.get(str(mastery_update["concept_id"]), test["chapter_id"]),
                "concept_id": mastery_update["concept_id"],
                "mastery_score": mastery_update["mastery_score"],
                "attempt_count": mastery_update["attempt_count"],
                "correct_count": mastery_update["correct_count"],
                "last_difficulty": mastery_update["last_difficulty"],
                "misconception_signals": existing.get("misconception_signals") or {},
                "last_attempted_at": mastery_now,
                "next_review_at": _next_review_at(mastery_update["status"]),
                "updated_at": mastery_now,
            })
        if mastery_rows_to_write:
            # One round trip instead of one per concept.
            client.table("concept_mastery").upsert(
                mastery_rows_to_write,
                on_conflict="user_id,chapter_id,concept_id",
            ).execute()

        previous_routing = test.get("routing_profile") or {}
        routing = build_routing_decision(
            results,
            previous_difficulty=previous_routing.get("difficulty"),
        )
        if previous_routing.get("selected_concept_id"):
            routing["selected_concept_id"] = previous_routing["selected_concept_id"]
        block_score = sum(int(result["marks_awarded"]) for result in results)
        block_total = sum(int(result["maximum_marks"]) for result in results)
        block_percentage = round((block_score / block_total) * 100, 2) if block_total else 0

        next_block = None
        if remaining:
            all_selected = side_results["all_selected"]
            selected_ids = [str(row["question_id"]) for row in all_selected]
            questions = side_results["published_questions"]
            updated_mastery = _mastery_map(mastery_rows)
            updated_mastery.update({str(update["concept_id"]): update for update in mastery_updates})
            next_selection = select_question_block(
                questions=questions,
                mastery={
                    key: float(value.get("mastery_score") or 0)
                    for key, value in updated_mastery.items()
                },
                seen_question_ids=selected_ids,
                seed=int(test["seed"]),
                count=min(int(test["block_size"]), remaining),
                mode=test["mode"],
                block_number=current_block + 1,
                routing=routing,
            )
            next_block_number = current_block + 1
            display_offset = len(all_selected)
            client.table("test_questions").insert(
                [
                    {
                        "test_attempt_id": test_id_text,
                        "question_id": question["id"],
                        "block_number": next_block_number,
                        "display_order": display_offset + index + 1,
                        "selection_reason": next_selection["selection_reason"],
                    }
                    for index, question in enumerate(next_selection["questions"])
                ]
            ).execute()
            client.table("test_attempts").update(
                {"current_block": next_block_number, "routing_profile": routing}
            ).eq("id", test_id_text).eq("user_id", user_id).execute()
            next_block = _question_response(
                test_id=test_id_text,
                block_number=next_block_number,
                block_size=int(test["block_size"]),
                question_count=int(test["question_count"]),
                questions=next_selection["questions"],
                routing=routing,
            )
        else:
            all_attempts = side_results["all_attempts"]
            all_test_questions = side_results["all_test_questions"]
            all_question_ids = [str(row["question_id"]) for row in all_test_questions]
            all_question_rows = run_with_retry(
                lambda: (
                    service_client.table("question_bank")
                    .select("id,marks")
                    .in_("id", all_question_ids)
                    .execute()
                )
            ).data or []
            maximum_marks = sum(int(row.get("marks") or 1) for row in all_question_rows)
            final_score = sum(int(attempt["marks_awarded"]) for attempt in all_attempts)
            client.table("test_attempts").update(
                {
                    "status": "completed",
                    "score": final_score,
                    "maximum_marks": maximum_marks,
                    "routing_profile": routing,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            ).eq("id", test_id_text).eq("user_id", user_id).execute()

            leaderboard_award = side_results.get("leaderboard")

        return QuestionBankBlockResponse(
            test_id=test_id,
            block_number=block_number,
            block_score=block_score,
            block_total=block_total,
            percentage=block_percentage,
            results=[
                {
                    "question_id": result["question_id"],
                    "is_correct": result["is_correct"],
                    "marks_awarded": result["marks_awarded"],
                    "maximum_marks": result["maximum_marks"],
                    "explanation": result.get("explanation"),
                    "selected_option_id": result.get("selected_option_id"),
                    "correct_option_id": result.get("correct_option_id"),
                    "selected_option_ids": result.get("selected_option_ids") or [],
                    "correct_option_ids": result.get("correct_option_ids") or [],
                    "answer_summary": result.get("answer_summary"),
                    "correct_answer_summary": result.get("correct_answer_summary"),
                }
                for result in results
            ],
            mastery_updates=mastery_updates,
            next_block=next_block,
            completed=next_block is None,
            leaderboard_points_awarded=(leaderboard_award or {}).get("points_awarded"),
            leaderboard_raw_score=(leaderboard_award or {}).get("raw_score"),
        )
    except HTTPException:
        raise
    except QuestionBankError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("Question-bank configuration error: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Question-bank scoring is not configured with a service-role key.",
        ) from exc
    except Exception as exc:
        logger.exception("Failed to submit question-bank block")
        raise HTTPException(status_code=500, detail="Could not submit test block.") from exc
