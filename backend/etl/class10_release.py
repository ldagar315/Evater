"""Offline Class 10 staging/publish SQL builder. Never connects to a database.

Input: one directory per chapter, ``class10/<science|maths>/chNN/bank.json``, rows in the
shared Class 10 content contract (list of rows, or {"questions": [...]}).

Output: two fail-closed SQL transactions that default to ROLLBACK.

* ``stage`` inserts a DRAFT curriculum version, DRAFT chapters, concepts, sources and
  question rows with status ``review``. Students cannot see any of it: the learner API only
  reads published curriculum versions, chapters and questions.
* ``publish`` flips the chosen chapters (and their curriculum version) and the explicitly
  approved question rows to ``published``. Approval is per row (publication_approved true and
  a rights_basis that is not "unresolved"). It is a separate step on purpose.

Nothing here establishes owner authority. A human must approve the production run.
Only learner-gradable types are staged as questions (mcq_single, true_false, numerical with a
verified answer_spec, matching with prompts/choices/pairs). Written/short/long/case rows are reported as archive-only and skipped.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

from .models import QuestionCandidate

NAMESPACE = UUID("c10c10c1-0c10-4c10-8c10-c10c10c10c10")  # distinct from every Class 8 namespace
BOARD = "NCERT/CBSE"
GRADE = 10
ACADEMIC_YEAR = "2026-27"
VERSION_LABEL = "class10-2026-27"
SUBJECTS = {"science": "Science", "maths": "Mathematics", "mathematics": "Mathematics"}
LIVE_TYPES = {"mcq": "mcq_single", "mcq_single": "mcq_single", "true_false": "true_false", "numerical": "numerical", "matching": "matching"}
BATCH = "class10-2026-11"


class Class10ReleaseError(ValueError):
    pass


_SUB = str.maketrans("0123456789", "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089")


def normalize_formula(text: str) -> str:
    """ASCII formula -> unicode subscripts (H2O -> H\u2082O, Ca(OH)2 -> Ca(OH)\u2082). Idempotent."""
    text = text.replace("->", "\u2192")
    return re.sub(r"(?<=[A-Za-z)])(\d+)", lambda m: m.group(1).translate(_SUB), text)


def _check_matching(row: dict[str, Any], spec: dict, cfg: dict) -> dict:
    """Matching = the live renderer (one select per prompt) + grader (per-pair, partial marks)."""
    did = row["draft_id"]
    prompts, choices, pairs = cfg.get("prompts"), cfg.get("choices"), spec.get("pairs")
    if not (isinstance(prompts, list) and len(prompts) >= 2 and isinstance(choices, list) and len(choices) >= 2 and isinstance(pairs, dict)):
        raise Class10ReleaseError(f"{did}: matching needs render_config.prompts (>=2), render_config.choices (>=2) and answer_spec.pairs")
    pids = [str(x.get("id") or "") for x in prompts]
    cids = [str(x.get("id") or "") for x in choices]
    if "" in pids or "" in cids or len(set(pids)) != len(pids) or len(set(cids)) != len(cids):
        raise Class10ReleaseError(f"{did}: matching prompt/choice ids must be non-empty and unique")
    if any(not str(x.get("text") or "").strip() for x in prompts + choices):
        raise Class10ReleaseError(f"{did}: matching prompt/choice text missing")
    if set(pairs) != set(pids) or any(str(v) not in cids for v in pairs.values()):
        raise Class10ReleaseError(f"{did}: answer_spec.pairs must cover every prompt exactly and use existing choice ids")
    if int(row.get("marks") or 1) % len(pids) != 0:
        raise Class10ReleaseError(f"{did}: marks must be a multiple of the number of prompts so partial credit is whole marks")
    if cfg.get("prompt_style") == "chemical_formula":
        cfg = {**cfg, "prompts": [{**x, "text": normalize_formula(str(x["text"]))} for x in prompts]}
    return cfg


def _slug(text: str) -> str:
    return "-".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def curriculum_id(subject: str) -> UUID:
    return uuid5(NAMESPACE, f"cv:{GRADE}:{subject}:{VERSION_LABEL}")


def chapter_id(subject: str, number: int) -> UUID:
    return uuid5(curriculum_id(subject), f"chapter:{number}")


def concept_id(subject: str, number: int, topic: str) -> UUID:
    return uuid5(chapter_id(subject, number), f"concept:{_slug(topic)}")


def source_id(url: str) -> UUID:
    return uuid5(NAMESPACE, f"source:{url}")


def load_rows(root: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(root).glob("*/ch*/bank.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data["questions"] if isinstance(data, dict) else data
        for item in items:
            item = dict(item)
            item["_file"] = str(path)
            rows.append(item)
    if not rows:
        raise Class10ReleaseError(f"No bank.json files under {root}")
    return rows


def _check_row(row: dict[str, Any]) -> tuple[str, int, str]:
    for field in ("draft_id", "subject", "chapter_number", "chapter_name", "topic", "question_type",
                  "question_text", "difficulty", "source_url", "answer_check"):
        if row.get(field) in (None, ""):
            raise Class10ReleaseError(f"{row.get('draft_id')}: missing {field}")
    if row.get("class_level") != GRADE:
        raise Class10ReleaseError(f"{row['draft_id']}: class_level must be {GRADE}")
    subject = SUBJECTS.get(str(row["subject"]).lower())
    if not subject:
        raise Class10ReleaseError(f"{row['draft_id']}: unknown subject {row['subject']}")
    number = int(row["chapter_number"])
    if not 1 <= number <= (13 if subject == "Science" else 14):
        raise Class10ReleaseError(f"{row['draft_id']}: chapter {number} out of range")
    if not str(row["source_url"]).startswith("https://"):
        raise Class10ReleaseError(f"{row['draft_id']}: source_url must be https")
    return subject, number, row["topic"]


def build(root: str | Path, *, publish_ids: set[str] | None = None) -> dict[str, Any]:
    """Return structured rows plus an honest report. Raises on any row that cannot be trusted."""
    rows = load_rows(root)
    seen_ids: set[str] = set()
    curricula: dict[str, dict] = {}
    chapters: dict[tuple[str, int], dict] = {}
    concepts: dict[UUID, dict] = {}
    sources: dict[UUID, dict] = {}
    questions: list[dict] = []
    approved: list[str] = []
    skipped: list[dict] = []
    for row in rows:
        subject, number, topic = _check_row(row)
        if row["draft_id"] in seen_ids:
            raise Class10ReleaseError(f"duplicate draft_id {row['draft_id']}")
        seen_ids.add(row["draft_id"])
        qtype = LIVE_TYPES.get(row["question_type"])
        if qtype is None:
            skipped.append({"draft_id": row["draft_id"], "reason": f"archive-only type {row['question_type']}"})
            continue
        cv, ch, co, src = curriculum_id(subject), chapter_id(subject, number), concept_id(subject, number, topic), source_id(row["source_url"])
        curricula[subject] = {
            "id": str(cv), "board": BOARD, "grade": GRADE, "subject": subject, "language": "en",
            "academic_year": ACADEMIC_YEAR, "version_label": VERSION_LABEL,
            "textbook_name": f"NCERT Class 10 {subject} (2026-27)", "status": "draft",
            "source_url": None, "license_status": "review_required",
        }
        chapters.setdefault((subject, number), {
            "id": str(ch), "curriculum_version_id": str(cv), "sequence_number": number,
            "title": row["chapter_name"], "slug": _slug(row["chapter_name"]), "description": None, "status": "draft",
        })
        if chapters[(subject, number)]["title"] != row["chapter_name"]:
            raise Class10ReleaseError(f"{row['draft_id']}: chapter {number} named two different ways")
        concepts.setdefault(co, {
            "id": str(co), "chapter_id": str(ch), "sequence_number": len([c for c in concepts.values() if c["chapter_id"] == str(ch)]) + 1,
            "title": topic.replace("-", " ").title(), "slug": _slug(topic), "learning_outcome": None,
            "prerequisite_concept_ids": [], "status": "draft",
        })
        sources.setdefault(src, {
            "id": str(src), "source_url": row["source_url"], "source_type": "official_pdf" if row["source_url"].lower().endswith(".pdf") else "other",
            "publisher": row.get("publisher"), "license": f"rights: {row.get('rights_basis') or 'unresolved'}",
            "attribution": row.get("source_attribution"),
            "content_hash": hashlib.sha256(row["source_url"].encode()).hexdigest(), "status": "fetched",
        })
        options = [{"id": o["id"], "text": o["text"]} for o in row.get("options") or []]
        spec = row.get("answer_spec") or {}
        if qtype == "numerical":
            # The learner UI is one <input type=number>; the grader compares a float within tolerance.
            # Units, fractions, expressions and multi-part answers cannot be graded: keep those as written.
            try:
                float(spec["expected_value"])
                tol = float(spec.get("tolerance", 0)); rel = float(spec.get("relative_tolerance", 0))
            except (KeyError, TypeError, ValueError):
                raise Class10ReleaseError(f"{row['draft_id']}: numerical needs numeric answer_spec.expected_value")
            if tol < 0 or rel < 0 or (tol == 0 and rel == 0 and not float(spec["expected_value"]).is_integer()):
                raise Class10ReleaseError(f"{row['draft_id']}: non-integer numerical answer needs tolerance or relative_tolerance")
            if spec.get("unit") and str(spec["unit"]).lower() not in row["question_text"].lower():
                raise Class10ReleaseError(f"{row['draft_id']}: state the unit in the question text (unit is not graded)")
            if options or row.get("correct_option_id"):
                raise Class10ReleaseError(f"{row['draft_id']}: numerical rows carry no options")
        render_config = dict(row.get("render_config") or {})
        if qtype == "matching":
            if options or row.get("correct_option_id"):
                raise Class10ReleaseError(f"{row['draft_id']}: matching rows carry no options")
            render_config = _check_matching(row, spec, render_config)
            row = {**row, "question_text": normalize_formula(row["question_text"]) if render_config.get("prompt_style") == "chemical_formula" else row["question_text"]}
        candidate = QuestionCandidate(
            chapter_id=ch, concept_id=co, question_text=row["question_text"], question_type=qtype, options=options,
            correct_option_id=row.get("correct_option_id"),
            explanation=row.get("model_answer") or row.get("explanation") or "",
            difficulty=row["difficulty"], cognitive_level=row.get("cognitive_level", "understand"),
            marks=int(row.get("marks") or 1), source_url=row["source_url"],
            source_locator=json.dumps({"pages": row.get("source_pages"), "question": row.get("source_question")}),
            source_question_id=row["draft_id"], source_tier=row.get("source_tier"),
            answer_spec=row.get("answer_spec") or {}, render_config=render_config, source_attribution=row.get("source_attribution"),
            generation_spec={"batch": BATCH, "provenance": row.get("provenance"), "rights_basis": row.get("rights_basis"),
                             "answer_check": row["answer_check"], "exam_scope": row.get("exam_scope")},
            review_status="review",
        )
        db = candidate.to_db_row(cv, src, None, status_override="review")
        db["id"] = str(uuid5(NAMESPACE, f"q:{row['draft_id']}"))
        questions.append(db)
        ok = bool(row.get("publication_approved")) and str(row.get("rights_basis") or "unresolved") != "unresolved"
        if ok and (publish_ids is None or row["draft_id"] in publish_ids):
            approved.append(db["id"])
    hashes = Counter((q["chapter_id"], q["content_hash"]) for q in questions)
    dupes = [k for k, n in hashes.items() if n > 1]
    if dupes:
        raise Class10ReleaseError(f"{len(dupes)} duplicate (chapter, content_hash) pairs")
    per_chapter = Counter(q["chapter_id"] for q in questions)
    return {
        "curriculum_versions": list(curricula.values()), "chapters": list(chapters.values()), "concepts": list(concepts.values()),
        "content_sources": list(sources.values()), "question_bank": questions, "approved_question_ids": approved,
        "report": {
            "staged_questions": len(questions), "by_type": dict(Counter(q["question_type"] for q in questions)),
            "per_chapter": {str(k): v for k, v in per_chapter.items()}, "approved_for_publish": len(approved),
            "archive_only_skipped": len(skipped), "skipped": skipped,
        },
    }


def _lit(value: Any) -> str:
    return "'" + json.dumps(value, separators=(",", ":"), ensure_ascii=False).replace("'", "''") + "'"


_TABLES = (
    ("curriculum_versions", "board,grade,subject,language,academic_year,version_label"),
    ("chapters", "curriculum_version_id,slug"),
    ("concepts", "chapter_id,slug"),
    ("content_sources", "id"),
    ("question_bank", "chapter_id,content_hash"),
)


def stage_sql(built: dict[str, Any], *, commit: bool = False) -> str:
    parts = ["-- Class 10 STAGING. Draft curriculum, draft chapters, questions in 'review'. Invisible to students.",
             "-- Default ROLLBACK. Production run needs explicit owner approval.", "BEGIN;", "SET LOCAL lock_timeout='3s';",
             "DO $$ BEGIN IF EXISTS (SELECT 1 FROM public.curriculum_versions WHERE grade=10 AND status='published') "
             "THEN RAISE EXCEPTION 'Class 10 already published: stage refused'; END IF; END $$;"]
    for table, conflict in _TABLES:
        rows = built[table]
        if not rows:
            continue
        # Name the columns: populate_recordset yields NULL (not the default) for absent keys.
        columns = sorted({key for row in rows for key in row})
        cols = ",".join(f'"{c}"' for c in columns)
        parts.append(
            f"INSERT INTO public.{table} ({cols}) SELECT {cols} FROM jsonb_populate_recordset(NULL::public.{table}, {_lit(rows)}::jsonb) "
            f"ON CONFLICT ({conflict}) DO NOTHING;")
    ids = [q["id"] for q in built["question_bank"]]
    parts.append(
        "DO $$ DECLARE n int; BEGIN SELECT count(*) INTO n FROM public.question_bank WHERE id = ANY(ARRAY["
        + ",".join(f"'{i}'::uuid" for i in ids)
        + f"]); IF n <> {len(ids)} THEN RAISE EXCEPTION 'staged % of {len(ids)} questions (hash collision or id clash)', n; END IF; "
        "IF EXISTS (SELECT 1 FROM public.question_bank q JOIN public.curriculum_versions v ON v.id=q.curriculum_version_id "
        f"WHERE v.grade=8 AND q.id = ANY(ARRAY[{','.join(repr(i) + '::uuid' for i in ids)}])) THEN RAISE EXCEPTION 'touches Class 8'; END IF; END $$;")
    parts.append("COMMIT;" if commit else "ROLLBACK;")
    return "\n".join(parts) + "\n"


def publish_sql(built: dict[str, Any], *, chapters: list[tuple[str, int]], commit: bool = False) -> str:
    """Publish only the named chapters and only their approved questions. Reversible with retire_sql."""
    ch_ids = [str(chapter_id(SUBJECTS[s.lower()], n)) for s, n in chapters]
    cv_ids = sorted({str(curriculum_id(SUBJECTS[s.lower()])) for s, _ in chapters})
    qids = [q["id"] for q in built["question_bank"] if q["id"] in set(built["approved_question_ids"]) and q["chapter_id"] in ch_ids]
    if not qids:
        raise Class10ReleaseError("No approved questions in the selected chapters")
    arr = lambda xs: "ARRAY[" + ",".join(f"'{x}'::uuid" for x in xs) + "]"
    return "\n".join([
        "-- Class 10 PUBLISH for selected chapters. Needs a prior stage and explicit owner approval.", "BEGIN;",
        f"UPDATE public.curriculum_versions SET status='published' WHERE id = ANY({arr(cv_ids)}) AND grade=10;",
        f"UPDATE public.chapters SET status='published' WHERE id = ANY({arr(ch_ids)});",
        f"UPDATE public.concepts SET status='published' WHERE chapter_id = ANY({arr(ch_ids)});",
        f"UPDATE public.question_bank SET status='published', published_at=now() WHERE id = ANY({arr(qids)}) AND status='review';",
        f"DO $$ DECLARE n int; BEGIN SELECT count(*) INTO n FROM public.question_bank WHERE id = ANY({arr(qids)}) AND status='published'; "
        f"IF n <> {len(qids)} THEN RAISE EXCEPTION 'published % of {len(qids)}', n; END IF; END $$;",
        "COMMIT;" if commit else "ROLLBACK;",
    ]) + "\n"


def retire_sql(*, commit: bool = False) -> str:
    """Undo: hide all Class 10 content from students without deleting attempts or rows."""
    return "\n".join([
        "BEGIN;",
        "UPDATE public.question_bank q SET status='retired' FROM public.curriculum_versions v WHERE v.id=q.curriculum_version_id AND v.grade=10 AND q.status='published';",
        "UPDATE public.chapters c SET status='draft' FROM public.curriculum_versions v WHERE v.id=c.curriculum_version_id AND v.grade=10;",
        "UPDATE public.curriculum_versions SET status='draft' WHERE grade=10;",
        "COMMIT;" if commit else "ROLLBACK;",
    ]) + "\n"
