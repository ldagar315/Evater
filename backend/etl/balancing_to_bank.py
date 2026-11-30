"""Convert source-qualified balancing candidates (formula_order + answer_coefficients) into
Class 10 `matching` rows for class10_release. Offline. Rows stay review-state and unapproved."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .class10_release import normalize_formula


def attribution(c: dict, adapted: bool) -> str:
    """CC BY 4.0 notice: credit line, change notice, licence and source links. The UI links the two URLs."""
    change = ("Changed by Evater: products are given and only coefficients are matched." if adapted
              else "Changed by Evater: reformatted as a coefficient-matching question.")
    credit = c["attribution"].replace(" No endorsement implied.", "")
    return f"{credit} No endorsement implied. {change} Licence: https://creativecommons.org/licenses/by/4.0/ Source: {c['source_url']}"


def to_row(c: dict, chapter_number: int, chapter_name: str, topic: str, equation: str, adapted: bool) -> dict:
    formulas, coeffs = c["formula_order"], c["answer_coefficients"]
    stem = f"Balance the equation {equation}. Choose the smallest whole-number coefficient for each formula."
    if adapted:
        stem = ("Adapted from a source task that also asked you to predict the products. "
                f"The products are given here, so this checks balancing only. {stem}")
    split = c.get("reactants") or 2
    side = lambda fs, ks: " + ".join((str(k) if k != 1 else "") + f for f, k in zip(fs, ks))
    answer = side(formulas[:split], coeffs[:split]) + " -> " + side(formulas[split:], coeffs[split:])
    return {
        "model_answer": f"Balanced equation: {normalize_formula(answer)}. Each element has the same number of atoms on both sides.",
        "draft_id": "g10-science-" + c["id"], "class_level": 10, "subject": "Science",
        "chapter_number": chapter_number, "chapter_name": chapter_name, "topic": topic,
        "question_type": "matching", "question_text": stem, "marks": len(formulas), "difficulty": "easy",
        "cognitive_level": "apply", "source_url": c["source_url"], "source_pages": None, "source_question": c.get("source_item") or c.get("source_task"),
        "provenance": "reworked", "rights_basis": "CC BY 4.0", "source_attribution": attribution(c, adapted),
        "answer_check": c["answer_check"], "exam_scope": "core", "review_state": "review", "publication_approved": False,
        "render_config": {"prompt_style": "chemical_formula", "prompts": [{"id": f"p{i+1}", "text": f} for i, f in enumerate(formulas)],
                          "choices": [{"id": str(k), "text": str(k)} for k in range(1, max(4, *coeffs) + 1)]},
        "answer_spec": {"pairs": {f"p{i+1}": str(k) for i, k in enumerate(coeffs)}},
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Candidate JSON -> class10/science/chNN/bank.json matching rows (offline).")
    ap.add_argument("--out", required=True, help="output root, e.g. class10")
    ap.add_argument("--batch", action="append", required=True, metavar="PATH|CHAPTER|CHAPTER_NAME|TOPIC|adapted(0/1)",
                    help="repeatable; PATH is a candidate JSON list")
    ap.add_argument("--exclude", default="", help="comma-separated candidate ids to drop (e.g. source duplicates)")
    args = ap.parse_args(argv)
    skip = {x for x in args.exclude.split(",") if x}
    out, rows = Path(args.out), []
    for spec in args.batch:
        path, ch, name, topic, adapted = spec.split("|")
        for c in json.loads(Path(path).read_text(encoding="utf-8")):
            if c["id"] in skip:
                continue
            n = c.get("reactants") or 2
            fs = c["formula_order"]
            eq = c.get("equation") or (" + ".join(fs[:n]) + " -> " + " + ".join(fs[n:]))
            rows.append(to_row(c, int(ch), name, topic, eq, adapted == "1"))
    for ch in sorted({r["chapter_number"] for r in rows}):
        d = out / "science" / f"ch{ch:02d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "bank.json").write_text(json.dumps([r for r in rows if r["chapter_number"] == ch], ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(rows), "rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
