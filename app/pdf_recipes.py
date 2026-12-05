"""Import a user's PDF cookbook into the local recipe database.

The parser is deliberately conservative: one recipe per page works best, and
pages without a target fruit are skipped. The result is stored as JSON next to
the curated books, so a PDF is only parsed once.

Usage:
  python -m app.cli import-recipes book.pdf
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from app import config
from app.recipes import FRUIT_STEMS, fruit_hits, normalize

HEADINGS_ING = {"ингредиенты", "состав", "продукты", "вам понадобится",
                "ingredients"}
HEADINGS_STEP = {"приготовление", "способ приготовления", "инструкция",
                 "шаги", "метод", "как готовить", "directions", "instructions",
                 "method", "steps"}
UNIT_RE = re.compile(r"(\d|г\b|кг\b|мл\b|л\b|шт\b|ст\.?\s*л|ч\.?\s*л|щепот|стакан)", re.I)
STEP_RE = re.compile(r"^\s*(?:\d+[.)]|[-•*])\s*")


def _clean(line):
    return re.sub(r"\s+", " ", line).strip()


def _is_heading(line):
    key = normalize(line).strip(" .:")
    return key in HEADINGS_ING or key in HEADINGS_STEP


def _title(line):
    line = _clean(line)
    if not line or _is_heading(line) or len(line) > 120:
        return ""
    if line[-1:] in ".!?;:":
        return ""
    if STEP_RE.match(line) or UNIT_RE.search(line):
        return ""
    return line


def _split_page(text):
    lines = [_clean(line) for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return None

    title = ""
    title_i = 0
    for i, line in enumerate(lines[:8]):
        candidate = _title(line)
        if candidate:
            title, title_i = candidate, i
            break
    if not title:
        return None

    body = lines[title_i + 1:]
    ing, steps = [], []
    mode = None
    for line in body:
        key = normalize(line).strip(" .:")
        if key in HEADINGS_ING:
            mode = "ing"
            continue
        if key in HEADINGS_STEP:
            mode = "step"
            continue
        if mode == "ing":
            ing.append(STEP_RE.sub("", line))
        elif mode == "step":
            steps.append(STEP_RE.sub("", line))
        else:
            # No headings: use the unit heuristic to separate ingredients.
            if UNIT_RE.search(line) and len(line) < 120 and not steps:
                ing.append(STEP_RE.sub("", line))
            else:
                steps.append(STEP_RE.sub("", line))

    ing = [x for x in ing if x]
    steps = [x for x in steps if x]
    if not ing or not steps:
        return None
    text = " ".join([title, *ing, *steps])
    fruits = sorted(fruit_hits(text))
    if not fruits:
        return None
    return {
        "title": title,
        "fruits": fruits,
        "ingredients": ing,
        "steps": steps,
        "tags": ["user-pdf", "imported"],
        "time_min": None,
        "servings": None,
        "source": "user-pdf",
        "source_title": "",
        "source_url": "",
        "source_year": "",
        "license": "user-provided",
        "language": "ru" if re.search(r"[а-яё]", text, re.I) else "en",
    }


def parse_pdf(path, max_pages=None):
    from pypdf import PdfReader

    doc = PdfReader(str(path))
    out, seen = [], set()
    pages = doc.pages if max_pages is None else doc.pages[:max_pages]
    for page_no, page in enumerate(pages, start=1):
        text = page.extract_text() or ""
        recipe = _split_page(text)
        if not recipe:
            continue
        key = normalize(recipe["title"])
        if key in seen:
            continue
        seen.add(key)
        recipe["id"] = f"pdf-{Path(path).stem.lower().replace(' ', '-')}-{page_no}"
        recipe["source_title"] = Path(path).name
        out.append(recipe)
    return out


def import_pdf(path, out_path=None):
    """Parse a PDF and merge recipes into the user JSON store."""
    recipes = parse_pdf(path)
    out = Path(out_path or config.RECIPE_USER_PATH)
    existing = []
    if out.exists():
        existing = json.loads(out.read_text(encoding="utf-8"))
    known = {r.get("id") for r in existing}
    merged = existing + [r for r in recipes if r.get("id") not in known]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    return recipes, merged
