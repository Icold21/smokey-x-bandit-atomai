"""Import public-domain fruit recipes from the Open Recipe Archive.

Source: https://github.com/AdamBouhmad/open-recipe-archive (public-domain
historical cookbooks, JSONL per collection). We only keep recipes that mention
apple, banana, orange or pear, preserve provenance, and write a separate JSON
file so the curated Russian book stays clean.

Usage:
  python datasets/import_public_recipes.py
  python datasets/import_public_recipes.py --collections ye-old-american,victorian-britain
"""
import argparse
import json
import re
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "recipes" / "recipes_public_domain.json"
BASE = ("https://raw.githubusercontent.com/AdamBouhmad/open-recipe-archive/"
        "main/collections/{}/recipes.jsonl")
STEMS = {
    "apple": ("apple", "apples"),
    "banana": ("banana", "bananas"),
    "orange": ("orange", "oranges"),
    "pear": ("pear", "pears"),
}
SECTION = re.compile(r"^##\s+(.+?)\s*$", re.M)


def section(body, names):
    matches = list(SECTION.finditer(body or ""))
    for i, match in enumerate(matches):
        if match.group(1).strip().lower() in names:
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            return body[start:end].strip()
    return ""


def clean_lines(block, numbered=False):
    out = []
    for line in block.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[-*]\s+", "", line)
        if numbered:
            line = re.sub(r"^\d+[.)]\s*", "", line)
        if line and not line.startswith("#"):
            out.append(line)
    return out


def fruit_hits(text):
    text = text.lower()
    return [fruit for fruit, stems in STEMS.items()
            if any(stem in text for stem in stems)]


def convert(recipe):
    body = recipe.get("body", "")
    ingredients = clean_lines(section(body, {"ingredients"}))
    steps = clean_lines(section(body, {"directions", "instructions", "method"}),
                        numbered=True)
    if not ingredients or not steps:
        return None
    text = " ".join([recipe.get("title", ""), *ingredients, *steps])
    fruits = fruit_hits(text)
    if not fruits:
        return None
    collection = recipe.get("collection", "public-domain")
    slug = recipe.get("slug") or re.sub(r"[^a-z0-9]+", "-",
                                        recipe.get("title", "").lower()).strip("-")
    return {
        "id": f"pd-{collection}-{slug}",
        "title": recipe.get("title", "").strip(),
        "fruits": fruits,
        "ingredients": ingredients,
        "tags": ["public-domain", "historical", recipe.get("collection_name", "")],
        "time_min": None,
        "servings": None,
        "steps": steps,
        "source": "public-domain",
        "source_title": recipe.get("source_title", ""),
        "source_url": recipe.get("source_url", ""),
        "source_year": recipe.get("source_year", ""),
        "license": recipe.get("license", "public-domain"),
        "language": "en",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--collections", default=(
        "ye-old-american,victorian-britain,canadian-kitchen,australian-table"))
    p.add_argument("--limit-per-collection", type=int, default=160)
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()

    recipes, seen = [], set()
    for slug in [s.strip() for s in args.collections.split(",") if s.strip()]:
        print("fetch", slug)
        r = requests.get(BASE.format(slug), timeout=120)
        r.raise_for_status()
        kept = 0
        for line in r.text.splitlines():
            try:
                raw = json.loads(line)
                row = convert(raw)
            except Exception:
                continue
            if not row:
                continue
            key = (row["title"].lower(), row["source_title"])
            if key in seen:
                continue
            seen.add(key)
            recipes.append(row)
            kept += 1
            if kept >= args.limit_per_collection:
                break
        print("  kept", kept)

    recipes.sort(key=lambda r: (len(r["fruits"]), r["title"].lower()))
    out = Path(args.out)
    out.write_text(json.dumps(recipes, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", len(recipes), "recipes to", out)
    by_fruit = {}
    for row in recipes:
        for fruit in row["fruits"]:
            by_fruit[fruit] = by_fruit.get(fruit, 0) + 1
    print("by fruit", by_fruit)


if __name__ == "__main__":
    main()
