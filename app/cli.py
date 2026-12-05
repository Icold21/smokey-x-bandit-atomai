"""Command-line front-end for the same local pipeline as the PyQt app.

Examples:
  python -m app.cli image photo.jpg
  python -m app.cli folder ./photos --out ./out
  python -m app.cli csv list.csv --out ./out
"""
import argparse
import json
import sys
from pathlib import Path

from app.pipeline import (
    FruitPipeline, collect_images, read_csv_paths, summarize_counts, write_batch_csv,
)
from app.recipes import RecipeClient, RecipeIndex, RecipeStore, find_recipes


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    one = sub.add_parser("image")
    one.add_argument("path")
    one.add_argument("--json", action="store_true", help="print the full result as JSON")

    for name in ("folder", "csv"):
        b = sub.add_parser(name)
        b.add_argument("path")
        b.add_argument("--out", default="fruit_results")

    recipe = sub.add_parser("recipe")
    recipe.add_argument("path")
    recipe.add_argument("--query", default="", help="user request for the recipe search")
    recipe.add_argument("--top", type=int, default=5)
    recipe.add_argument("--model", default=None)
    recipe.add_argument("--url", default=None)
    recipe.add_argument("--json", action="store_true")

    imp = sub.add_parser("import-recipes")
    imp.add_argument("path", help="PDF cookbook to parse")
    imp.add_argument("--json", action="store_true")

    args = p.parse_args(argv)

    if args.cmd == "import-recipes":
        from app.pdf_recipes import import_pdf
        recipes, merged = import_pdf(args.path)
        if args.json:
            print(json.dumps({"added": len(recipes), "total": len(merged),
                              "recipes": recipes}, ensure_ascii=False, indent=1))
        else:
            print(f"added {len(recipes)} recipes; total {len(merged)}")
            for r in recipes[:20]:
                print("  -", r["title"])
        return 0

    pipeline = FruitPipeline()

    if args.cmd == "recipe":
        r = pipeline.detect(args.path)
        if r.error:
            print(r.error, file=sys.stderr)
            return 1
        store = RecipeStore()
        result = find_recipes(store, RecipeIndex(store),
                              RecipeClient(url=args.url, model=args.model),
                              r.counts, args.query, args.top)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=1))
        else:
            print(r.path)
            print("  " + "  ".join(f"{k}: {v}" for k, v in r.counts.items()))
            print("  queries:", "; ".join(result["queries"]))
            for i, rec in enumerate(result["results"], 1):
                print(f"  {i}. {rec['title']} ({rec['time_min']} min)")
                print("     why:", rec.get("why", ""))
                if rec.get("missing"):
                    print("     missing:", ", ".join(rec["missing"]))
        return 0

    if args.cmd == "image":
        r = pipeline.detect(args.path)
        if args.json:
            print(json.dumps({"path": str(r.path), "counts": r.counts,
                              "detections": r.detections, "error": r.error},
                             ensure_ascii=False, indent=1))
        else:
            print(r.path)
            print("  " + "  ".join(f"{k}: {v}" for k, v in r.counts.items()))
            for d in r.detections:
                print(f"  {d['label']:6s} {d['score']:.3f} {d['box']}")
            if r.error:
                print("  error:", r.error)
        return 0 if not r.error else 1

    paths = collect_images(args.path) if args.cmd == "folder" else read_csv_paths(args.path)
    if args.cmd == "csv":
        base = Path(args.path).parent
        paths = [p if p.is_absolute() else base / p for p in paths]
        paths = [p for p in paths if p.exists()]
    if not paths:
        print("no images found", file=sys.stderr)
        return 1
    results = pipeline.detect_many(
        paths, progress=lambda i, n, path: print(f"{i}/{n} {Path(path).name}",
                                                 file=sys.stderr))
    det, summary = write_batch_csv(results, args.out)
    print(json.dumps(summarize_counts(results), ensure_ascii=False))
    print(det)
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
