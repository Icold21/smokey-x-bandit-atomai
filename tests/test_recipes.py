"""Tests for the local recipe RAG layer."""
import pytest

from app.recipes import (
    FRUIT_STEMS, RecipeClient, RecipeIndex, RecipeStore, find_recipes,
    fruit_hits, missing_fruits,
)
from app.pdf_recipes import import_pdf, parse_pdf
from app.ui import ingredient_html


def test_recipe_corpus_is_valid():
    store = RecipeStore()
    assert len(store) >= 30
    ids = [r["id"] for r in store.recipes]
    assert len(ids) == len(set(ids))
    for recipe in store.recipes:
        assert recipe["title"] and recipe["ingredients"] and recipe["steps"]
        assert recipe["fruits"]
        assert set(recipe["fruits"]) <= set(FRUIT_STEMS)
        assert recipe["source"] in {"team-authored", "public-domain", "user-pdf"}


def test_keyword_prefilter_keeps_fruit_matches():
    store = RecipeStore()
    rows = store.keyword_candidates({"apple": 2}, "быстрый завтрак")
    assert rows
    for recipe in rows:
        text = " ".join([recipe["title"], *recipe["ingredients"], *recipe["steps"]])
        assert "apple" in recipe["fruits"] or fruit_hits(text)


def test_tfidf_search_ranks_apple_recipe():
    store = RecipeStore()
    index = RecipeIndex(store, use_embeddings=False)
    hits = index.search(["быстрый завтрак с яблоком"], {"apple": 2}, top_k=5)
    assert hits
    assert any("apple" in h["recipe"]["fruits"] for h in hits[:3])
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_missing_fruits():
    recipe = {"fruits": ["apple", "pear"],
              "ingredients": ["яблоко", "груша", "мёд"]}
    assert missing_fruits(recipe, {"apple": 1, "banana": 0}) == ["груша"]


def test_ingredient_checkmarks():
    assert "✓" in ingredient_html("яблоко", {"apple"})
    assert "✓" not in ingredient_html("мёд", {"apple"})


class FakeClient:
    model = "fake-qwen"

    def queries(self, counts, user_query=""):
        return ["быстрый завтрак с яблоком", "что приготовить из груши"]

    def choose(self, counts, user_query, candidates, top_n):
        return [dict(candidates[0], why="тестовое объяснение", missing=[])]


def test_find_recipes_with_fake_llm():
    store = RecipeStore()
    index = RecipeIndex(store, use_embeddings=False)
    payload = find_recipes(store, index, FakeClient(),
                           {"apple": 2, "banana": 0, "orange": 0, "pear": 1},
                           "хочу быстрый завтрак", top_k=3)
    assert payload["queries"]
    assert payload["model"] == "fake-qwen"
    assert payload["results"]
    assert payload["results"][0]["why"] == "тестовое объяснение"
    assert "missing" not in payload["results"][0]


def test_pdf_import(tmp_path):
    pytest.importorskip("reportlab")
    from reportlab.pdfgen import canvas

    pdf = tmp_path / "book.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(72, 760, "Apple Pancakes")
    for i, line in enumerate(["Ingredients", "- 2 apples", "- 100 g flour",
                              "Directions", "1. Mix the batter",
                              "2. Fry the pancakes"]):
        c.drawString(72, 730 - i * 16, line)
    c.showPage()
    c.drawString(72, 760, "Pear Salad")
    for i, line in enumerate(["Ingredients", "- 2 pears", "- 50 g cheese",
                              "Directions", "1. Slice the pears",
                              "2. Add cheese"]):
        c.drawString(72, 730 - i * 16, line)
    c.showPage()
    c.save()

    recipes = parse_pdf(pdf)
    assert len(recipes) == 2
    assert recipes[0]["fruits"] == ["apple"]
    assert recipes[1]["fruits"] == ["pear"]
    assert recipes[0]["source"] == "user-pdf"

    added, merged = import_pdf(pdf, tmp_path / "user_recipes.json")
    assert len(added) == 2 and len(merged) == 2
    again, merged2 = import_pdf(pdf, tmp_path / "user_recipes.json")
    assert len(again) == 2 and len(merged2) == 2  # deduplicated by id


def test_no_fruit_message():
    store = RecipeStore()
    index = RecipeIndex(store, use_embeddings=False)
    payload = find_recipes(store, index, FakeClient(),
                           {"apple": 0, "banana": 0, "orange": 0, "pear": 0},
                           "", top_k=5)
    assert payload["results"] == []
    assert "не найдено" in payload["message"].lower()
