"""Tests for the local recipe RAG layer."""
from app.recipes import (
    FRUIT_STEMS, RecipeClient, RecipeIndex, RecipeStore, find_recipes,
    fruit_hits, missing_fruits,
)


def test_recipe_corpus_is_valid():
    store = RecipeStore()
    assert len(store) >= 30
    ids = [r["id"] for r in store.recipes]
    assert len(ids) == len(set(ids))
    for recipe in store.recipes:
        assert recipe["title"] and recipe["ingredients"] and recipe["steps"]
        assert recipe["fruits"]
        assert set(recipe["fruits"]) <= set(FRUIT_STEMS)
        assert recipe["source"] == "team-authored"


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


def test_no_fruit_message():
    store = RecipeStore()
    index = RecipeIndex(store, use_embeddings=False)
    payload = find_recipes(store, index, FakeClient(),
                           {"apple": 0, "banana": 0, "orange": 0, "pear": 0},
                           "", top_k=5)
    assert payload["results"] == []
    assert "не найдено" in payload["message"].lower()
