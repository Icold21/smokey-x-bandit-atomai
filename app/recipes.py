"""Local RAG over a small fruit recipe book.

The product path is: detected fruit counts -> LLM generates search queries ->
keyword/BM25 prefilter -> dense embedding top-k -> LLM picks the best recipes for
the user's request. The LLM never sees the whole book; it sees only the retrieved
candidates. Everything runs locally through Ollama plus a local embedding model.

If sentence-transformers or its model is unavailable, retrieval falls back to
TF-IDF and keyword coverage, so the feature still works offline.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from app import config
from app.llm import parse_json

FRUIT_RU = {"apple": "яблоко", "banana": "банан", "orange": "апельсин", "pear": "груша"}
FRUIT_STEMS = {
    "apple": ("яблок", "apple"),
    "banana": ("банан", "banana"),
    "orange": ("апельсин", "цитрус", "мандарин", "orange"),
    "pear": ("груш", "pear"),
}
TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.I)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower().replace("ё", "е")).strip()


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize(text))


def fruit_hits(text: str) -> set[str]:
    text = normalize(text)
    return {fruit for fruit, stems in FRUIT_STEMS.items()
            if any(stem in text for stem in stems)}


def recipe_text(recipe: dict) -> str:
    return " ".join([
        recipe.get("title", ""),
        " ".join(recipe.get("ingredients", [])),
        " ".join(recipe.get("tags", [])),
        " ".join(recipe.get("steps", [])),
    ])


def missing_fruits(recipe: dict, counts: dict) -> list[str]:
    have = {fruit for fruit, count in counts.items() if count}
    needed = set(recipe.get("fruits", [])) | fruit_hits(" ".join(recipe.get("ingredients", [])))
    return [FRUIT_RU[f] for f in sorted(needed - have)]


class RecipeStore:
    def __init__(self, path=None):
        self.path = Path(path or config.RECIPE_PATH)
        self.recipes = json.loads(self.path.read_text(encoding="utf-8"))
        known = {r["id"] for r in self.recipes}
        for extra_path in (config.RECIPE_PUBLIC_PATH, config.RECIPE_USER_PATH):
            if extra_path.exists():
                extra = json.loads(extra_path.read_text(encoding="utf-8"))
                self.recipes += [r for r in extra if r.get("id") not in known]
                known |= {r["id"] for r in extra}
        self.by_id = {r["id"]: r for r in self.recipes}

    def __len__(self):
        return len(self.recipes)

    def keyword_candidates(self, counts, query="", limit=None):
        """Regex/stem prefilter: recipes that mention a detected fruit."""
        wanted = {f for f, n in counts.items() if n}
        wanted |= fruit_hits(query)
        rows = []
        for recipe in self.recipes:
            text = recipe_text(recipe)
            hits = set(recipe.get("fruits", [])) | fruit_hits(text)
            if wanted and not (wanted & hits):
                continue
            coverage = len(wanted & hits) / len(wanted) if wanted else 0.0
            q_tokens = set(tokens(query))
            overlap = 0.0
            if q_tokens:
                overlap = len(q_tokens & set(tokens(text))) / len(q_tokens)
            rows.append((2.0 * coverage + overlap, recipe))
        rows.sort(key=lambda item: item[0], reverse=True)
        if limit:
            rows = rows[:limit]
        return [recipe for _, recipe in rows]


class _DenseEncoder:
    """Small transformers wrapper for a Sentence-Transformers checkpoint.

    We deliberately avoid importing `sentence_transformers` here: this repository
    has its own top-level `datasets` package, which shadows the HuggingFace
    `datasets` module that sentence-transformers imports. Loading the checkpoint
    through transformers keeps both packages usable in the same process.
    """

    def __init__(self, model_name):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def encode(self, texts, normalize=True):
        batch = self.tokenizer(texts, padding=True, truncation=True,
                               max_length=256, return_tensors="pt")
        with self.torch.no_grad():
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            vectors = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            if normalize:
                vectors = self.torch.nn.functional.normalize(vectors, p=2, dim=1)
        return vectors.cpu().numpy()


class RecipeIndex:
    """Hybrid lexical + dense index over the recipe book."""

    def __init__(self, store: RecipeStore, use_embeddings=None, model_name=None):
        self.store = store
        self.use_embeddings = (config.RECIPE_EMBEDDINGS if use_embeddings is None
                               else use_embeddings)
        self.model_name = model_name or config.RECIPE_EMBED_MODEL
        self._vectorizer = None
        self._matrix = None
        self._encoder = None
        self._embeddings = None
        self._embedding_ids = None
        self._ensure_lexical()

    def _ensure_lexical(self):
        if self._matrix is not None:
            return
        from sklearn.feature_extraction.text import TfidfVectorizer

        texts = [recipe_text(r) for r in self.store.recipes]
        # Character n-grams handle Russian inflection without a stemmer.
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                           min_df=1)
        self._matrix = self._vectorizer.fit_transform(texts)

    def _cache_path(self):
        return config.RECIPE_CACHE

    def _texts_hash(self):
        payload = self.model_name + "\n" + "\n".join(
            recipe_text(r) for r in self.store.recipes)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _ensure_dense(self):
        if not self.use_embeddings or self._embeddings is not None:
            return
        cache = self._cache_path()
        digest = self._texts_hash()
        if cache.exists():
            try:
                data = np.load(cache, allow_pickle=False)
                if str(data["digest"]) == digest:
                    self._embeddings = data["vectors"]
                    self._embedding_ids = [str(v) for v in data["ids"]]
                    if self._encoder is None:
                        self._encoder = _DenseEncoder(self.model_name)
                    return
            except Exception:
                pass
        try:
            self._encoder = _DenseEncoder(self.model_name)
            texts = [recipe_text(r) for r in self.store.recipes]
            vectors = self._encoder.encode(texts, normalize=True)
            self._embeddings = np.asarray(vectors, dtype=np.float32)
            self._embedding_ids = [r["id"] for r in self.store.recipes]
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, digest=digest,
                                ids=np.asarray(self._embedding_ids),
                                vectors=self._embeddings)
        except Exception:
            # The TF-IDF path is a deliberate offline fallback.
            self.use_embeddings = False
            self._embeddings = None

    def _lexical_scores(self, queries):
        from sklearn.metrics.pairwise import cosine_similarity

        text = " ".join(queries).strip() or "фруктовый рецепт"
        q = self._vectorizer.transform([text])
        return cosine_similarity(q, self._matrix).ravel()

    def _dense_scores(self, queries):
        self._ensure_dense()
        if self._embeddings is None or self._encoder is None:
            return None
        vec = self._encoder.encode([" ".join(queries)], normalize=True)[0]
        return self._embeddings @ np.asarray(vec, dtype=np.float32)

    def search(self, queries, counts, top_k=10, allowed_ids=None):
        self._ensure_lexical()
        lexical = self._lexical_scores(queries)
        dense = self._dense_scores(queries)
        wanted = {f for f, n in counts.items() if n}
        wanted |= fruit_hits(" ".join(queries))
        allowed = set(allowed_ids) if allowed_ids is not None else None

        scores = []
        for i, recipe in enumerate(self.store.recipes):
            if allowed is not None and recipe["id"] not in allowed:
                continue
            hits = set(recipe.get("fruits", [])) | fruit_hits(recipe_text(recipe))
            coverage = len(wanted & hits) / len(wanted) if wanted else 0.0
            if wanted and not (wanted & hits):
                # Keep a small floor so the dense model can still surface a
                # surprising match, but never outrank fruit-compatible rows.
                coverage = 0.0
            if dense is None:
                score = 0.70 * float(lexical[i]) + 0.30 * coverage
            else:
                score = (0.50 * float(dense[i]) + 0.30 * float(lexical[i])
                         + 0.20 * coverage)
            scores.append((score, float(lexical[i]),
                           float(dense[i]) if dense is not None else 0.0,
                           coverage, recipe))
        scores.sort(key=lambda row: row[0], reverse=True)
        return [dict(recipe=row[4], score=round(row[0], 4),
                     lexical=round(row[1], 4), dense=round(row[2], 4),
                     fruit_coverage=round(row[3], 4))
                for row in scores[:top_k]]


class RecipeClient:
    """Thin Ollama client for query generation and final recipe selection."""

    def __init__(self, url=None, model=None, timeout=180):
        self.url = (url or config.OLLAMA_URL).rstrip("/")
        self.model = model or config.OLLAMA_MODEL
        self.timeout = timeout

    def models(self):
        import requests

        r = requests.get(f"{self.url}/api/tags", timeout=5)
        r.raise_for_status()
        out = []
        for item in r.json().get("models", []):
            caps = item.get("capabilities") or []
            if not caps or "completion" in caps:
                out.append(item["name"])
        return out

    def available(self):
        try:
            self.models()
            return True
        except Exception:
            return False

    def _generate(self, prompt, num_predict=700):
        import requests

        body = {"model": self.model, "prompt": prompt, "stream": False,
                "format": "json", "think": False,
                "options": {"temperature": 0.2, "num_predict": num_predict}}
        r = requests.post(f"{self.url}/api/generate", json=body,
                          timeout=self.timeout)
        r.raise_for_status()
        payload = r.json()
        if not payload.get("response"):
            # Older Ollama builds may ignore `think`; retry without it.
            body.pop("think", None)
            r = requests.post(f"{self.url}/api/generate", json=body,
                              timeout=self.timeout)
            r.raise_for_status()
            payload = r.json()
        return parse_json(payload.get("response", "{}"))

    @staticmethod
    def _fruit_line(counts):
        return ", ".join(f"{name} x{n}" for name, n in counts.items() if n) or "нет фруктов"

    def queries(self, counts, user_query=""):
        fallback = [user_query.strip()] if user_query.strip() else []
        fallback += [f"рецепт с {FRUIT_RU[f]}" for f, n in counts.items() if n]
        if not fallback:
            fallback = ["фруктовый рецепт"]
        prompt = (
            "Ты помощник повара. На фото найдены фрукты: "
            f"{self._fruit_line(counts)}.\n"
            f"Запрос пользователя: {user_query or 'без дополнительных пожеланий'}.\n"
            "Сгенерируй 3-5 коротких поисковых запросов по русской книге фруктовых "
            "рецептов. Учитывай фрукты, ограничения и настроение пользователя. "
            'Верни строго JSON: {"queries": ["...", "..."]}.'
        )
        try:
            payload = self._generate(prompt, num_predict=220)
            queries = payload.get("queries") if isinstance(payload, dict) else None
            if isinstance(queries, list):
                clean = [str(q).strip() for q in queries if str(q).strip()]
                if clean:
                    return clean[:5]
        except Exception:
            pass
        return fallback[:5]

    def choose(self, counts, user_query, candidates, top_n):
        compact = []
        for hit in candidates:
            r = hit["recipe"]
            compact.append({
                "id": r["id"], "title": r["title"], "fruits": r["fruits"],
                "ingredients": r["ingredients"], "tags": r["tags"],
                "time_min": r["time_min"], "servings": r["servings"],
            })
        prompt = (
            "Ты выбираешь рецепты из локальной книги. Не выдумывай рецепты и id.\n"
            f"На фото: {self._fruit_line(counts)}.\n"
            f"Запрос пользователя: {user_query or 'подобрать подходящий рецепт'}.\n"
            f"Кандидаты: {json.dumps(compact, ensure_ascii=False)}\n"
            f"Выбери до {top_n} лучших рецептов. Верни строго JSON: "
            '{"recipes": [{"id": "...", "why": "почему подходит", '
            '"missing": ["чего не хватает"], "title_ru": "название по-русски", '
            '"ingredients_ru": ["..."], "steps_ru": ["..."]}]}. '
            "Для английских исторических рецептов обязательно заполни title_ru, "
            "ingredients_ru и steps_ru переводом; единицы и числа сохрани. "
            "Порядок — от лучшего к худшему."
        )
        try:
            payload = self._generate(prompt, num_predict=1600)
            rows = payload.get("recipes") if isinstance(payload, dict) else None
            if isinstance(rows, list) and rows:
                by_id = {h["recipe"]["id"]: h for h in candidates}
                out = []
                for row in rows:
                    rid = str(row.get("id", ""))
                    if rid not in by_id:
                        continue
                    hit = by_id[rid]
                    extra = {}
                    for key in ("title_ru", "ingredients_ru", "steps_ru"):
                        if row.get(key):
                            extra[key] = row[key]
                    out.append(dict(hit, why=str(row.get("why", "")),
                                    missing=[str(x) for x in row.get("missing", [])],
                                    **extra))
                if out:
                    return out[:top_n]
        except Exception:
            pass
        return [dict(hit, why="Совпадение по фруктам и запросу.",
                     missing=missing_fruits(hit["recipe"], counts))
                for hit in candidates[:top_n]]


def find_recipes(store, index, client, counts, user_query="", top_k=5):
    if not any(counts.values()):
        return {"queries": [], "model": getattr(client, "model", ""),
                "results": [], "message": "На фото не найдено фруктов."}
    queries = client.queries(counts, user_query) if client else [
        user_query or "фруктовый рецепт"]
    # Stage 1: regex/stem fruit prefilter. Stage 2: dense top-k inside that set.
    prefilter = store.keyword_candidates(counts, user_query,
                                         limit=max(top_k * 8, 60))
    allowed = {r["id"] for r in prefilter}
    if len(allowed) < min(top_k, 5):
        allowed = None
    candidates = index.search(queries, counts, top_k=max(top_k * 3, 20),
                              allowed_ids=allowed)
    if not candidates:
        fallback = store.keyword_candidates(counts, user_query,
                                            limit=max(top_k * 3, 20))
        candidates = [dict(recipe=r, score=0.0, lexical=0.0, dense=0.0,
                           fruit_coverage=1.0) for r in fallback]
    if not candidates:
        return {"queries": queries, "model": getattr(client, "model", ""),
                "results": [], "message": "Подходящих рецептов не нашлось."}
    picked = client.choose(counts, user_query, candidates, top_k) if client else [
        dict(hit, why="Совпадение по фруктам и запросу.",
             missing=missing_fruits(hit["recipe"], counts))
        for hit in candidates[:top_k]
    ]
    results = []
    for hit in picked:
        recipe = dict(hit["recipe"])
        for src, dst in (("title_ru", "title"),
                         ("ingredients_ru", "ingredients"),
                         ("steps_ru", "steps")):
            if hit.get(src):
                recipe[dst] = hit[src]
        recipe["why"] = hit.get("why", "")
        recipe["missing"] = hit.get("missing", [])
        recipe["score"] = hit.get("score", 0.0)
        results.append(recipe)
    return {"queries": queries, "model": getattr(client, "model", ""),
            "results": results}
