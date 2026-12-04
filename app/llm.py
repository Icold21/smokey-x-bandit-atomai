"""Optional KBJU card through a local Ollama model (qwen3.5:4b)."""
import json
import re

import requests

from app import config

SYSTEM = (
    "Ты помощник по питанию. Отвечай только валидным JSON без markdown. "
    "Значения — на 100 граммов съедобной части, приблизительные."
)

PROMPT = """На фото найдены фрукты: {fruits}.
Составь карточку КБЖУ на 100 г для каждого найденного фрукта и одно короткое
идея подачи. Верни JSON строго такой формы:
{{
  "fruits": [
    {{"name": "apple", "kcal": 52, "protein_g": 0.3, "fat_g": 0.2,
      "carbs_g": 14.0, "fiber_g": 2.4}}
  ],
  "serving_idea": "одно предложение",
  "note": "значения приблизительные, ориентир USDA"
}}
Названия фруктов только из списка: apple, banana, orange, pear."""


def build_prompt(counts):
    fruits = ", ".join(f"{name} x{n}" for name, n in counts.items() if n)
    return PROMPT.format(fruits=fruits or "нет фруктов")


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


class FruitCardClient:
    def __init__(self, url=None, model=None, timeout=180):
        self.url = (url or config.OLLAMA_URL).rstrip("/")
        self.model = model or config.OLLAMA_MODEL
        self.timeout = timeout

    def available(self):
        try:
            r = requests.get(f"{self.url}/api/tags", timeout=3)
            return r.ok
        except requests.RequestException:
            return False

    def card(self, counts):
        if not any(counts.values()):
            return {"fruits": [], "serving_idea": "Фрукты не найдены.",
                    "note": "Нечего считать."}
        prompt = SYSTEM + "\n\n" + build_prompt(counts)
        r = requests.post(
            f"{self.url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False,
                  "format": "json", "options": {"temperature": 0.2, "num_predict": 500}},
            timeout=self.timeout,
        )
        r.raise_for_status()
        payload = r.json()
        return parse_json(payload.get("response", "{}"))
