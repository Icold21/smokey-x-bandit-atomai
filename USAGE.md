# Using Fruit Lens

A short walkthrough, no setup theory. The video is 30 seconds:
[docs/demo.mp4](docs/demo.mp4).

## Start it

Windows installer: run `FruitLens-Setup.exe` from
[Releases](https://github.com/Icold21/smokey-x-bandit-atomai/releases/tag/v1.1),
then launch **Fruit Lens** from the Start Menu. The installer can set up the
Python environment for you; if you skip that step, run `FruitLens.bat` once and
it will do the same.

From source: `scripts\install_windows.ps1` once, then `FruitLens.bat`. The app
opens on the **Детекция** tab.

## 1. Count fruit on a photo

Press **Открыть фото** and pick a JPEG or PNG. Boxes appear with class and
confidence, and the line above the table shows the count for apple, banana,
orange and pear. **Папка (batch)** and **CSV (batch)** do the same for many
files and write two CSVs: one row per object, one summary row per image.

## 2. Get the KBJU card

Press **Карточка КБЖУ**. The app sends only the fruit counts to the local
Ollama model (`qwen3.5:4b`), not the image. You get calories, protein, fat,
carbs and fiber per 100 g, plus a serving idea. The answer is cached in SQLite
by fruit counts, so the same scene opens instantly next time.
If Ollama is not running, this button is the only thing that stops working.

## 3. Find a recipe

Open **Рецепты** after a detection. The current counts are already there. Type
what you want, for example `быстрый завтрак без духовки`, choose 1–20 results
and press **Найти рецепт**.

What happens behind the button: Ollama turns the request and counts into a few
search queries; the app filters the local books by fruit, ranks the candidates
with TF-IDF and multilingual embeddings, then asks Ollama to pick the best ones
and explain why. Each card shows ingredients, steps and the book it came from;
fruit detected and passed to the prompt gets a green tick in the ingredient list. If Ollama or the embedding model is unavailable, the app
still returns deterministic keyword/embedding matches.

## 4. Add your own PDF cookbook

In **Рецепты**, press **Загрузить PDF-книгу** and choose a PDF. The parser
expects one recipe per page: a title, an ingredients block and a directions
block. Pages without apple, banana, orange or pear are skipped. Imported
recipes are added to `data/recipes/user_recipes.json` and show up in the next
search. The CLI does the same thing:

```bash
python -m app.cli import-recipes book.pdf
```

The parser is deliberately simple. Two-column or heavily illustrated books may
need a cleaner PDF or manual edits.

## 5. Edit the recipe book by hand

The **Рецепты** tab shows a read-only line with the path to the main JSON book,
usually `data/recipes/recipes.json` in the source tree. That file is plain JSON:
edit it in any editor, keep the fields (`id`, `title`, `fruits`, `ingredients`,
`steps`), and restart the app. The public-domain book sits next to it. Your PDF
imports go to `user_recipes.json` in the same folder when running from source,
or to `%LOCALAPPDATA%\FruitLens\user_recipes.json` in the installed build; the
app loads all three on start.

## 6. History and export

Every saved scene goes to SQLite with its image path, thumbnail, model,
threshold and detections. **История** survives restarts; you can reopen a
scene, export one scene or the whole history to CSV/JSON, or delete it. The
KBJU card can be rebuilt from a saved scene too.

## If something looks off

- No boxes: check that the image is a normal JPEG/PNG and the fruit is visible.
- KBJU or recipe explanations time out: start Ollama (`ollama serve`) and pull
  `qwen3.5:4b`.
- Recipe search works but has no explanations: Ollama is down; retrieval is
  still local.
- Install problems: [INSTALL.md](INSTALL.md) has the longer version.

Detection, history and the recipe books stay on the machine. The only network
calls are model downloads on first use and, if you use them, Ollama running
locally.
