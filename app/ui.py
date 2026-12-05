"""PyQt6 desktop UI for the local fruit detector."""
import html
import sys
from pathlib import Path

from PyQt6.QtCore import QSettings, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QFileDialog, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPushButton, QSpinBox, QSplitter, QTabWidget, QTableWidget,
    QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget,
)

from app import config
from app.db import HistoryDB
from app.llm import FruitCardClient
from app.pipeline import (
    FruitPipeline, collect_images, read_csv_paths, summarize_counts,
    thumbnail_bytes, write_batch_csv,
)
from app.recipes import (
    RecipeClient, RecipeIndex, RecipeStore, find_recipes, fruit_hits,
)


class DetectWorker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, pipeline, path):
        super().__init__()
        self.pipeline, self.path = pipeline, path

    def run(self):
        try:
            self.done.emit(self.pipeline.detect(self.path))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class BatchWorker(QThread):
    done = pyqtSignal(object, object, object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(int, int, str)

    def __init__(self, pipeline, paths, out_dir):
        super().__init__()
        self.pipeline, self.paths, self.out_dir = pipeline, paths, out_dir

    def run(self):
        try:
            results = self.pipeline.detect_many(
                self.paths, progress=lambda i, n, p: self.progress.emit(i, n, str(p)))
            det, summary = write_batch_csv(results, self.out_dir)
            self.done.emit(results, det, summary)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class CardWorker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, client, counts):
        super().__init__()
        self.client, self.counts = client, counts

    def run(self):
        try:
            self.done.emit(self.client.card(self.counts))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ModelsWorker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, url):
        super().__init__()
        self.url = url

    def run(self):
        try:
            self.done.emit(RecipeClient(url=self.url).models())
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class PdfImportWorker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            from app.pdf_recipes import import_pdf
            self.done.emit(import_pdf(self.path))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class RecipeWorker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, store, index, client, counts, query, top_k):
        super().__init__()
        self.store, self.index = store, index
        self.client, self.counts = client, counts
        self.query, self.top_k = query, top_k

    def run(self):
        try:
            self.done.emit(find_recipes(self.store, self.index, self.client,
                                        self.counts, self.query, self.top_k))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


CLASS_COLOR = {
    "apple": "#dc2626",
    "banana": "#ca8a04",
    "orange": "#ea580c",
    "pear": "#16a34a",
}
SOURCE_RU = {
    "team-authored": "наша подборка",
    "public-domain": "общественное достояние",
    "user-pdf": "ваша PDF-книга",
}


def counts_text(counts):
    parts = [f"{config.CLASS_RU[c]}: {counts.get(c, 0)}" for c in config.CLASSES]
    return "   ".join(parts)


def counts_html(counts):
    parts = [
        "<span style='color:{};font-size:17px'>●</span> {} <b>{}</b>".format(
            CLASS_COLOR[c], config.CLASS_RU[c], counts.get(c, 0))
        for c in config.CLASSES
    ]
    return "&nbsp;&nbsp;&nbsp;&nbsp;".join(parts)


def card_html(payload, counts):
    if not isinstance(payload, dict):
        return "<p>Модель вернула неожиданный ответ.</p>"
    fruits = payload.get("fruits") or []
    rows = []
    for f in fruits:
        name = str(f.get("name", ""))
        rows.append(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                html.escape(config.CLASS_RU.get(name, name)),
                f.get("kcal", "—"), f.get("protein_g", "—"), f.get("fat_g", "—"),
                f.get("carbs_g", "—"), f.get("fiber_g", "—")))
    table = ""
    if rows:
        table = ("<table border='1' cellspacing='0' cellpadding='4'>"
                 "<tr><th>Фрукт</th><th>ккал</th><th>белки</th><th>жиры</th>"
                 "<th>углеводы</th><th>клетчатка</th></tr>" + "".join(rows) + "</table>")
    return (f"<p><b>Найдено:</b> {html.escape(counts_text(counts))}</p>"
            "<p style='color:#64748b'>Значения на 100 г съедобной части; "
            f"источник — локальная модель {config.OLLAMA_MODEL}.</p>"
            f"{table}"
            f"<p><b>Идея подачи:</b> {html.escape(str(payload.get('serving_idea', '')))}</p>"
            f"<p><i>{html.escape(str(payload.get('note', 'Значения приблизительные.')))}</i></p>")


def ingredient_html(text, have):
    text = str(text)
    if fruit_hits(text) & have:
        return ("<li>{}&nbsp;&nbsp;<span style='color:#16a34a;"
                "font-weight:700'>✓</span></li>".format(html.escape(text)))
    return "<li>{}</li>".format(html.escape(text))


def recipes_html(payload, counts):
    if not isinstance(payload, dict):
        return "<p>Модель вернула неожиданный ответ.</p>"
    results = payload.get("results") or []
    queries = payload.get("queries") or []
    if not results:
        return ("<p><b>Найдено:</b> {}</p><p>{}</p>".format(
            counts_html(counts),
            html.escape(str(payload.get("message", "Подходящих рецептов не нашлось.")))))

    parts = [
        "<p style='margin:0 0 4px 0'><b>Найдено:</b> {}</p>".format(
            counts_html(counts)),
        "<p style='color:#64748b;margin:0 0 12px 0'><b>Поисковые запросы:</b> "
        "{}</p>".format(html.escape("; ".join(str(q) for q in queries))),
    ]
    have = {f for f, n in counts.items() if n}
    for i, recipe in enumerate(results, start=1):
        ingredients = "".join(ingredient_html(x, have)
                              for x in recipe.get("ingredients", []))
        steps = "".join("<li>{}</li>".format(html.escape(str(s)))
                        for s in recipe.get("steps", []))
        time_text = (f"{recipe['time_min']} мин"
                     if recipe.get("time_min") else "—")
        fruits = ", ".join(
            "<span style='color:{}'>{}</span>".format(
                CLASS_COLOR.get(str(x), "#334155"),
                html.escape(config.CLASS_RU.get(str(x), str(x))))
            for x in recipe.get("fruits", []))
        source_key = str(recipe.get("source", ""))
        source = recipe.get("source_title") or SOURCE_RU.get(source_key) or source_key
        source_html = ""
        if source:
            meta = [str(source)]
            if recipe.get("source_year"):
                meta.append(str(recipe["source_year"]))
            license_key = str(recipe.get("license", ""))
            if license_key == "public-domain":
                meta.append("public domain")
            elif license_key == "user-provided":
                meta.append("личная копия")
            elif license_key and license_key != "team-authored":
                meta.append(license_key)
            source_html = ("<p style='color:#64748b;margin-bottom:0'>"
                           "<b>Источник:</b> {}</p>".format(
                               html.escape(" · ".join(meta))))
        parts.append(
            "<table width='100%' cellspacing='0' cellpadding='12' "
            "bgcolor='#f8fafc'><tr><td>"
            "<h3 style='margin-top:0;margin-bottom:6px'>{}. {}</h3>"
            "<p style='color:#475569;margin-top:0'><b>Фрукты:</b> {} &nbsp;·&nbsp; "
            "<b>Время:</b> {} &nbsp;·&nbsp; <b>Порции:</b> {}</p>"
            "<p><b>Почему подходит:</b> {}</p>"
            "<p style='margin-bottom:2px'><b>Ингредиенты</b> "
            "<span style='color:#16a34a;font-weight:700'>✓</span> "
            "<span style='color:#64748b'>— фрукт найден на фото и передан "
            "в промпт</span></p>"
            "<ul>{}</ul>"
            "<p style='margin-bottom:2px'><b>Приготовление</b></p><ol>{}</ol>{}"
            "</td></tr></table><p></p>".format(
                i, html.escape(str(recipe.get("title", ""))),
                fruits,
                html.escape(time_text),
                html.escape(str(recipe.get("servings") or "—")),
                html.escape(str(recipe.get("why", ""))),
                ingredients, steps, source_html))
    return "".join(parts)


class MainWindow(QMainWindow):
    def __init__(self, db_path=None):
        super().__init__()
        self.setWindowTitle("Fruit Lens — детектор фруктов и рецептов")
        self.resize(1180, 760)
        self.db = HistoryDB(db_path or config.DB_PATH)
        self.settings = QSettings("SmokeyXBandit", "FruitDetector")
        self.pipeline = None
        self.result = None
        self._workers = []
        self._pixmap = None
        self._scene = None
        self._recipe_counts = {}
        self.setAcceptDrops(True)
        self._build()

    # ---------- layout ----------
    def _build(self):
        central = QWidget()
        central.setObjectName("Central")
        lay = QVBoxLayout(central)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("Fruit Lens")
        title.setObjectName("AppTitle")
        subtitle = QLabel("Фото фруктов → рецепты · КБЖУ · история")
        subtitle.setObjectName("AppSubtitle")
        header.addWidget(title)
        header.addWidget(subtitle)
        header.addStretch(1)
        lay.addLayout(header)

        tabs = QTabWidget()
        tabs.addTab(self._detect_tab(), "Детекция")
        tabs.addTab(self._recipe_tab(), "Рецепты")
        tabs.addTab(self._history_tab(), "История")
        self.tabs = tabs
        lay.addWidget(tabs, 1)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Готов. Модель загрузится при первом запуске.")

    def _detect_tab(self):
        left = QWidget()
        root = QVBoxLayout(left)
        bar = QHBoxLayout()
        self.btn_image = QPushButton("Открыть фото")
        self.btn_folder = QPushButton("Папка (batch)")
        self.btn_csv = QPushButton("CSV (batch)")
        self.btn_save = QPushButton("Сохранить сцену")
        self.btn_card = QPushButton("Карточка КБЖУ")
        self.btn_recipe = QPushButton("Найти рецепт")
        for b in (self.btn_image, self.btn_folder, self.btn_csv):
            bar.addWidget(b)
        bar.addStretch(1)
        bar.addWidget(self.btn_save)
        bar.addWidget(self.btn_card)
        bar.addWidget(self.btn_recipe)
        root.addLayout(bar)

        self.image_label = QLabel("Откройте изображение")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(680, 470)
        self.image_label.setFrameShape(QFrame.Shape.StyledPanel)
        self.image_label.setStyleSheet("background:#14161a; color:#8b93a1;")
        root.addWidget(self.image_label, 1)

        self.counts_label = QLabel(counts_html({}))
        self.counts_label.setStyleSheet("font-size:15px; font-weight:600; padding:4px;")
        root.addWidget(self.counts_label)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Класс", "Уверенность", "x1", "y1", "x2", "y2"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMaximumHeight(190)
        root.addWidget(self.table)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addWidget(QLabel("<b>Карточка КБЖУ</b>"))
        self.card_view = QTextBrowser()
        self.card_view.setOpenExternalLinks(True)
        self.card_view.setHtml(
            "<p>Карточка считается локальной моделью "
            f"<code>{html.escape(config.OLLAMA_MODEL)}</code> через Ollama. "
            "Никакие данные не уходят в интернет.</p>")
        rl.addWidget(self.card_view, 1)
        tip = QLabel("Подсказка: batch-режим пишет два CSV — объекты и сводка по фото.")
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#6b7280;")
        rl.addWidget(tip)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([790, 360])
        wrapper = QWidget()
        lay = QVBoxLayout(wrapper)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        self.btn_image.clicked.connect(self.open_image)
        self.btn_folder.clicked.connect(self.open_folder)
        self.btn_csv.clicked.connect(self.open_csv)
        self.btn_save.clicked.connect(self.save_scene)
        self.btn_card.clicked.connect(self.make_card)
        self.btn_recipe.clicked.connect(self.open_recipe_tab)
        return wrapper

    def _recipe_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        self.recipe_info = QLabel(
            "Сначала выполните детекцию на вкладке «Детекция» — рецепты "
            "подбираются по найденным фруктам.")
        self.recipe_info.setWordWrap(True)
        lay.addWidget(self.recipe_info)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Ollama:"))
        self.recipe_url = QLineEdit(
            str(self.settings.value("ollama_url", config.OLLAMA_URL)))
        self.recipe_url.setPlaceholderText("http://127.0.0.1:11434")
        bar.addWidget(self.recipe_url, 2)
        self.recipe_model = QComboBox()
        self.recipe_model.setEditable(True)
        saved_model = str(self.settings.value("ollama_model", config.OLLAMA_MODEL))
        self.recipe_model.addItem(saved_model)
        bar.addWidget(self.recipe_model, 2)
        self.btn_models = QPushButton("Обновить модели")
        bar.addWidget(self.btn_models)
        self.btn_pdf = QPushButton("Загрузить PDF-книгу")
        bar.addWidget(self.btn_pdf)
        lay.addLayout(bar)

        ask = QHBoxLayout()
        ask.addWidget(QLabel("Запрос:"))
        self.recipe_query = QLineEdit()
        self.recipe_query.setPlaceholderText(
            "например: быстрый завтрак без сахара, что-то тёплое на двоих")
        ask.addWidget(self.recipe_query, 4)
        ask.addWidget(QLabel("Топ:"))
        self.recipe_top = QSpinBox()
        self.recipe_top.setRange(1, 20)
        self.recipe_top.setValue(int(self.settings.value("recipe_top_k",
                                                         config.RECIPE_TOP_K)))
        ask.addWidget(self.recipe_top)
        self.btn_find_recipe = QPushButton("Найти рецепт")
        self.btn_find_recipe.setEnabled(False)
        ask.addWidget(self.btn_find_recipe)
        lay.addLayout(ask)

        path_row = QHBoxLayout()
        path_row.addWidget(QLabel("Файл рецептов:"))
        self.recipe_path = QLineEdit(str(config.RECIPE_PATH))
        self.recipe_path.setReadOnly(True)
        self.recipe_path.setCursorPosition(0)
        self.recipe_path.setStyleSheet(
            "color:#475569; background:#f8fafc; border-color:#e2e8f0;")
        self.recipe_path.setToolTip(
            "Основная книга рецептов. Публичная коллекция и ваши PDF-импорты "
            "подхватываются из этой же папки.")
        path_row.addWidget(self.recipe_path, 1)
        lay.addLayout(path_row)

        self.recipe_status = QLabel(
            "Локальный RAG: запросы генерирует Ollama, поиск идёт по локальной "
            "книге рецептов.")
        self.recipe_status.setWordWrap(True)
        self.recipe_status.setStyleSheet("color:#6b7280;")
        lay.addWidget(self.recipe_status)

        self.recipe_view = QTextBrowser()
        self.recipe_view.setOpenExternalLinks(False)
        self.recipe_view.setHtml(
            "<h3>Рецепты</h3><p>Загрузите фото, затем задайте запрос и нажмите "
            "«Найти рецепт». Вся обработка локальная.</p>")
        lay.addWidget(self.recipe_view, 1)

        self._recipe_store = None
        self._recipe_index = None
        try:
            self._recipe_store = RecipeStore()
            self._recipe_index = RecipeIndex(self._recipe_store)
            self.recipe_status.setText(
                f"Книга рецептов: {len(self._recipe_store)} шт. "
                "Модель эмбеддингов загрузится при первом поиске.")
        except Exception as exc:
            self.recipe_status.setText(f"Книга рецептов не загрузилась: {exc}")

        self.btn_models.clicked.connect(self._refresh_recipe_models)
        self.btn_pdf.clicked.connect(self._import_recipe_pdf)
        self.btn_find_recipe.clicked.connect(self._find_recipes)
        self.recipe_url.editingFinished.connect(self._refresh_recipe_models)
        return page

    def _import_recipe_pdf(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "PDF-книга рецептов", str(config.ROOT), "PDF (*.pdf)")
        if not path:
            return
        self.recipe_status.setText("Разбираю PDF и добавляю фруктовые рецепты…")
        self.btn_pdf.setEnabled(False)
        worker = PdfImportWorker(path)

        def done(result):
            recipes, merged = result
            self._recipe_store = RecipeStore()
            self._recipe_index = RecipeIndex(self._recipe_store)
            self.btn_pdf.setEnabled(True)
            if not recipes:
                self.recipe_status.setText(
                    "В PDF не найдено фруктовых рецептов. Нужны страницы с "
                    "ингредиентами и шагами, где упомянуты яблоко, банан, "
                    "апельсин или груша.")
                return
            titles = ", ".join(r["title"] for r in recipes[:4])
            self.recipe_status.setText(
                f"Из PDF добавлено {len(recipes)} рецептов; всего в книге "
                f"{len(self._recipe_store)}. {titles}")
            self.recipe_view.setHtml(
                "<h3>PDF импортирован</h3><p>Добавлено рецептов: <b>{}</b>. "
                "Всего в локальной книге: <b>{}</b>.</p><ul>{}</ul>".format(
                    len(recipes), len(self._recipe_store),
                    "".join("<li>{}</li>".format(html.escape(r["title"]))
                            for r in recipes[:12])))

        def failed(message):
            self.btn_pdf.setEnabled(True)
            self._error(message)

        self._run(worker, done, failed)

    def _refresh_recipe_models(self):
        url = self.recipe_url.text().strip() or config.OLLAMA_URL
        self.recipe_status.setText("Проверяю Ollama…")
        worker = ModelsWorker(url)

        def done(names):
            current = self.recipe_model.currentText().strip()
            self.recipe_model.clear()
            if names:
                self.recipe_model.addItems(list(names))
                if current in names:
                    self.recipe_model.setCurrentText(current)
            else:
                self.recipe_model.addItem(config.OLLAMA_MODEL)
            self.recipe_status.setText(
                f"Ollama доступна, моделей: {len(names) or 1}. "
                "Книга рецептов готова.")

        def failed(message):
            self.recipe_status.setText(f"Ollama недоступна: {message}. "
                                       "Поиск уйдёт в локальный fallback.")

        self._run(worker, done, failed)

    def open_recipe_tab(self):
        if not self.result or self.result.error:
            self._error("Сначала выполните детекцию.")
            return
        self._update_recipe_counts(self.result.counts)
        self.tabs.setCurrentIndex(1)
        self.recipe_query.setFocus()

    def _update_recipe_counts(self, counts):
        self._recipe_counts = dict(counts)
        total = sum(counts.values())
        if total:
            self.recipe_info.setText("Текущая сцена: " + counts_html(counts) +
                                     ". Можно подбирать рецепт.")
        else:
            self.recipe_info.setText(
                "На текущей сцене фрукты не найдены — рецепт подобрать нельзя.")
        self.btn_find_recipe.setEnabled(bool(total))

    def _find_recipes(self):
        if not self._recipe_store or not self._recipe_index:
            self._error("Книга рецептов не загружена.")
            return
        if not self._recipe_counts or not sum(self._recipe_counts.values()):
            self._error("Сначала выполните детекцию: на фото нет фруктов.")
            return
        url = self.recipe_url.text().strip() or config.OLLAMA_URL
        model = self.recipe_model.currentText().strip() or config.OLLAMA_MODEL
        top_k = self.recipe_top.value()
        self.settings.setValue("ollama_url", url)
        self.settings.setValue("ollama_model", model)
        self.settings.setValue("recipe_top_k", top_k)
        self.recipe_view.setHtml(
            "<h3>Ищу рецепты…</h3><p>Ollama генерирует запросы, затем идёт "
            "поиск по книге и выбор лучших вариантов.</p>")
        self.btn_find_recipe.setEnabled(False)
        self.recipe_status.setText("Генерирую запросы и считаю эмбеддинги…")
        worker = RecipeWorker(self._recipe_store, self._recipe_index,
                              RecipeClient(url=url, model=model),
                              self._recipe_counts, self.recipe_query.text().strip(),
                              top_k)

        def done(payload):
            self.recipe_view.setHtml(recipes_html(payload, self._recipe_counts))
            self.recipe_status.setText(
                f"Готово. Модель: {payload.get('model', model)}; "
                f"запросов: {len(payload.get('queries', []))}.")
            self.btn_find_recipe.setEnabled(True)

        def failed(message):
            self.recipe_status.setText(f"Ошибка поиска: {message}")
            self.btn_find_recipe.setEnabled(True)
            self._error(message)

        self._run(worker, done, failed)

    def _history_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        bar = QHBoxLayout()
        self.btn_refresh = QPushButton("Обновить")
        self.btn_export_csv = QPushButton("Экспорт CSV")
        self.btn_export_json = QPushButton("Экспорт JSON")
        self.btn_delete = QPushButton("Удалить")
        self.btn_history_card = QPushButton("Карточка КБЖУ")
        for b in (self.btn_refresh, self.btn_export_csv, self.btn_export_json,
                  self.btn_delete):
            bar.addWidget(b)
        bar.addStretch(1)
        bar.addWidget(self.btn_history_card)
        lay.addLayout(bar)

        self.history_table = QTableWidget(0, 5)
        self.history_table.setHorizontalHeaderLabels(
            ["id", "Дата", "Файл", "Модель", "Найдено"])
        self.history_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch)
        self.history_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setAlternatingRowColors(True)
        lay.addWidget(self.history_table, 2)

        bottom = QHBoxLayout()
        self.history_image = QLabel("Выберите сцену")
        self.history_image.setMinimumSize(420, 300)
        self.history_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.history_image.setFrameShape(QFrame.Shape.StyledPanel)
        self.history_image.setStyleSheet("background:#14161a; color:#8b93a1;")
        bottom.addWidget(self.history_image, 1)
        self.history_card = QTextBrowser()
        bottom.addWidget(self.history_card, 1)
        lay.addLayout(bottom, 3)

        self.btn_refresh.clicked.connect(self.refresh_history)
        self.btn_export_csv.clicked.connect(lambda: self.export_history("csv"))
        self.btn_export_json.clicked.connect(lambda: self.export_history("json"))
        self.btn_delete.clicked.connect(self.delete_scene)
        self.btn_history_card.clicked.connect(self.history_card_for_selection)
        self.history_table.itemSelectionChanged.connect(self.show_history_scene)
        self.refresh_history()
        return page

    # ---------- helpers ----------
    def _run(self, worker, done, failed=None):
        self._workers.append(worker)
        worker.done.connect(done)
        worker.failed.connect(failed or self._error)
        worker.finished.connect(lambda w=worker: self._workers.remove(w))
        worker.start()

    def _error(self, message):
        QMessageBox.critical(self, "Ошибка", message)
        self.statusBar().showMessage("Ошибка: " + message)

    def _ensure_pipeline(self):
        if self.pipeline is None:
            self.statusBar().showMessage("Загружаю модель…")
            QApplication.processEvents()
            self.pipeline = FruitPipeline()
        return self.pipeline

    def _show_pixmap(self, label, path, detections=None):
        pix = QPixmap(str(path))
        if pix.isNull():
            label.setText("Не удалось открыть изображение")
            return None
        shown = pix.scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                           Qt.TransformationMode.SmoothTransformation)
        if detections:
            painter = QPainter(shown)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            sx, sy = shown.width() / pix.width(), shown.height() / pix.height()
            for d in detections:
                x1, y1, x2, y2 = d["box"]
                color = QColor(config.COLORS.get(d["label"], "#ffffff"))
                painter.setPen(QPen(color, 3))
                painter.drawRect(int(x1 * sx), int(y1 * sy),
                                 int((x2 - x1) * sx), int((y2 - y1) * sy))
                painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
                text = f"{config.CLASS_RU.get(d['label'], d['label'])} {d['score']:.2f}"
                painter.fillRect(int(x1 * sx), max(0, int(y1 * sy) - 18),
                                 max(70, 8 * len(text)), 18, color)
                painter.setPen(QPen(QColor("#111111")))
                painter.drawText(int(x1 * sx) + 3, max(12, int(y1 * sy) - 5), text)
            painter.end()
        label.setPixmap(shown)
        return shown

    def _fill_table(self, table, detections):
        table.setRowCount(0)
        for d in detections:
            row = table.rowCount()
            table.insertRow(row)
            table.setItem(row, 0, QTableWidgetItem(
                config.CLASS_RU.get(d["label"], d["label"])))
            table.setItem(row, 1, QTableWidgetItem(f"{d['score']:.3f}"))
            for i, v in enumerate(d["box"], start=2):
                table.setItem(row, i, QTableWidgetItem(f"{v:.0f}"))

    # ---------- actions ----------
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть фото", str(config.ROOT), "Images (*.jpg *.jpeg *.png *.bmp *.webp)")
        if path:
            self._detect_path(path)

    def _detect_path(self, path):
        pipeline = self._ensure_pipeline()
        self.statusBar().showMessage(f"Детекция: {path}")
        self._run(DetectWorker(pipeline, path), self.show_result)

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            path = Path(urls[0].toLocalFile())
            if path.is_dir() or path.suffix.lower() in config.IMAGE_EXTENSIONS:
                event.acceptProposedAction()

    def dropEvent(self, event):
        path = Path(event.mimeData().urls()[0].toLocalFile())
        if path.is_dir():
            paths = collect_images(path)
            if paths:
                self._batch(paths, path / "fruit_results")
        elif path.suffix.lower() in config.IMAGE_EXTENSIONS:
            self._detect_path(path)

    def show_result(self, result):
        self.result = result
        if result.error:
            self._error(f"{result.path}: {result.error}")
            return
        self._pixmap = self._show_pixmap(self.image_label, result.path, result.detections)
        self._fill_table(self.table, result.detections)
        self.counts_label.setText(counts_html(result.counts))
        self._update_recipe_counts(result.counts)
        state = "пусто" if result.empty else f"{sum(result.counts.values())} объектов"
        self.statusBar().showMessage(
            f"{result.path.name}: {state}; conf={result.conf:.2f}; "
            f"pear={result.pear_threshold or 0:.2f}")

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка с фото", str(config.ROOT))
        if not folder:
            return
        paths = collect_images(folder)
        if not paths:
            self._error("В папке нет изображений.")
            return
        out_dir = Path(folder) / "fruit_results"
        self._batch(paths, out_dir)

    def open_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "CSV со списком фото",
                                             str(config.ROOT), "CSV (*.csv)")
        if not path:
            return
        paths = read_csv_paths(path)
        base = Path(path).parent
        paths = [p if p.is_absolute() else base / p for p in paths]
        paths = [p for p in paths if p.exists()]
        if not paths:
            self._error("В CSV не найдено существующих путей.")
            return
        self._batch(paths, Path(path).parent / "fruit_results")

    def _batch(self, paths, out_dir):
        pipeline = self._ensure_pipeline()
        worker = BatchWorker(pipeline, paths, out_dir)
        worker.progress.connect(lambda i, n, p: self.statusBar().showMessage(
            f"Обработано {i}/{n}: {Path(p).name}"))
        self._run(worker, self._batch_done)
        self.statusBar().showMessage(f"Batch: {len(paths)} изображений…")

    def _batch_done(self, results, det_path, sum_path):
        stats = summarize_counts(results)
        self._fill_table(self.table, [d for r in results for d in r.detections])
        self.counts_label.setText(
            f"Фото: {stats['images']}   пустых: {stats['empty']}   "
            f"ошибок: {stats['errors']}   " + counts_text(stats["fruits"]))
        QMessageBox.information(
            self, "Batch готов",
            f"Объекты: {det_path}\nСводка: {sum_path}\n\n"
            f"Фото: {stats['images']}, пустых: {stats['empty']}, ошибок: {stats['errors']}")
        self.statusBar().showMessage(f"Batch готов: {det_path}")

    def save_scene(self):
        if not self.result or self.result.error:
            self._error("Сначала выполните детекцию.")
            return
        try:
            thumb = thumbnail_bytes(self.result.path)
        except Exception:
            thumb = None
        scene_id = self.db.add_scene(
            self.result.path, self.result.model, self.result.conf,
            self.result.pear_threshold, self.result.counts, self.result.detections,
            thumb)
        self.refresh_history()
        self.statusBar().showMessage(f"Сцена #{scene_id} сохранена в историю.")
        QMessageBox.information(self, "Сохранено", f"Сцена #{scene_id} добавлена в историю.")

    def make_card(self):
        if not self.result or self.result.error:
            self._error("Сначала выполните детекцию.")
            return
        if self.result.empty:
            self.card_view.setHtml("<p>Фрукты не найдены — КБЖУ считать нечего.</p>")
            return
        self._start_card(self.result.counts, self.card_view)

    def _start_card(self, counts, view):
        key = ",".join(f"{k}:{counts.get(k, 0)}" for k in config.CLASSES if counts.get(k))
        cached = self.db.get_card(key)
        if cached:
            view.setHtml(card_html(cached, counts))
            return
        view.setHtml("<p>Считаю карточку локальной моделью…</p>")
        client = FruitCardClient()
        worker = CardWorker(client, counts)

        def done(payload):
            self.db.put_card(key, payload)
            view.setHtml(card_html(payload, counts))

        self._run(worker, done)

    # ---------- history ----------
    def refresh_history(self):
        rows = self.db.list_scenes()
        self.history_table.setRowCount(0)
        for r in rows:
            row = self.history_table.rowCount()
            self.history_table.insertRow(row)
            self.history_table.setItem(row, 0, QTableWidgetItem(str(r["id"])))
            self.history_table.setItem(row, 1, QTableWidgetItem(r["created_at"]))
            self.history_table.setItem(row, 2, QTableWidgetItem(r["image_name"]))
            self.history_table.setItem(row, 3, QTableWidgetItem(r["model"]))
            self.history_table.setItem(row, 4, QTableWidgetItem(counts_text(r["counts"])))
            self.history_table.item(row, 0).setData(Qt.ItemDataRole.UserRole, r["id"])

    def _selected_id(self):
        items = self.history_table.selectedItems()
        if not items:
            return None
        return self.history_table.item(items[0].row(), 0).data(Qt.ItemDataRole.UserRole)

    def show_history_scene(self):
        scene_id = self._selected_id()
        if scene_id is None:
            return
        scene = self.db.get_scene(scene_id)
        if not scene:
            return
        self._scene = scene
        path = Path(scene["image_path"])
        if path.exists():
            self._show_pixmap(self.history_image, path, scene["detections"])
        else:
            self.history_image.setText("Файл изображения не найден")
        self.history_card.setHtml(
            "<p><b>Сцена #%s</b> · %s</p><p>%s</p>" % (
                scene["id"], html.escape(scene["created_at"]),
                html.escape(counts_text(scene["counts"]))))

    def history_card_for_selection(self):
        scene = getattr(self, "_scene", None)
        if not scene:
            self._error("Выберите сцену в истории.")
            return
        self._start_card(scene["counts"], self.history_card)

    def export_history(self, fmt):
        path, _ = QFileDialog.getSaveFileName(
            self, f"Экспорт истории ({fmt})", str(config.ROOT / f"history.{fmt}"),
            "CSV (*.csv)" if fmt == "csv" else "JSON (*.json)")
        if not path:
            return
        self.db.export(path, fmt)
        self.statusBar().showMessage(f"История экспортирована: {path}")

    def delete_scene(self):
        scene_id = self._selected_id()
        if scene_id is None:
            self._error("Выберите сцену в истории.")
            return
        if QMessageBox.question(self, "Удалить", f"Удалить сцену #{scene_id}?") != \
                QMessageBox.StandardButton.Yes:
            return
        self.db.delete_scene(scene_id)
        self._scene = None
        self.history_image.setText("Выберите сцену")
        self.history_card.clear()
        self.refresh_history()


APP_STYLE = """
        QWidget { font-family: 'Segoe UI', Arial; font-size: 13px; color: #1f2937; }
        QWidget#Central { background: #f3f6fb; }
        QLabel#AppTitle { font-size: 23px; font-weight: 700; color: #0f172a; }
        QLabel#AppSubtitle { color: #64748b; font-size: 12px; padding-left: 8px;
                             padding-top: 8px; }
        QTabWidget::pane { border: 1px solid #dbe2ea; border-radius: 10px;
                           background: #ffffff; top: -1px; }
        QTabBar::tab { background: transparent; color: #64748b; padding: 8px 18px;
                       margin-right: 2px; border-radius: 8px; }
        QTabBar::tab:selected { background: #e0ecff; color: #1d4ed8; font-weight: 600; }
        QTabBar::tab:hover:!selected { background: #eef2f7; }
        QPushButton { padding: 7px 13px; border-radius: 8px; background: #2563eb;
                      color: white; border: none; font-weight: 600; }
        QPushButton:hover { background: #1d4ed8; }
        QPushButton:pressed { background: #1e40af; }
        QPushButton:disabled { background: #cbd5e1; color: #64748b; }
        QLineEdit, QComboBox, QSpinBox { background: white; border: 1px solid #cbd5e1;
                      border-radius: 7px; padding: 6px 9px; min-height: 20px; }
        QLineEdit:focus, QComboBox:focus, QSpinBox:focus { border-color: #2563eb; }
        QTableWidget { background: white; border: 1px solid #dbe2ea;
                       border-radius: 8px; gridline-color: #eef2f7;
                       alternate-background-color: #f8fafc; }
        QHeaderView::section { background: #f1f5f9; color: #334155; padding: 7px;
                       border: none; border-bottom: 1px solid #dbe2ea;
                       font-weight: 600; }
        QTextBrowser { background: white; border: 1px solid #dbe2ea;
                       border-radius: 8px; padding: 8px; }
        QSplitter::handle { background: #e2e8f0; width: 6px; }
        QStatusBar { background: #0f172a; color: #e2e8f0; }
"""


def apply_style(app):
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)


def main():
    app = QApplication(sys.argv)
    apply_style(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
