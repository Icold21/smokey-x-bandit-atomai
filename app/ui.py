"""PyQt6 desktop UI for the local fruit detector."""
import html
import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
    QMainWindow, QMessageBox, QPushButton, QSplitter, QTabWidget, QTableWidget,
    QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget,
)

from app import config
from app.db import HistoryDB
from app.llm import FruitCardClient
from app.pipeline import (
    FruitPipeline, collect_images, read_csv_paths, summarize_counts,
    thumbnail_bytes, write_batch_csv,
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


def counts_text(counts):
    parts = [f"{config.CLASS_RU[c]}: {counts.get(c, 0)}" for c in config.CLASSES]
    return "   ".join(parts)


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
    return (f"<p><b>Найдено:</b> {html.escape(counts_text(counts))}</p>{table}"
            f"<p><b>Идея подачи:</b> {html.escape(str(payload.get('serving_idea', '')))}</p>"
            f"<p><i>{html.escape(str(payload.get('note', 'Значения приблизительные.')))}</i></p>")


class MainWindow(QMainWindow):
    def __init__(self, db_path=None):
        super().__init__()
        self.setWindowTitle("Fruit detector — локальный детектор фруктов")
        self.resize(1180, 760)
        self.db = HistoryDB(db_path or config.DB_PATH)
        self.pipeline = None
        self.result = None
        self._workers = []
        self._pixmap = None
        self._scene = None
        self.setAcceptDrops(True)
        self._build()

    # ---------- layout ----------
    def _build(self):
        tabs = QTabWidget()
        tabs.addTab(self._detect_tab(), "Детекция")
        tabs.addTab(self._history_tab(), "История")
        self.tabs = tabs
        self.setCentralWidget(tabs)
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
        for b in (self.btn_image, self.btn_folder, self.btn_csv):
            bar.addWidget(b)
        bar.addStretch(1)
        bar.addWidget(self.btn_save)
        bar.addWidget(self.btn_card)
        root.addLayout(bar)

        self.image_label = QLabel("Откройте изображение")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(680, 470)
        self.image_label.setFrameShape(QFrame.Shape.StyledPanel)
        self.image_label.setStyleSheet("background:#14161a; color:#8b93a1;")
        root.addWidget(self.image_label, 1)

        self.counts_label = QLabel(counts_text({}))
        self.counts_label.setStyleSheet("font-size:15px; font-weight:600; padding:4px;")
        root.addWidget(self.counts_label)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Класс", "Уверенность", "x1", "y1", "x2", "y2"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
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
        return wrapper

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
        self.counts_label.setText(counts_text(result.counts))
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


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget { font-family: 'Segoe UI', Arial; font-size: 13px; }
        QPushButton { padding: 6px 12px; border-radius: 6px; background: #2b6cb0;
                      color: white; border: none; }
        QPushButton:hover { background: #2c5282; }
        QPushButton:disabled { background: #718096; }
        QTableWidget { gridline-color: #cbd5e0; }
        QHeaderView::section { background: #edf2f7; padding: 4px; border: none; }
    """)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
