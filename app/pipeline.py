"""Local four-class detection pipeline used by the PyQt app.

The detector is the same adapter as the benchmark (`leaderboard.models`), so the
app does not duplicate preprocessing. Apple/pear boxes are optionally re-labelled
by the crop classifier trained in `leaderboard/pear_classifier.py`.
"""
import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from app import config


@dataclass
class Detection:
    label: str
    score: float
    box: list  # x1, y1, x2, y2 in original pixels

    def as_dict(self):
        return {"label": self.label, "score": round(float(self.score), 5),
                "box": [round(float(v), 2) for v in self.box]}


@dataclass
class SceneResult:
    path: Path
    detections: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    model: str = ""
    conf: float = 0.0
    pear_threshold: float | None = None
    error: str | None = None

    @property
    def empty(self):
        return not any(self.counts.values())


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(detections, thr=0.5):
    keep = []
    for d in sorted(detections, key=lambda q: q.score, reverse=True):
        if any(d.label == k.label and _iou(d.box, k.box) >= thr for k in keep):
            continue
        keep.append(d)
    return keep


def load_thresholds(model_key):
    conf, pear_thr = 0.40, 0.65
    base = config.ROOT / "results" / f"{model_key}.json"
    if base.exists():
        conf = float(json.load(open(base))["row"].get("conf") or conf)
    pear = config.ROOT / "results" / f"{model_key}+pearfix-emb.json"
    if pear.exists():
        pear_thr = float(json.load(open(pear))["row"].get("pear_threshold") or pear_thr)
    return conf, pear_thr


class PearFix:
    """Re-label existing apple/pear boxes with the frozen-embedding classifier."""

    def __init__(self):
        import joblib
        from leaderboard.pear_classifier import CROPS, _classify_crops, square_crop

        self._square_crop = square_crop
        self._classify = _classify_crops
        # Ship a small copy so the app does not need the generated crop cache.
        bundled = config.ROOT / "app" / "assets" / "pearfix_emb.joblib"
        source = bundled if bundled.exists() else CROPS / "clf_emb.joblib"
        self.clf = joblib.load(source)
        self.tmp = CROPS / "app_tmp"
        self.tmp.mkdir(parents=True, exist_ok=True)

    def apply(self, image_path, detections, threshold):
        targets = [i for i, d in enumerate(detections) if d.label in ("apple", "pear")]
        if not targets:
            return detections
        paths = []
        with Image.open(image_path) as im:
            im = im.convert("RGB")
            for i in targets:
                d = detections[i]
                x1, y1, x2, y2 = d.box
                crop = self._square_crop(im, [x1, y1, x2 - x1, y2 - y1], 1.35)
                if crop is None:
                    continue
                out = self.tmp / f"{Path(image_path).stem}_{i}.jpg"
                crop.save(out, quality=88)
                paths.append(out)
        if not paths:
            return detections
        probs = self._classify(paths, "emb", self.clf)
        for d, p in zip([detections[i] for i in targets], probs):
            d.label = "pear" if p >= threshold else "apple"
        return detections


class FruitPipeline:
    def __init__(self, model_key=None, detector=None, pearfix=None, conf=None,
                 pear_threshold=None):
        self.model_key = model_key or config.MODEL_KEY
        self._detector = detector
        self._pearfix = None
        self._pearfix_enabled = config.PEARFIX if pearfix is None else pearfix
        if conf is None or pear_threshold is None:
            default_conf, default_pear = load_thresholds(self.model_key)
            conf = default_conf if conf is None else conf
            pear_threshold = default_pear if pear_threshold is None else pear_threshold
        self.conf = float(conf)
        self.pear_threshold = float(pear_threshold)

    def _ensure(self):
        if self._detector is None:
            from leaderboard.models import build

            self._detector = build(self.model_key)
        if self._pearfix_enabled and self._pearfix is None:
            self._pearfix = PearFix()

    def detect(self, path):
        path = Path(path)
        try:
            self._ensure()
            with Image.open(path) as im:
                width, height = im.size
            raw = self._detector.predict(str(path), conf=0.01)
            dets = []
            for b in raw:
                x1, y1, x2, y2 = [float(v) for v in b["box"]]
                x1, x2 = max(0.0, x1), min(float(width), x2)
                y1, y2 = max(0.0, y1), min(float(height), y2)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                dets.append(Detection(str(b["label"]), float(b["score"]),
                                      [x1, y1, x2, y2]))
            dets = nms(dets)
            dets = [d for d in dets if d.score >= self.conf]
            if self._pearfix_enabled and dets:
                dets = self._pearfix.apply(path, dets, self.pear_threshold)
            counts = {c: 0 for c in config.CLASSES}
            for d in dets:
                counts[d.label] = counts.get(d.label, 0) + 1
            return SceneResult(path=path, detections=[d.as_dict() for d in dets],
                               counts=counts, model=self.model_key, conf=self.conf,
                               pear_threshold=self.pear_threshold if self._pearfix_enabled else None)
        except Exception as exc:  # one bad file must not kill a batch
            return SceneResult(path=path, counts={c: 0 for c in config.CLASSES},
                               model=self.model_key, conf=self.conf,
                               pear_threshold=self.pear_threshold,
                               error=f"{type(exc).__name__}: {exc}")

    def detect_many(self, paths, progress=None):
        results = []
        for i, path in enumerate(paths, 1):
            results.append(self.detect(path))
            if progress:
                progress(i, len(paths), path)
        return results


def collect_images(path):
    path = Path(path)
    if path.is_file() and path.suffix.lower() in config.IMAGE_EXTENSIONS:
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("*")
                      if p.suffix.lower() in config.IMAGE_EXTENSIONS)
    return []


def read_csv_paths(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if not row:
                continue
            value = row[0].strip()
            if value and value.lower() not in {"image", "path", "file", "filename"}:
                rows.append(Path(value))
    return rows


def write_batch_csv(results, out_dir, prefix="detections"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    det_path = out_dir / f"{prefix}.csv"
    sum_path = out_dir / f"{prefix}_summary.csv"
    with open(det_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["image", "class", "score", "x1", "y1", "x2", "y2", "error"])
        for r in results:
            for d in r.detections:
                w.writerow([str(r.path), d["label"], f"{d['score']:.4f}",
                            *[f"{v:.1f}" for v in d["box"]], r.error or ""])
            if not r.detections:
                w.writerow([str(r.path), "", "", "", "", "", "", r.error or ""])
    with open(sum_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["image", "apple", "banana", "orange", "pear", "empty", "error"])
        for r in results:
            w.writerow([str(r.path), r.counts.get("apple", 0), r.counts.get("banana", 0),
                        r.counts.get("orange", 0), r.counts.get("pear", 0),
                        int(r.empty), r.error or ""])
    return det_path, sum_path


def thumbnail_bytes(path, size=640):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
        return buf.getvalue()


def summarize_counts(results):
    total = {c: 0 for c in config.CLASSES}
    for r in results:
        for c in total:
            total[c] += r.counts.get(c, 0)
    empty = sum(1 for r in results if r.empty and not r.error)
    errors = sum(1 for r in results if r.error)
    return {"images": len(results), "fruits": total, "empty": empty, "errors": errors}
