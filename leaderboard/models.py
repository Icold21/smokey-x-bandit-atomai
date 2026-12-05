"""Thin adapters around open detectors. Each model keeps its native preprocessing."""
from pathlib import Path

ALL = ["apple", "banana", "orange", "pear"]
COCO3 = ["apple", "banana", "orange"]

# COCO class names for closed-set models. Pear is intentionally absent: COCO
# has no pear class, so those models cannot detect it without fine-tuning.
# RF-DETR returns COCO category ids (apple=53); D-FINE returns contiguous
# indices (apple=47). The label maps below hide that difference.
# `commercial` records whether the weights/code can ship in a closed product.
# Ultralytics YOLO/YOLO-World are AGPL/GPL family, so they are benchmark-only and
# excluded from the shipping leaderboard. RF-DETR, D-FINE, Grounding DINO and
# OWLv2 are Apache 2.0.
MODELS = {
    "yolo11m": dict(kind="ultra", weights="yolo11m.pt", classes=COCO3, open_vocab=False,
                    commercial=False),
    "rfdetr-s": dict(kind="peace", weights="rfdetr-s-coco", classes=COCO3, open_vocab=False,
                     commercial=True,
                     label_map={52: "banana", 53: "apple", 55: "orange"}),
    "rfdetr-m": dict(kind="peace", weights="rfdetr-m-coco", classes=COCO3, open_vocab=False,
                     commercial=True,
                     label_map={52: "banana", 53: "apple", 55: "orange"}),
    "dfine-s": dict(kind="peace", weights="dfine-s-coco", classes=COCO3, open_vocab=False,
                    commercial=True,
                    label_map={46: "banana", 47: "apple", 49: "orange"}),
    "dfine-m": dict(kind="peace", weights="dfine-m-coco", classes=COCO3, open_vocab=False,
                    commercial=True,
                    label_map={46: "banana", 47: "apple", 49: "orange"}),
    "yoloworld-s": dict(kind="ultra", weights="yolov8s-worldv2.pt", classes=ALL, open_vocab=True,
                        commercial=False),
    "yoloworld-l": dict(kind="ultra", weights="yolov8l-worldv2.pt", classes=ALL, open_vocab=True,
                        commercial=False),
    # Four-class RF-DETR-M fine-tuned on the expanded internal train pool. The
    # checkpoint train order is the YOLO data.yaml order (apple, banana, orange,
    # pear), so labels map straight through. Resolved lazily in Peace.
    "rfdetr-m-ft": dict(kind="peace", weights="runs/rfdetr/fruit-rfdetr-m-v2",
                        classes=ALL, open_vocab=False, commercial=True,
                        label_map={0: "apple", 1: "banana", 2: "orange", 3: "pear"},
                        checkpoint="checkpoint_best_total.pth"),
    "rfdetr-m-bal2": dict(kind="peace", weights="runs/rfdetr/fruit-rfdetr-m-bal2",
                          classes=ALL, open_vocab=False, commercial=True,
                          label_map={0: "apple", 1: "banana", 2: "orange", 3: "pear"},
                          checkpoint="checkpoint_best_total.pth"),
    "rfdetr-m-bal3": dict(kind="peace", weights="runs/rfdetr/fruit-rfdetr-m-bal3",
                          classes=ALL, open_vocab=False, commercial=True,
                          label_map={0: "apple", 1: "banana", 2: "orange", 3: "pear"},
                          checkpoint="checkpoint_best_total.pth"),
    "grounding-dino-t": dict(kind="grounding", model="IDEA-Research/grounding-dino-tiny",
                             local="data/models/grounding-dino-tiny", classes=ALL, open_vocab=True,
                             commercial=True),
    "owlv2-b": dict(kind="owlv2", model="google/owlv2-base-patch16-ensemble", classes=ALL,
                    open_vocab=True, commercial=True),
}


class Ultra:
    def __init__(self, spec):
        from ultralytics import YOLO

        self.classes = spec["classes"]
        self.model = YOLO(spec["weights"])
        if spec.get("open_vocab"):
            self.model.set_classes(self.classes)

    def predict(self, path, conf=0.01):
        r = self.model.predict(str(path), conf=conf, imgsz=640, max_det=100, verbose=False)[0]
        names = r.names
        out = []
        for box, score, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                   r.boxes.cls.cpu().numpy()):
            name = str(names[int(cls)]).lower().strip()
            if name in self.classes:
                out.append(dict(box=[float(v) for v in box], score=float(score), label=name))
        return out


class GroundingDino:
    def __init__(self, spec):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.classes = spec["classes"]
        src = spec["model"]
        if spec.get("local"):
            local = Path(__file__).resolve().parents[1] / spec["local"]
            if (local / "config.json").exists():
                src = str(local)
        self.processor = AutoProcessor.from_pretrained(src)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(src).to(self.device).eval()
        self.text = ". ".join(self.classes) + "."

    def predict(self, path, conf=0.01):
        from PIL import Image

        im = Image.open(path).convert("RGB")
        inputs = self.processor(images=im, text=self.text, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=conf, text_threshold=0.25,
            target_sizes=[im.size[::-1]])[0]
        labels = res.get("text_labels", res.get("labels"))
        out = []
        for box, score, label in zip(res["boxes"], res["scores"], labels):
            name = str(label).lower().strip()
            name = next((c for c in self.classes if c in name), None)
            if name:
                out.append(dict(box=[float(v) for v in box], score=float(score), label=name))
        return out


class OwlV2:
    def __init__(self, spec):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.classes = spec["classes"]
        self.processor = Owlv2Processor.from_pretrained(spec["model"])
        self.model = Owlv2ForObjectDetection.from_pretrained(spec["model"]).to(self.device).eval()

    def predict(self, path, conf=0.01):
        from PIL import Image

        im = Image.open(path).convert("RGB")
        inputs = self.processor(text=[self.classes], images=im, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        res = self.processor.post_process_object_detection(
            outputs, threshold=conf, target_sizes=self.torch.tensor([im.size[::-1]], device=self.device))[0]
        out = []
        for box, score, label in zip(res["boxes"], res["scores"], res["labels"]):
            out.append(dict(box=[float(v) for v in box], score=float(score),
                            label=self.classes[int(label)]))
        return out


class Peace:
    """Unified wrapper around D-FINE and RF-DETR (Apache 2.0)."""

    def __init__(self, spec):
        import torch
        from peaceofcake import DFINE, RFDETR

        self.torch = torch
        self.classes = spec["classes"]
        self.label_map = {int(k): v for k, v in spec.get("label_map", {}).items()}
        weights = spec["weights"]
        root = Path(__file__).resolve().parents[1]
        if spec.get("checkpoint"):
            candidates = []
            for name in (spec["checkpoint"], "checkpoint_best_ema.pth"):
                candidates = sorted((root / weights).rglob(name),
                                    key=lambda p: p.stat().st_mtime, reverse=True)
                if candidates:
                    break
            if not candidates:
                raise FileNotFoundError(f"no {spec['checkpoint']} under {weights}")
            weights = str(candidates[0])
        cls = RFDETR if ("rfdetr" in weights or "rfdetr" in spec["weights"]) else DFINE
        self.model = cls(weights)

    def predict(self, path, conf=0.01):
        device = "cuda" if self.torch.cuda.is_available() else "cpu"
        r = self.model.predict(str(path), conf=conf, device=device)[0]
        out = []
        for box, score, label in zip(r.boxes, r.scores, r.labels):
            name = self.label_map.get(int(label))
            if name in self.classes:
                out.append(dict(box=[float(v) for v in box], score=float(score), label=name))
        return out


def build(name):
    spec = MODELS[name]
    if spec["kind"] == "ultra":
        return Ultra(spec)
    if spec["kind"] == "peace":
        return Peace(spec)
    if spec["kind"] == "grounding":
        return GroundingDino(spec)
    if spec["kind"] == "owlv2":
        return OwlV2(spec)
    raise ValueError(f"unknown model kind: {spec['kind']}")
