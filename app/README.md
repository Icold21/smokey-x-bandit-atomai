# PyQt app (next stage)

The final interface is a desktop PyQt app, not a notebook.

Planned flow:

- open one image and see boxes, labels, confidence and per-class counts immediately;
- open a folder or a CSV with image paths, run the same detector in batch, and write
  a CSV with one row per detected object plus a per-image summary;
- save a scene (image path, timestamp, model, threshold, detections) to SQLite;
- reopen history after restart and export a selected scene or the whole history to
  CSV/JSON;
- keep model and threshold in a small config so the fine-tuned checkpoint can replace
  a zero-shot model without code changes.

The detector interface is the same as in `leaderboard/models.py`: `predict(path, conf)`
returns boxes, scores and labels in original image coordinates. The app should not
care whether the backend is Ultralytics, Transformers or a future fine-tuned model.
