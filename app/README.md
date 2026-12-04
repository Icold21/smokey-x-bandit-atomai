# PyQt app (next stage)

The final interface is a desktop PyQt app, not a notebook. There are two modes.

Single request:

- open one image and see boxes, labels, confidence and per-class counts immediately;
- optionally send the detected fruits plus a short user request to an LLM and show a
  suggested recipe or serving idea;
- save the scene (image path, timestamp, model, threshold, detections, optional text)
  to SQLite;
- reopen history after restart and export a selected scene or the whole history to
  CSV/JSON.

Batch mode stays pure detection:

- open a folder or a CSV with image paths;
- run the same detector in batch;
- write a CSV with one row per detected object plus a per-image summary;
- no LLM in this path, so the batch result is only the detection task.

The detector interface is the same as in `leaderboard/models.py`: `predict(path, conf)`
returns boxes, scores and labels in original image coordinates. The app should not
care whether the backend is Ultralytics, Transformers or a future fine-tuned model.

The LLM part is a sketch. It should consume structured detections and free text, not
raw pixels, and it must not block the detection loop.

Detection runs locally. The organisers explicitly forbid replacing local detection
with an external closed service. Whether a self-hosted VM is acceptable instead of
on-device inference is still an open question (see `docs/organizer_notes.md`);
until it is answered, the safe design is local inference with no external detector
API.

