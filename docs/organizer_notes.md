# Organiser clarifications and open questions

Notes from the hackathon chat (2026-12-04), kept so the wording in the repository
and the presentation stays accurate.

## Data ownership and copyright

Organiser position:

- state exactly where the data came from and what is ours;
- do not call public images "our data";
- if the images are public but the annotation was made by the team, say exactly
  that.

Current status of this repository:

- **No benchmark image or annotation is ours.** All images and boxes come from the
  public datasets listed in `docs/data_provenance.md`.
- Our contribution is selection, label remapping, duplicate removal, split
  construction, hard/empty views and evaluation code, not the photos or the original
  boxes.
- The `own` source is reserved for the team's 200 photos and is currently empty.
  When it is filled, images and annotations made by the team will be marked as
  `own` and described separately. Public photos will never be moved into `own`.

## Local detection vs external service

Organiser rule: do not replace local detection with an external closed service.

Current design: the PyQt app runs the detector locally on the user's machine. There
is no external detection API in the product path. The optional LLM recipe card
receives structured detections (class names and counts), not images, and is not part
of batch mode.

Open question: the organisers have not yet answered whether a self-hosted VM is
acceptable instead of on-device inference. Until they do, assume the strict reading:
detection must run locally, and a closed external detector is not allowed. A model
served from our own VM can be discussed only after a written answer.

## Wording to use in the presentation

- "Public dataset X, licence Y; we remapped its labels to the four task classes."
- "Public images from X; the original annotation comes from X."
- "Own photos and own annotation" only for files under `data/raw/own` that the team
  actually captured and labelled.
- "Our benchmark" means the protocol and the split we built, not ownership of the
  images.
