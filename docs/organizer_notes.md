# Organiser clarifications and open questions

Notes from the hackathon chat (2026-12-04), kept so the wording in the repository
and the presentation stays accurate.

## Data ownership and the 200-photo requirement

Question from the chat:

> Под собственной съёмкой в условиях подразумеваются публично опубликованные фото
> или мы обязаны лично делать эти фото?

Denis Levshin / organisers:

> оба варианта уместны
>
> скорее даже ценность имеет разнообразие, свои или чужие но размеченные
>
> Да, нужно указывать где именно и что ВАШЕ. Авторское право. Изображение не ваше,
> а разметка чья? Если датасет публичный и все так и указываете
>
> Нельзя говорить, что это ваши данные, если это не так

So the 200-photo set may be personally captured **or** public photos, as long as
the source and licence are stated and the team does not claim the images as its
own. The value is diversity, not personal capture. The task page still asks for the
200-photo split and at least one training/fine-tuning run; the source of the photos
is the part that is flexible.

Current status of this repository:

- **No benchmark image or annotation is ours.** All images and boxes come from the
  public datasets listed in `docs/data_provenance.md`.
- Our contribution is selection, label remapping, duplicate removal, split
  construction, hard/empty views and evaluation code, not the photos or the original
  boxes.
- The `own` source is reserved for genuinely team-captured photos and is currently
  empty. Public photos are never moved into `own`; they stay under their source
  names with attribution.
- A 200-photo submission set can be assembled from the public sources with a
  160/40 split and source links. The still-open task requirement is the training run
  on that set, not the physical camera.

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
