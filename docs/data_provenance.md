# Data provenance

This file exists because the organisers require clear attribution: do not present
public images or public annotations as the team's own work.

## Current benchmark

**None of the images or boxes in the current benchmark are ours.** Every source is
public. The team's contribution is the protocol: selection, label remapping,
duplicate removal, split construction, hard/empty views and the evaluation code.

| Source | Images | Original annotation | Licence | What we changed |
| --- | --- | --- | --- | --- |
| mbkinaci / Fruit Images for Object Detection | public dataset | Pascal VOC XML from the dataset | CC0 | kept apple/banana/orange; used the official train/test folders |
| gtekx9 / Fruit Object Detection | public dataset | COCO JSON from the dataset | MIT | kept images whose labels are a subset of apple/pear; remapped to task ids |
| pear640 | public dataset | YOLO txt from the dataset | CC BY 4.0 | remapped pear to id 3; split by capture group |
| itsmeaman03 / Fruit Detection YOLO | public dataset | YOLO txt from the dataset | Apache 2.0 | kept images whose labels are a subset of apple/banana/orange; remapped ids |
| afsananadia / Fruits Images Dataset | public dataset | YOLO txt from the dataset | CC0 | used the file name as the class; remapped target fruits; other fruits are negatives |
| lakshaytyagi01 / Fruit Detection Dataset | public dataset | YOLOv8 txt from the dataset | CC0 | kept target-only images; other-fruit images are negatives; dropped mixed target/other |
| henningheyen / LVIS Fruits and Vegetables | public dataset (LVIS/COCO images) | YOLO txt from the dataset | MIT annotations; LVIS images CC BY 4.0 | kept target-only images; other-fruit images are negatives; dropped mixed target/other |
| gtekx9-negative | public dataset | no target annotation | MIT | selected scenes with no apple/pear as hard negatives |
| COCO val2017 (optional) | public dataset | COCO JSON from the dataset | CC BY 4.0 annotations | kept apple/banana/orange boxes; not used in the current numbers |

We did not draw new boxes for any public image, and we did not re-annotate public
images. The remapping is deterministic and documented in `datasets/build.py`.

## The 200-photo submission set

The hackathon requires a **200-photo set**:

- at least 160 with target objects and 40 without target objects;
- at least 60 annotated instances of each main class across the set;
- training part: at least 150 frames, including 30 empty, with at least 40
  instances per class;
- validation part: at least 50 frames, including 10 empty, with at least 15
  instances per class;
- related bursts, duplicates and augmented copies stay in one split;
- validation images are never used to update weights;
- at least one training/fine-tuning run on the training part, with saved weights,
  config and log.

The organisers clarified that the photos may be **personally captured or public**,
as long as the source and licence are stated and the team does not call public
images its own. So public photos are enough for this set; personal capture is
optional.

`datasets/build_submission.py` builds the set from the internal `train` pool:
150 train (30 empty) and 50 val (10 empty) images, 530 boxes in total, all eight
public sources represented, groups disjoint. Each row of
`data/submission/manifest.csv` carries the source and licence. The internal
`val`/`dev`/`test` images are not used, so the fine-tuned model does not see the
benchmark's tuning or test data.

The reserved location for genuinely captured photos is:

```
data/raw/own/images/*.jpg
data/raw/own/labels/*.txt
```

If the team captures and labels any photos, they will be marked with source `own`
in the manifest and described separately in the README. Only those files may be
called "our photos" and "our annotation". Public images must not be copied into
`own`; they are used under their original source with attribution.

## Licence notes

- CC0 sources can be reused without attribution, but we still list them.
- MIT, Apache 2.0 and CC BY 4.0 sources require attribution and licence notice; the
  source table above and the annotation `info.sources` field carry it.
- The benchmark is an internal evaluation artifact. Redistribution of images must
  follow each source licence; the repository does not commit the raw images.
