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
| gtekx9-negative | public dataset | no target annotation | MIT | selected scenes with no apple/pear as hard negatives |
| COCO val2017 (optional) | public dataset | COCO JSON from the dataset | CC BY 4.0 annotations | kept apple/banana/orange boxes; not used in the current numbers |

We did not draw new boxes for any public image, and we did not re-annotate public
images. The remapping is deterministic and documented in `datasets/build.py`.

## Own photos

The hackathon requires 200 own photos: 160 train and 40 test, with at least 50
instances per class and 10 empty scenes. They are not collected yet. The reserved
location is:

```
data/raw/own/images/*.jpg
data/raw/own/labels/*.txt
```

When the team captures and labels them, they will be marked with source `own` in the
manifest and described separately in the README. Only those files may be called
"our photos" and "our annotation". Public images must not be copied into `own`.

## Licence notes

- CC0 sources can be reused without attribution, but we still list them.
- MIT, Apache 2.0 and CC BY 4.0 sources require attribution and licence notice; the
  source table above and the annotation `info.sources` field carry it.
- The benchmark is an internal evaluation artifact. Redistribution of images must
  follow each source licence; the repository does not commit the raw images.
