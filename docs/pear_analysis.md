# Pear analysis

The pear slice looks like a data bug in the leaderboard: AP50 is below 0.01 for every
zero-shot model, while the QA grids show clean boxes. This note checks the data and
separates the two failure modes. The four-class fine-tune later reaches pear AP50
**0.941**, but that number is narrow-domain; the source breakdown below explains why.

## The labels are fine

The pear640 test slice has 36 images and 1044 boxes. The median box short side is
59 px, so the objects are not all tiny. The build converts the YOLO `(cx, cy, w, h)`
labels to COCO `(x, y, w, h)` in `from_pear640`; the QA grid draws those boxes
directly on the images and they sit on the fruit.

So the near-zero pear AP is not caused by wrong coordinates or a lost category id.

## The boxes are mostly found; the class is wrong

Class-agnostic matching at IoU 0.50 on the 36 pear images:

| Model | Pear GT covered by any class | Pear GT covered as pear | Pear boxes on pear images | Pear boxes on non-pear images |
| --- | ---: | ---: | ---: | ---: |
| YOLO-World-L | 919 / 1044 (88.0%) | 51 / 1044 (4.9%) | 22 | 321 |
| Grounding DINO-T | 820 / 1044 (78.5%) | 7 / 1044 (0.7%) | 3 | 139 |

Both models localise most pears, but call them apples. YOLO-World has a mean max
apple score of 0.216 on pear images; Grounding DINO has 0.382. The pear prompt is
almost silent on pear images (14/36 images for YOLO-World, 3/36 for Grounding DINO)
and noisy elsewhere: most pear boxes are emitted on non-pear scenes. That double
failure — low pear recall on pear images plus pear false positives on other images —
is what collapses AP50.

An overlay of one pear640 test image confirms it visually: green GT boxes sit on
pears, blue YOLO-World boxes sit on the same fruit but are labelled apple, and
there are almost no pear detections.

![Green is GT pear, blue is predicted apple, red is predicted pear](pear_overlay.jpg)

## Prompt variants on pear images

AP50 below is computed only on the 36 pear images, so it measures pear recall and
box quality without the off-image false positives. It is optimistic relative to the
full test, but it shows the prompt sensitivity.

| Model | Prompt | Pear AP50 | Pear boxes |
| --- | --- | ---: | ---: |
| Grounding DINO-T | `apple. banana. orange. pear.` | 0.159 | 281 |
| Grounding DINO-T | `pear.` | 0.183 | 351 |
| Grounding DINO-T | `pear fruit.` | 0.187 | 433 |
| Grounding DINO-T | `green pear.` | 0.178 | 316 |
| Grounding DINO-T | `pear on tree.` | 0.194 | 401 |
| Grounding DINO-T | `pear tree fruit.` | 0.163 | 364 |
| Grounding DINO-T | `a pear.` | **0.221** | 380 |
| YOLO-World-L | `pear` | 0.121 | 151 |
| YOLO-World-L | `pear fruit` | **0.174** | 312 |
| YOLO-World-L | `green pear` | 0.025 | 32 |
| YOLO-World-L | `pear on tree` | 0.090 | 145 |

Prompt engineering helps on pear-only images, but even the best variant is far from
usable. The full test also has the off-image false positives, so a prompt change is
not automatically a win:

| Model | Prompt | 3-class mAP50 | 4-class mAP50 | Pear AP50 |
| --- | --- | ---: | ---: | ---: |
| Grounding DINO-T | current `apple. banana. orange. pear.` | 0.518 | 0.389 | 0.0007 |
| Grounding DINO-T | `apple. banana. orange. a pear.` | 0.463 | 0.354 | 0.026 |
| YOLO-World-L | current `pear` | 0.453 | 0.342 | 0.009 |
| YOLO-World-L | `pear fruit` | 0.471 | 0.353 | 0.000 |

The Grounding DINO prompt raises pear AP by ~37x but costs about 0.055 three-class
mAP. YOLO-World's prompt does not improve pear AP at all. A prompt-only fix is not
enough; the class decision has to be improved without sacrificing the other classes.

## Why the fine-tune reaches 0.94

The fine-tune has a pear head and was trained on a deliberately pear-heavy pool.
Its training boxes are 14,584 pear out of 24,761 (58.9%), against 4,409 orange,
3,728 apple and 2,040 banana. The pear test boxes come from only two sources, both
present in training:

| Source | Pear boxes | Pear AP50 | Source note |
| --- | ---: | ---: | --- |
| gtekx9 | 751 | 0.977 | orchard/tabletop scenes |
| pear640 | 452 | 0.936 | capture-group split, same style |
| lvis_fruits | 5 | 0.002 | the only "pear in the wild" sample |

gtekx9 is a clean, in-distribution source in general: its apple AP50 is 0.892 as
well. So the 0.941 is not a pear-only trick, but it is also not evidence of pear
detection in arbitrary contexts. The five LVIS pear boxes remain essentially
unsolved, and there is no large, diverse pear test set to challenge the head.

The low orange score has the opposite cause: orange is the smallest-object class
(46% of boxes under 2% of the image), spread over five sources, and it receives
4,409 training boxes instead of 14,584.

## What this means

This is not a pear640 annotation bug and not a category-id bug. It is a domain and
class-head failure:

- orchard pears are green, small and partly hidden by leaves;
- the models' "apple" head is confident on them;
- the "pear" prompt fires rarely on the right image and too often on the wrong one.

## Fix options, cheapest first

1. **Crop verifier.** Use the existing boxes (78-88% of pears are already covered
   class-agnostically), crop each box, and classify the crop as apple/banana/orange/
   pear/other with a small classifier or CLIP. This directly targets the failure:
   the box is right, the class is wrong. It also gives a natural "other fruit" class
   for empty-scene control.
2. **Pear-only detector or head.** Fine-tune a pear head on pear640 + the team's own
   pear photos. Keep the closed-set model for the other three classes.
3. **Prompt + calibration.** Use `a pear.` for Grounding DINO or `pear fruit` for
   YOLO-World, then fit a pear-specific score calibration/veto on `dev`. Cheap, but
   the prompt table suggests it will not be enough alone.
4. **Class-specific threshold.** Raise the pear threshold to suppress off-image FPs.
   This trades recall for precision and does not fix apple confusion; use only as a
   temporary guard.

Do not re-annotate pear640: the labels are correct. The next experiment should be
the crop verifier, because it reuses the boxes the detectors already find.

## Reproduce

```bash
python leaderboard/run.py --models yoloworld-l,grounding-dino-t
python leaderboard/pear_analysis.py
```

The numbers above come from the cached predictions in `results/preds/` and the
frozen `data/fruitbench/annotations/test.json`.
