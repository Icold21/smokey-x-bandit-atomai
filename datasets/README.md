# Dataset pipeline

`download.py` fetches the public sources. `build.py` converts them to one COCO-style
benchmark. `qa.py` makes the contact sheets used in the notebook.

Output:

```
data/fruitbench/
  images/<source>/...
  annotations/train.json
  annotations/val.json
  annotations/test.json
  annotations/stats.json
  manifest.csv
```

Category ids are fixed: 0 apple, 1 banana, 2 orange, 3 pear. Do not reorder them
between training and evaluation.

Splits:

- `train` and `val` are for fine-tuning. `val` is a random slice of the training
  sources, except pear640 where whole capture groups are held out.
- `test` is frozen. It combines the official mbkinaci test split, target-only
  gtekx9 validation/test images, and a small pear640 capture-group slice.
- Test images that are near-duplicates of train/val are removed with a 256-bit
  dHash. This is intentionally conservative: product photos on white backgrounds
  can look similar without being copies, so the threshold is low.

gtekx9 has eleven classes. Only images whose labels are a subset of `apple`/`pear`
are used. This avoids treating tangerines as oranges and keeps the benchmark
focused on the four hackathon classes. The rest of gtekx9 can be added later as
extra training data if it does not hurt the main classes.

Adding the team's own photos:

```
data/raw/own/images/*.jpg
data/raw/own/labels/*.txt   # YOLO, class ids 0..3
```

`build.py` picks them up as `train` automatically. Keep a note in the top-level
README about which images are ours and which came from public datasets.

Licences and attribution are stored in the `info.sources` field of every
annotation file and repeated in the top-level README.
