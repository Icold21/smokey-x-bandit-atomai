# Per-class thresholds and PR curves

The leaderboard uses one global confidence threshold per model. A natural upgrade is
one threshold per class: pear recall is low, apple precision is high, and orange has
a different error profile. This note checks whether that actually helps.

Method: precision-recall at IoU 0.50, threshold-free on the frozen holdout; the best
per-class F1 threshold is chosen on `val_tune` and then applied once to `test`.
`mAP50` is threshold-free and does not change.

## RF-DETR-M (the fine-tuning base)

| Class | AP50 | Val best F1 | Threshold | Test P | Test R | Test F1 | Global-threshold F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| apple | 0.531 | 0.473 | 0.58 | 0.491 | 0.513 | 0.502 | 0.499 |
| banana | 0.619 | 0.456 | 0.43 | 0.593 | 0.595 | 0.594 | 0.599 |
| orange | 0.433 | 0.428 | 0.36 | 0.347 | 0.627 | 0.447 | 0.453 |
| pear | 0.000 | 0.000 | — | 0.000 | 0.000 | 0.000 | 0.000 |
| **macro F1** | | | | | | **0.386** | **0.388** |

## RF-DETR-M + pearfix-emb

| Class | AP50 | Val best F1 | Threshold | Test P | Test R | Test F1 | Global-threshold F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| apple | 0.615 | 0.497 | 0.52 | 0.595 | 0.583 | 0.589 | 0.595 |
| banana | 0.619 | 0.456 | 0.43 | 0.593 | 0.595 | 0.594 | 0.599 |
| orange | 0.433 | 0.428 | 0.36 | 0.347 | 0.627 | 0.447 | 0.453 |
| pear | 0.330 | 0.458 | 0.44 | 0.833 | 0.367 | 0.509 | 0.511 |
| **macro F1** | | | | | | **0.535** | **0.539** |

## Reading the curves

![RF-DETR-M PR curves](../results/pr_rfdetr-m.png)

- **Banana** is the strongest class: precision stays above 0.9 until recall ~0.4.
- **Apple** degrades smoothly; there is no single threshold that buys much.
- **Orange** has a sharp precision cliff at recall ~0.2: the model fires on other
  orange-like objects. A threshold cannot fix that ranking.
- **Pear** is empty for the base model. After pearfix it gets AP50 0.330, but the
  curve is short and precision-heavy: recall is still detector-limited.

![RF-DETR-M + pearfix PR curves](../results/pr_rfdetr-m_pearfix-emb.png)

## Conclusion

Per-class thresholds change macro F1 by **-0.002** for both zero-shot models: the
global threshold is already close to each class optimum. The real lever is better
**ranking** of boxes, not a different cut-off. The five-class box verifier
(apple / banana / orange / pear / other) was built and evaluated the same way;
it improves pear AP slightly but loses mAP overall, so it is not the shipping
path.

## Update: four-class fine-tune

The ranking lever was the fine-tune. On `rfdetr-m-ft`, per-class thresholds
(apple 0.47, banana 0.39, orange 0.33, pear 0.54) lift macro F1_4 from 0.645 to
**0.657** and orange F1 from 0.416 to 0.445, with pear F1 0.877 → 0.895. This is
the one setting where per-class cuts help, because the four-class head is much
better calibrated per class than the two-stage pipeline. The leaderboard still
reports one global threshold so models stay comparable; the app can opt into the
per-class table.

## Reproduce

```bash
python leaderboard/per_class_pr.py --model rfdetr-m
python leaderboard/per_class_pr.py --model rfdetr-m+pearfix-emb
```

The script writes `results/pr_<model>.csv`, `results/pr_<model>.png` and
`results/per_class_thresholds_<model>.json`.
