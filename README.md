# Hierarchical transfer learning for open-set image classification

This repository contains the COMS 4776 project handout, team proposal, and
preliminary data splitting and evaluation code. The code uses Python 3.10+
and the standard library.

## Generate splits

The provisional input layout is `data/<bird|dog|reptile>/<subclass>/<image>`.
Use the actual dataset directory as the first argument.

```sh
python3 data_eval.py split data outputs/main
python3 data_eval.py split data outputs/coarse-bird --hold-out-superclass bird
```

The main split reserves separate subclasses for calibration and validation
within each superclass. For subclasses retained for training, it reserves
images for calibration and validation where counts permit. The split writes
`splits.csv` and `labels.json`. IDs are relative to the image root. The label
order is local and should be mapped to the official order for submission.

A coarse holdout run also divides images from the selected superclass between
calibration and validation. Both partitions include images from that same
held-out superclass, so the result measures generalization to new images
from the coarse category used in calibration.

## Score predictions

Write JSON Lines with a first line of the form `{"labels": {...}}`, where the
value is the exact content of `labels.json`. Follow it with one object per
image containing `image_path`, `super`, and `sub`. The last two fields are
arrays of probabilities ordered by the corresponding label list.

```sh
python3 data_eval.py score outputs/main outputs/main/predictions.jsonl
```

The default scoring partition is validation. Use `--split cal` for calibration
checks. Cross-entropy uses natural logarithms and floors the target probability
at 1e-15. Accuracy is reported as a fraction. An empty evaluation group has
a null accuracy.
