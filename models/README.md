# models/

Trained weights (`*.pt`, 16-111 MB each) stay **out of git** (GitHub refuses files over 100 MB): they are only on the computer that trained them.
The **test-set probabilities** (`*_test_probs.npy`) are in git, so anyone can build ensembles without retraining.

Every `*_test_probs.npy`: shape (14736, 10), float32; rows in the order of `data/an2dl2627/sample_submission.csv`
(test_00000 ... test_14735), columns = classes 0-9, already averaged over the 8 test-time augmentations (4 rotations x mirror).

| File | Model | Val F1 (normal) | Public LB |
|---|---|---|---|
| `03_A_test_probs.npy` | notebook 03, EfficientNet-B0, variant A | 0.817 | 0.8253 |
| `03_B_test_probs.npy` | notebook 03, EfficientNet-B0, variant B | 0.801 | 0.8177 |
| `03_C_test_probs.npy` | notebook 03, EfficientNet-B0, variant C | 0.816 | - |
| `03b_convnext_tiny_test_probs.npy` | notebook 03b, ConvNeXt-Tiny, variant A | 0.841 | 0.8433 |
| `final_convnext_tiny_A_fold1..5_test_probs.npy` | notebook 04, first run (Dec 1): 5-fold ConvNeXt-Tiny, variant A | CV 0.831 +- 0.017 | mean of the 5 = `final_ensemble_tta.csv`: **0.8499** |
| `07_convnext_tiny_in22k_256_fold1..5_test_probs.npy` | notebook 07 on the Mac (Dec 2): 5-fold ConvNeXt-Tiny ImageNet-22k + pseudo-labels (teacher: run 2) | CV 0.8575 +- 0.014 | geometric mean of the 5 = `07_convnext_tiny_in22k_256_geometric_tta.csv`: **0.8652** |
| `07_convnext_tiny_in22k_256_fold1..5_oof_probs.npy` | same run: probabilities of each fold's normal validation images (out-of-fold), in fold order | | |

Note: in the older version of notebook 04 these five files were called `final_fold1_test_probs.npy` ... `final_fold5_test_probs.npy`;
the network name was added to the file names before the run. Same content.

```python
import numpy as np, glob
probs = np.mean([np.load(f) for f in sorted(glob.glob('models/final_convnext_tiny_A_fold*_test_probs.npy'))], axis=0)
pred = probs.argmax(axis=1)   # identical to final_ensemble_tta.csv (0.8499)
```
