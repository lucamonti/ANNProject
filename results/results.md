# Experiment log

Validation = the 594 *normal* validation images (stratified 80/20 split of the clean images, seed 42; no alien, not overexposed). Weighted F1 unless stated. Fill the leaderboard column after each submission.

| # | Notebook | Model | Data / change | Val F1 (normal) | Val F1 (all val) | Submission file | Public LB |
|---|---|---|---|---|---|---|---|
| 0 | 01 | majority class | — | 0.050 (whole train set) | — | — | — |
| 1 | 02 | frozen EfficientNet-B0 + linear | aliens kept | 0.546 | 0.525 | — | — |
| 2 | 02 | frozen EfficientNet-B0 + linear | aliens removed (**baseline**) | 0.555 | 0.534 | `02_baseline_frozen_effb0.csv` | 0.4844 |
| 3 | 02 | frozen EfficientNet-B0 + linear | + exposure correction | 0.548 | 0.545 | — | — |
| 4 | 02 | frozen EfficientNet-B0 + linear | + overexposed images removed | **0.580** | 0.494 | `02_frozen_effb0_no_overexposed.csv` | **0.5162** |
| 5 | 02 | frozen EfficientNet-B0 + linear | + class weights | 0.557 (macro 0.539) | 0.535 | — | — |
| 6 | 03 | fine-tuned EfficientNet-B0, TTA | A. all clean images (10.9 min) | **0.817** (no TTA 0.811, macro 0.802) | 0.810 | `03_A_finetuned_tta.csv` | **0.8253** |
| 7 | 03 | fine-tuned EfficientNet-B0, TTA | B. overexposed removed (run 1, 8.6 min on M5 Pro) | 0.801 (no TTA 0.800, macro 0.773) | 0.626 | `03_B_finetuned_tta_run1.csv` | **0.8177** |
| 8 | 03 | fine-tuned EfficientNet-B0, TTA | C. overexposure simulated in every class (13.5 min) | 0.816 (no TTA 0.807, macro 0.792) | 0.788 | `03_C_finetuned_tta.csv` | |
| 8b | — | average of 03 A + C probabilities | — | — | — | `03_ensemble_AC.csv` | |
| 8c | — | average of 03 A + B + C probabilities | — | — | — | `03_ensemble_ABC.csv` | |
| 10b | — | ConvNeXt (½) + B0 A (¼) + B0 C (¼) probabilities | — | — | — | `ensemble_convnext_b0.csv` | 0.8459 |
| 10 | 03b | fine-tuned ConvNeXt-Tiny, TTA | variant A recipe, FT lr 5e-5 (69 min on M5 Pro) | **0.841** (no TTA 0.833, macro 0.824) | 0.842 | `03b_convnext_tiny_tta.csv` | **0.8433** |
| 11 | 04 | 5-fold ConvNeXt-Tiny ensemble, TTA | variant A; early stopping patience 8 (folds 3-5 stopped at FT epochs 20-25) | CV 0.831 ± 0.017 (OOF 0.831, macro 0.810) | — | `final_ensemble_tta.csv` | **0.8499** |
| 12 | 05 | ConvNeXt-Tiny + pseudo-labels (teacher: 03b), full 30-epoch schedule | 8,837 pseudo-labelled test images, ratio 0.5 | 0.843 (vs 0.841 teacher) | 0.833 | `05_convnext_pseudo_tta.csv` | **0.8538** |
| 12b | — | average of 04 run 1 ensemble + 05 | — | — | — | `ensemble_final_run1_and_05.csv` | **0.8544** |
| 13 | 04 | **final run 2**: 5-fold ConvNeXt-Tiny + pseudo-labels (teacher: run 1 + 05), full 30-epoch schedule | 8,836 pseudo-labels, ratio 0.5 | CV 0.854 ± 0.011 (OOF 0.854, macro 0.837; slightly optimistic, see notebook) | — | `final_ensemble_convnext_tiny_A_pl_tta.csv` | **0.8575** |
| 13b | 04 | same, geometric mean of the 5 models | — | — | — | `final_ensemble_convnext_tiny_A_pl_geometric_tta.csv` | **0.8583** (best) |
| 14 | 07 (Mac) | 5-fold **ConvNeXt-Tiny pre-trained on ImageNet-22k** (timm `convnext_tiny.fb_in22k_ft_in1k`) + pseudo-labels (teacher: run 2), geometric mean | same folds and recipe as run 2; 8,838 pseudo-labels; ~8.5 h on M5 Pro | CV 0.8575 ± 0.014 (OOF 0.858, macro 0.844; slightly optimistic) | — | `07_convnext_tiny_in22k_256_geometric_tta.csv` | **0.8652** (best) |
| 14b | — | 14 + run 2 (13b), geometric mean, equal weights | — | — | — | `07_convnext_tiny_in22k_256_plus_previous_geometric_tta.csv` | 0.8632 |
