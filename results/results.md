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
| 6 | 03 | fine-tuned EfficientNet-B0, TTA | A. all clean images | | | `03_A_finetuned_tta.csv` | |
| 7 | 03 | fine-tuned EfficientNet-B0, TTA | B. overexposed removed | | | `03_B_finetuned_tta.csv` | |
| 8 | 03 | fine-tuned EfficientNet-B0, TTA | C. overexposure simulated in every class | | | `03_C_finetuned_tta.csv` | |
| 9 | 04 | 5-fold ensemble, TTA | best of A/B/C | (CV mean ± std) | | `final_ensemble_tta.csv` | |
