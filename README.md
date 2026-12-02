# AN2DL 2026-2027 Challenge: Flying SPAGHETTI

Image classification of 256×256 galaxy images into 10 classes (Kaggle competition `an2dl2627`, metric: weighted F1 score).

## Setup (once per computer)

```bash
git clone https://github.com/lucamonti/ANNProject.git
cd ANNProject
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put the competition data (Kaggle → Data → Download All) in `data/an2dl2627/`, so that you have `data/an2dl2627/train/`, `data/an2dl2627/test/`, `data/an2dl2627/train.csv` and `data/an2dl2627/sample_submission.csv`. The `data/` folder is not in git.

Then `source .venv/bin/activate` and `jupyter lab` from the repository folder, and open the notebooks in `notebooks/`.

## Notebooks (run in this order)

| Notebook | What it does | Needs a GPU? | Time |
|---|---|---|---|
| `01_eda_cleaning` | Exploration; train vs test; finds the alien images (→ `results/alien_ids.csv`) and the overexposed images | no | ~1-5 min |
| `02_baseline` | Frozen EfficientNet-B0 + new classifier; tests the cleaning decisions cheaply; first submissions | no | ~1-2 min (once the embeddings are cached) |
| `03_finetuning` | Fine-tuning with targeted augmentation; compares 3 ways of handling the overexposed images (A, B, C); TTA; Grad-CAM; one submission per variant | **yes** | ~15-40 min per variant |
| `03b_backbones` | Same recipe with other ImageNet networks (ConvNeXt-Tiny wins: leaderboard 0.843) | **yes** | ~1h on a Mac |
| `04_final` | The whole pipeline: cleaning, 5-fold cross-validation of the best variant, ensemble + TTA → final submission | **yes** | ~1-3 h (resumes if interrupted) |
| `05_pseudo_labelling` | Self-training: the most confident test predictions of a teacher become extra labels (0.843 → 0.854) | **yes** | ~1h45 on a Mac |
| `06_gpu_experiments` | Bigger networks (ConvNeXt-Base), ImageNet-22k pre-training (timm), 384×384 input, EfficientNetV2-S; one submission each | **GPU (Colab)** | ~1h30 on an A100 |
| `07_final_gpu` | Notebook 04 for the best configuration of 06: 5 folds, pseudo-labels from the best ensemble, combined with the previous ensemble | **GPU (Colab)** | ~15 min per fold on an A100 |

Notebooks 01 and 02 are already run (outputs saved). On a Mac the GPU is used automatically (`mps`); on Kaggle/Colab, `cuda`.

Quick code check without training for real: `AN2DL_SMOKE=1 jupyter lab` runs every step on a few images (outputs go to `data/cache/smoke/`, never into the real results).

## Running on a GPU (Google Colab)

`colab/run_on_colab.ipynb` runs any notebook of `notebooks/` on a Colab GPU, unattended, and pushes the executed notebook, result tables and test probabilities back to GitHub (the submissions go to Google Drive, `MyDrive/AN2DL/submissions/`).

1. Once: in Colab, the secrets (key icon) `KAGGLE_USERNAME`, `KAGGLE_KEY` and `GITHUB_TOKEN` (fine-grained, this repository only, Contents read/write), each with notebook access.
2. Colab → File → Open notebook → GitHub (tick *Include private repos*) → `lucamonti/ANNProject` → `colab/run_on_colab.ipynb`.
3. Runtime → Change runtime type → A100 GPU; set `NOTEBOOK` and `PARAMETERS` in the first cell; Runtime → Run all.
4. When it is done: `git pull` on your computer.

## Folders

- `results/`: small shared results (alien list, experiment tables, figures for the report), **in git**.
- `submissions/`: CSV files for Kaggle (not in git).
- `models/`: trained weights (not in git) and test probabilities `*_test_probs.npy` (in git, see `models/README.md`).
- `data/cache/`: cached embeddings (not in git); delete it to recompute.
- `report/`: draft of the report and notes for the oral exam.

## Findings so far

1. **Aliens**: 332 training images (7.7%) have an alien face pasted over the galaxy. Found by a colour rule, confirmed by image retrieval with a pre-trained network; removed. None in the test set.
2. **Overexposure shortcut**: 1,061 clean training images (27%) are overexposed (×2 gain: brighter sky, double noise, burnt cores), almost all in Gnocchi, Ravioli and both Fusilli. The test set has almost none. A model can learn "overexposed → these classes", which hurts on test-like images.
3. **Test colour distortions**: green, purple, pink, cyan galaxies and coloured blocks in the test set, absent from training → hue/saturation augmentation.
4. **Validation**: always on *normal* validation images (no alien, not overexposed), which look like the test images.

## Team workflow

`git pull` before working, one notebook per person/experiment, clear outputs of experiment notebooks before committing (the final notebook keeps them), log every experiment in `results/results.md`. Every team member must upload at least one submission on Kaggle (rule 1).
