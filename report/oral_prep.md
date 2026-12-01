# Oral exam prep: the questions our choices invite

Each answer is what you should be able to say in your own words. Every team member should know all of them.

## Data and metric

**Why weighted F1 and not accuracy?** F1 per class combines precision and recall (harmonic mean: F1 = TP / (TP + ½(FP+FN))). Weighted by class frequency, big classes count more, but a model that always predicts the biggest class scores 0.05 instead of 0.17 accuracy. Macro F1 would weigh Penne (83 images) as much as Gnocchi (744).

**How did you find the alien images? Why two methods?** A colour rule (fraction of beige pixels > 0.075) proposes candidates, image retrieval confirms: embedding = pooled features of a pre-trained EfficientNet-B0, cosine similarity to the average embedding of the candidates > 0.55 (Lecture 7, image retrieval). Two methods because the rule alone had 17 false positives (bright yellowish galaxies) and the embedding alone needs a query. The similarity histogram has a clean gap, so the threshold is not fragile.

**Why remove them instead of keeping the label?** The face covers the galaxy: the label describes something the network cannot see, so the image teaches noise (or teaches "alien → class"). None in the test set, so nothing is lost at test time.

**What is the overexposure problem?** 27% of the clean training images are ×2 brighter with double noise and burnt cores, almost all in 4 classes. The test set has almost none. That is a *spurious correlation* (shortcut): the feature predicts the class in training but not in test. Evidence: the frozen model trained without them is best on normal validation images and worst on all validation images.

**Why validate only on "normal" images?** The validation set should resemble the test set. On overexposed validation images, the shortcut is rewarded, so we would select models that use it.

**What are the three variants A/B/C?** A keeps everything; B drops the overexposed images; C keeps them but overexposes normal images during training with a class-dependent probability so that every class has the same share of overexposed images: overexposure then carries no information about the class (in expectation), and no data is lost.

## Model

**Why EfficientNet-B0?** Small (4M parameters), strong on ImageNet, used in the labs. Built from MBConv blocks: 1×1 expansion, depthwise 3×3/5×5 convolution, squeeze-and-excitation, 1×1 projection, residual connection; scaled in depth, width and resolution together (compound scaling, Lecture 8).

**Transfer learning vs fine-tuning?** Transfer learning: freeze the pre-trained backbone, train only the new classifier (fast, few parameters, no overfitting of the backbone). Fine-tuning: then unfreeze the backbone with a smaller learning rate, so the features adapt to galaxies without being destroyed by large gradients from a random head. That is why phase 1 comes first.

**Why is the fine-tuning learning rate 1e-4 and not 1e-5 like in the lab?** Galaxies are far from ImageNet photos (pets are close), so the backbone needs to move more. Still 10× smaller than phase 1.

**Why freeze the batch-norm statistics during fine-tuning?** Small batches give noisy statistics; the ImageNet running statistics are kept and only the weights adapt (as in Lecture 7).

**Why label smoothing, AdamW, cosine schedule, early stopping?** Label smoothing: softer targets, less over-confidence (labels are not always certain). AdamW: weight decay decoupled from the adaptive update (L2 regularisation, Lecture 2). Cosine: lowers the learning rate smoothly to zero (Lecture 8). Early stopping with best weights restored: stop when the validation F1 stops improving (Lecture 2).

**Why compute embeddings once in notebook 02?** With a frozen backbone and no augmentation, the backbone output of an image never changes, so training the classifier on cached embeddings is mathematically the same as training the full model, just much faster.

## Augmentation and inference

**Which augmentations and why?** Each one answers an observation: any rotation + mirror (no orientation in space); hue rotation, saturation, brightness, some grayscale (colour distortions of the test set: the network must use shape, not colour); blur and noise (train is noisier than test); coloured rectangles = random erasing (coloured blocks in some test images). They are done on the GPU on whole batches (Lecture 8, Part 3), image by image.

**How does the hue rotation work?** It rotates each pixel's RGB vector around the gray axis (1,1,1): gray stays gray, brightness is kept, colours change (yellow → green → cyan → blue...).

**What is test-time augmentation?** Predict on the 8 symmetries of the square (4 rotations × mirror) and average the probabilities: since the class does not depend on orientation, averaging reduces the variance of the prediction (Lecture 7).

**Why 5-fold cross-validation and an ensemble?** CV gives 5 scores on 5 different validation sets: mean ± std is a more reliable estimate than one split (Lecture 3). The 5 models make different errors; averaging their probabilities usually beats any single one, and every clean image is used for training by 4 of them.

**What does Grad-CAM show?** Which regions of the last convolutional feature maps increase the score of the predicted class: the gradient of the class logit with respect to the feature maps, averaged per channel, weights the channels; positive part, upsampled (Lecture 8). We use it to check the model looks at the galaxy, not at the background noise or stars.

## Rules

**External data or space-specific models?** No: only the competition data; EfficientNet-B0 ImageNet weights are a general-purpose pre-trained model (rule 3).

## Added after the final runs

**Why ConvNeXt-Tiny in the end?** Same recipe, bigger and more modern network: validation 0.817 → 0.841, leaderboard 0.825 → 0.843. ConvNeXt is a ResNet redesigned with ideas from transformers: large 7×7 depthwise convolutions, LayerNorm instead of BatchNorm, inverted bottlenecks (wide in the middle), GELU, fewer activations. 28M parameters vs 4M for EfficientNet-B0; about 7× slower to train on the Mac. Fine-tuning learning rate halved (5e-5): stronger pre-trained features, smaller steps.

**Why did you drop early stopping in the final run?** Early stopping watches the validation score; with ~590 validation images per fold that score jumps by ±0.01–0.02 from epoch to epoch, so three of the five first-run models stopped around epoch 20 of 40, while the learning rate was still high. With a cosine schedule the last epochs (small learning rate) are where the model settles; training the full schedule gave CV 0.854 ± 0.011 instead of 0.831 ± 0.017.

**What is pseudo-labelling and why does it help here?** Semi-supervised self-training: a trained teacher predicts the 14,736 unlabelled test images; for each predicted class, its 60% most confident images become extra training data (per class, so easy classes are not over-represented); each epoch mixes all real labelled images with a fresh random half-size sample of pseudo-labelled ones. The student learns from images with the *test* distribution (colour distortions), which the training set lacks: same model, leaderboard 0.843 → 0.854, while validation barely moved (0.841 → 0.843) because the validation images do not have those distortions. Risk: confirmation of the teacher's mistakes; limited by keeping only confident predictions and real labels at double weight.

**Is it allowed?** Rule 2 allows only the competition data: the test images are competition data. Kaggle forbids hand-labelling the test set; pseudo-labels are model predictions, no human labels.

**Why is the final cross-validation slightly optimistic?** The teacher (first-run ensemble) had been trained on the images used for validation in the second run, and its knowledge reaches the student through the pseudo-labels. The leaderboard (0.858) is the unbiased check, and it agrees with the CV (0.854).

**Arithmetic vs geometric mean of the ensemble?** Geometric = average of log-probabilities: a class needs all models to agree to win. Here it changed 0.15% of the predictions and the score by < 0.001.
