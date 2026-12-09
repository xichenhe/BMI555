# Wider benchmark: 4 frozen encoders x 4 Med-VQA datasets

Every number is test accuracy in percent, mean ± SD over 10 training seeds of the answer head. 95% intervals resample test images and training seeds, so they describe the average of the 10 heads, not one single head. The encoders are never trained. An answer counts as right only if it is exactly the reference answer (after lower-casing); answers outside the training vocabulary always count as wrong. SLAKE: English questions only.

## 1. Datasets

| Dataset | Questions train / val / test | Images train / val / test | Test images that are exact copies of a training image | Test images with a near copy in training | Answer classes | Test answers the head can give | Best possible accuracy: any answer / training answers only | Test questions seen in train | Yes/no share of test | Repeated test rows |
|---|---|---|---|---|---|---|---|---|---|---|
| SLAKE | 4919 / 1053 / 1061 | 450 / 96 / 96 | 0 | 19 | 220 | 99.8 | 100.0 / 99.8 | 94.0 | 33.5 | 0 |
| VQA-RAD | 1351 / 448 / 445 | 188 / 63 / 63 | 0 | 0 | 350 | 72.6 | 100.0 / 72.6 | 17.8 | 56.6 | 0 |
| PathVQA | 19654 / 6253 / 6719 | 2599 / 831 / 858 | 0 | 14 | 3225 | 85.5 | 91.8 / 78.6 | 67.2 | 50.0 | 608 |
| VQA-RAD (distributed split) | 1524 / 269 / 451 | 311 / 191 / 203 | 201 | 201 | 399 | 73.2 | 100.0 / 73.2 | 15.5 | 55.7 | 0 |
| VQA-Med 2019 | 12792 / 2000 / 500 | 3200 / 500 / 500 | 0 | 10 | 1551 | 90.8 | 100.0 / 90.8 | 99.6 | 12.8 | 0 |

Near copy: the 32 x 32 grey thumbnail of the test image correlates above 0.98 with a training image (the counts move a little with how the thumbnail is made). Best possible accuracy: what a model reaches that gives one answer per image and question; it is below 100 where a dataset holds several reference answers for the same image and question.

SLAKE is split by image, not by patient or scan: neighbouring slices of one scan are on both sides of the split. Of its 96 test images, 42 / 19 / 12 have a training image with thumbnail correlation above 0.95 / 0.98 / 0.99 (section 9 looks at what that does to the scores).

VQA-RAD: the split distributed with the dataset shares almost every test image with training, so the main rows use this project's own split by image (new split by image, 60% / 20% / 20% of the images, seed 555). It is one random split with a small test set; the distributed split is kept as a comparison.

PathVQA is used as distributed. It repeats rows: 1659 / 530 / 608 rows (train / val / test) are exact repeats of another row, and 670 / 233 / 236 image-question combinations have more than one reference answer. Only 6 validation rows were removed, because their image is also in training.

VQA-Med 2019 (added on 2026-12-08) is used as distributed. Its questions come from templates and have four categories (modality, plane, organ system, abnormality), 125 test questions each. The test file accepts several answers for 32 test questions (alternatives, or a part that may be left out). The benchmark scores one answer per question, so one accepted answer is the label: the first that also occurs as a training answer, otherwise the first. This is slightly stricter than the scoring of the challenge.

## 2. Encoders

| Encoder | Trained on | Architecture and image preparation | Embedding size | Text limit (tokens) | Zero-shot CT / MRI / X-ray on SLAKE | Questions at the text limit (SLAKE / VQA-RAD / PathVQA / VQA-Med 2019) |
|---|---|---|---|---|---|---|
| BiomedCLIP | biomedical figure-caption pairs (PMC-15M) | ViT-B/16 image tower, PubMedBERT text tower; centre crop | 512 | 256 | 100.0 | 0 of 702 / 0 of 1951 / 0 of 11503 / 0 of 252 |
| PubMedCLIP | OpenAI CLIP fine-tuned on radiology figure-caption pairs (ROCO) | ViT-B/32 image tower (larger patches), CLIP text tower; centre crop | 512 | 77 | 96.0 | 0 of 702 / 0 of 1951 / 0 of 11503 / 0 of 252 |
| CLIP (OpenAI) | general web image-text pairs | ViT-B/16 image tower, CLIP text tower; centre crop | 512 | 77 | 85.4 | 0 of 702 / 0 of 1951 / 0 of 11503 / 0 of 252 |
| SigLIP 2 | general web image-text pairs (WebLI) | ViT-B/16 image tower, SigLIP text tower; whole image resized, no crop | 768 | 64 | 99.5 | 0 of 702 / 0 of 1951 / 0 of 11503 / 0 of 252 |

The four encoders differ in more than what they were trained on (patch size, text tower, embedding size, image preparation), so a difference between two of them is not the effect of biomedical training alone.

## 3a. Accuracy on SLAKE

Without training: majority answer 16.5, per-question lookup 54.0 [51.2, 56.7]. Nearest neighbour = copy the answer of the most similar training example (image similarity + question similarity), also without training.

| Encoder | Image-only | Question-only | Multimodal | 95% CI multimodal | Gain from the image (multimodal - question-only) | Yes/no answers: question-only -> multimodal | Other answers: question-only -> multimodal | Nearest neighbour | Multimodal - nearest neighbour |
|---|---|---|---|---|---|---|---|---|---|
| BiomedCLIP | 18.1 ± 0.6 | 55.6 ± 0.7 | 82.9 ± 0.7 | [81.0, 84.9] | +27.4 [24.5, 30.4] | 69.2 -> 87.6 | 48.7 -> 80.6 | 79.5 | +3.5 [1.7, 5.3] |
| PubMedCLIP | 17.8 ± 0.5 | 55.2 ± 0.3 | 79.7 ± 0.6 | [77.7, 81.7] | +24.5 [21.9, 27.1] | 68.4 -> 84.9 | 48.6 -> 77.1 | 77.2 | +2.5 [0.5, 4.6] |
| CLIP (OpenAI) | 17.7 ± 0.3 | 55.3 ± 0.7 | 77.5 ± 0.6 | [75.3, 79.7] | +22.3 [19.6, 24.9] | 68.1 -> 82.6 | 48.8 -> 75.0 | 76.8 | +0.7 [-1.6, 3.0] |
| SigLIP 2 | 17.8 ± 0.4 | 55.5 ± 1.3 | 80.6 ± 0.7 | [78.7, 82.4] | +25.1 [22.5, 27.7] | 69.4 -> 84.3 | 48.5 -> 78.7 | 79.2 | +1.4 [-0.7, 3.5] |

## 3b. Accuracy on VQA-RAD

Without training: majority answer 30.6, per-question lookup 32.8 [26.7, 38.9]. Nearest neighbour = copy the answer of the most similar training example (image similarity + question similarity), also without training.

| Encoder | Image-only | Question-only | Multimodal | 95% CI multimodal | Gain from the image (multimodal - question-only) | Yes/no answers: question-only -> multimodal | Other answers: question-only -> multimodal | Nearest neighbour | Multimodal - nearest neighbour |
|---|---|---|---|---|---|---|---|---|---|
| BiomedCLIP | 30.0 ± 2.9 | 37.6 ± 1.2 | 38.5 ± 1.1 | [32.3, 44.7] | +0.9 [-1.9, 3.7] | 61.6 -> 61.7 | 6.3 -> 8.1 | 40.0 | -1.5 [-4.9, 2.0] |
| PubMedCLIP | 31.3 ± 1.2 | 41.1 ± 0.7 | 37.3 ± 1.4 | [31.0, 43.7] | -3.7 [-7.7, 0.4] | 67.4 -> 60.5 | 6.7 -> 7.1 | 34.4 | +2.9 [-0.9, 6.9] |
| CLIP (OpenAI) | 29.9 ± 0.9 | 37.1 ± 0.7 | 37.1 ± 1.4 | [31.1, 43.1] | +0.1 [-3.0, 3.2] | 60.1 -> 60.1 | 7.0 -> 7.2 | 33.3 | +3.9 [-0.4, 8.2] |
| SigLIP 2 | 31.9 ± 0.7 | 40.7 ± 0.9 | 39.3 ± 0.7 | [33.3, 45.1] | -1.5 [-4.5, 1.7] | 65.8 -> 61.2 | 8.0 -> 10.7 | 33.3 | +6.0 [2.3, 10.0] |

## 3c. Accuracy on PathVQA

Without training: majority answer 27.0, per-question lookup 40.8 [39.7, 41.9]. Nearest neighbour = copy the answer of the most similar training example (image similarity + question similarity), also without training.

| Encoder | Image-only | Question-only | Multimodal | 95% CI multimodal | Gain from the image (multimodal - question-only) | Yes/no answers: question-only -> multimodal | Other answers: question-only -> multimodal | Nearest neighbour | Multimodal - nearest neighbour |
|---|---|---|---|---|---|---|---|---|---|
| BiomedCLIP | 26.9 ± 0.1 | 48.0 ± 0.1 | 58.8 ± 0.3 | [57.1, 60.5] | +10.8 [9.6, 12.0] | 82.2 -> 84.2 | 13.8 -> 33.3 | 52.4 | +6.4 [5.3, 7.5] |
| PubMedCLIP | 27.0 ± 0.0 | 48.7 ± 0.1 | 57.8 ± 0.2 | [56.2, 59.5] | +9.1 [8.0, 10.2] | 83.8 -> 85.3 | 13.6 -> 30.3 | 47.6 | +10.2 [9.0, 11.3] |
| CLIP (OpenAI) | 26.9 ± 0.1 | 48.7 ± 0.2 | 59.2 ± 0.2 | [57.6, 60.8] | +10.5 [9.4, 11.5] | 83.8 -> 86.8 | 13.6 -> 31.6 | 51.8 | +7.4 [6.3, 8.6] |
| SigLIP 2 | 27.0 ± 0.1 | 49.1 ± 0.2 | 60.4 ± 0.5 | [58.8, 62.1] | +11.3 [10.2, 12.4] | 84.4 -> 87.0 | 13.6 -> 33.7 | 53.4 | +7.0 [5.9, 8.0] |

## 3d. Accuracy on VQA-RAD (distributed split)

Without training: majority answer 29.5, per-question lookup 31.5 [26.2, 37.0]. Nearest neighbour = copy the answer of the most similar training example (image similarity + question similarity), also without training.

| Encoder | Image-only | Question-only | Multimodal | 95% CI multimodal | Gain from the image (multimodal - question-only) | Yes/no answers: question-only -> multimodal | Other answers: question-only -> multimodal | Nearest neighbour | Multimodal - nearest neighbour |
|---|---|---|---|---|---|---|---|---|---|
| BiomedCLIP | 26.5 ± 0.4 | 35.9 ± 0.8 | 37.0 ± 0.4 | [32.1, 42.1] | +1.1 [-2.7, 4.9] | 57.0 -> 56.2 | 9.5 -> 13.0 | 33.5 | +3.5 [-1.2, 8.2] |
| PubMedCLIP | 27.2 ± 0.6 | 38.0 ± 0.7 | 37.4 ± 1.2 | [32.7, 42.3] | -0.5 [-3.8, 2.7] | 60.8 -> 58.2 | 9.3 -> 11.4 | 30.2 | +7.3 [3.0, 11.4] |
| CLIP (OpenAI) | 27.5 ± 0.6 | 36.3 ± 1.3 | 38.2 ± 0.8 | [33.1, 43.4] | +1.8 [-1.7, 5.5] | 59.0 -> 59.6 | 7.9 -> 11.3 | 33.0 | +5.1 [0.6, 9.7] |
| SigLIP 2 | 28.2 ± 0.2 | 36.1 ± 3.4 | 39.3 ± 0.7 | [34.3, 44.5] | +3.2 [-1.4, 8.1] | 60.0 -> 62.0 | 6.1 -> 10.9 | 31.0 | +8.3 [4.2, 12.4] |

With four times longer training (section 10) the gain from the image changes by more than 1.5 points for: CLIP (OpenAI) +0.1 [-3.5, 3.7]; SigLIP 2 -3.8 [-7.7, 0.0]. The standard schedule stopped the question-only heads of these cells too early, so every column of their rows in this table is affected, not only the gain. An interval that ends at 0.0 does not show that the image lowers accuracy.

This split is a comparison for this accuracy table only. It is left out of the pair test and of the grouping by training answers below.

## 3e. Accuracy on VQA-Med 2019

Without training: majority answer 12.8, per-question lookup 37.8 [33.6, 42.0]. Nearest neighbour = copy the answer of the most similar training example (image similarity + question similarity), also without training.

| Encoder | Image-only | Question-only | Multimodal | 95% CI multimodal | Gain from the image (multimodal - question-only) | Yes/no answers: question-only -> multimodal | Other answers: question-only -> multimodal | Nearest neighbour | Multimodal - nearest neighbour |
|---|---|---|---|---|---|---|---|---|---|
| BiomedCLIP | 23.7 ± 1.4 | 38.0 ± 0.5 | 62.9 ± 0.6 | [58.8, 66.9] | +24.9 [20.9, 28.8] | 60.5 -> 81.1 | 34.7 -> 60.2 | 56.6 | +6.3 [3.3, 9.3] |
| PubMedCLIP | 22.9 ± 1.1 | 38.3 ± 0.5 | 60.4 ± 0.8 | [56.3, 64.5] | +22.1 [18.3, 26.0] | 61.3 -> 79.2 | 35.0 -> 57.7 | 55.2 | +5.2 [2.5, 8.0] |
| CLIP (OpenAI) | 19.8 ± 0.8 | 37.7 ± 0.3 | 58.7 ± 0.8 | [54.7, 62.9] | +21.1 [17.3, 24.9] | 59.5 -> 73.0 | 34.5 -> 56.7 | 50.6 | +8.1 [4.9, 11.5] |
| SigLIP 2 | 22.3 ± 0.8 | 38.0 ± 0.3 | 60.2 ± 1.0 | [56.1, 64.3] | +22.2 [18.5, 26.0] | 60.9 -> 77.2 | 34.6 -> 57.7 | 52.6 | +7.6 [4.3, 11.0] |

## 4. Differences between encoders (multimodal accuracy)

Percentage points with a 95% interval; the same resampled test images are used for both encoders.

| Comparison | SLAKE | VQA-RAD | PathVQA | VQA-Med 2019 |
|---|---|---|---|---|
| BiomedCLIP - PubMedCLIP | +3.2 [1.4, 5.1] | +1.2 [-2.7, 5.0] | +1.0 [0.1, 1.9] | +2.4 [0.0, 4.8] |
| BiomedCLIP - CLIP (OpenAI) | +5.4 [3.3, 7.7] | +1.3 [-2.1, 4.9] | -0.4 [-1.3, 0.4] | +4.1 [1.7, 6.6] |
| BiomedCLIP - SigLIP 2 | +2.4 [0.6, 4.1] | -0.8 [-4.9, 3.3] | -1.6 [-2.5, -0.7] | +2.7 [0.3, 5.0] |
| PubMedCLIP - CLIP (OpenAI) | +2.2 [0.2, 4.2] | +0.2 [-3.3, 3.7] | -1.4 [-2.2, -0.6] | +1.7 [-0.6, 3.9] |
| PubMedCLIP - SigLIP 2 | -0.8 [-2.3, 0.6] | -2.0 [-5.8, 2.0] | -2.6 [-3.4, -1.7] | +0.2 [-2.1, 2.6] |
| CLIP (OpenAI) - SigLIP 2 | -3.0 [-4.8, -1.3] | -2.1 [-6.4, 2.0] | -1.2 [-1.9, -0.4] | -1.4 [-3.9, 0.9] |

## 5. Pair test

Same question, two different test images, two different correct answers. A pair counts only if both answers are right. Question-only models score 0 by construction. VQA-RAD has too few such pairs (its questions are rarely repeated word for word), so its rows are shown only for completeness.

What the pairs are made of. Reference-answer rule = the score of always giving the most frequent reference answer of the image-question combination. No model can do better on accuracy. On the pair test the rule is close to the best possible score; where a dataset holds conflicting reference answers the exact maximum can be slightly higher.

| Dataset | Items with a partner | Pairs | Distinct questions | Images | Most frequent question (share of pairs / share of items) | Reference-answer rule: pair accuracy | Reference-answer rule: accuracy on these items |
|---|---|---|---|---|---|---|---|
| SLAKE | 714 | 3695 | 99 | 96 | "which part of the body does this image belong to?" (21.4 / 6.9) | 100.0 | 100.0 |
| VQA-RAD | 29 | 29 | 11 | 23 | "where is the lesion located?" (51.7 / 20.7) | 100.0 | 100.0 |
| PathVQA | 3097 | 1185452 | 124 | 686 | "what is present?" (82.7 / 46.0) | 69.7 | 82.5 |
| VQA-Med 2019 | 423 | 1390 | 81 | 423 | "what is the primary abnormality in this image?" (19.9 / 5.7) | 100.0 | 100.0 |

Scores of the multimodal head. If independent = the square of the accuracy on these items: the pair accuracy to expect if being right on one image said nothing about being right on the other.

| Dataset | Encoder | Accuracy on these items | Pair accuracy | 95% CI | If independent | Same answer for both images | Pair accuracy (image-only) | Pair accuracy (question-only) |
|---|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 84.9 ± 0.7 | 71.7 ± 1.1 | [65.6, 77.5] | 72.1 | 13.3 ± 0.8 | 4.6 ± 1.5 | 0.0 ± 0.0 |
| SLAKE | PubMedCLIP | 80.7 ± 0.4 | 63.3 ± 0.8 | [57.7, 68.9] | 65.1 | 22.6 ± 1.0 | 5.6 ± 0.7 | 0.0 ± 0.0 |
| SLAKE | CLIP (OpenAI) | 78.1 ± 0.5 | 61.5 ± 1.8 | [55.5, 67.6] | 60.9 | 22.9 ± 2.7 | 3.9 ± 1.1 | 0.0 ± 0.0 |
| SLAKE | SigLIP 2 | 81.3 ± 0.6 | 64.1 ± 0.9 | [58.4, 69.9] | 66.1 | 20.7 ± 1.2 | 4.6 ± 1.1 | 0.0 ± 0.0 |
| VQA-RAD | BiomedCLIP | 34.1 ± 4.1 | 9.7 ± 4.8 | [0.0, 41.0] | 11.7 | 58.9 ± 6.5 | 2.8 ± 4.8 | 0.0 ± 0.0 |
| VQA-RAD | PubMedCLIP | 30.7 ± 3.8 | 6.7 ± 4.3 | [0.0, 28.0] | 9.4 | 64.0 ± 13.3 | 0.7 ± 2.2 | 0.0 ± 0.0 |
| VQA-RAD | CLIP (OpenAI) | 25.9 ± 2.4 | 5.5 ± 2.9 | [0.0, 21.6] | 6.7 | 53.9 ± 10.7 | 0.7 ± 2.2 | 0.0 ± 0.0 |
| VQA-RAD | SigLIP 2 | 29.7 ± 2.9 | 6.2 ± 2.2 | [0.0, 37.5] | 8.8 | 50.5 ± 5.1 | 4.8 ± 3.3 | 0.0 ± 0.0 |
| PathVQA | BiomedCLIP | 49.7 ± 0.6 | 22.3 ± 0.8 | [19.3, 25.6] | 24.7 | 17.8 ± 0.7 | 0.8 ± 1.2 | 0.0 ± 0.0 |
| PathVQA | PubMedCLIP | 46.3 ± 0.4 | 19.0 ± 0.9 | [16.3, 22.1] | 21.4 | 19.5 ± 0.8 | 0.2 ± 0.6 | 0.0 ± 0.0 |
| PathVQA | CLIP (OpenAI) | 48.0 ± 0.4 | 21.1 ± 0.7 | [18.4, 24.1] | 23.0 | 18.1 ± 0.7 | 0.4 ± 0.4 | 0.0 ± 0.0 |
| PathVQA | SigLIP 2 | 49.8 ± 0.7 | 22.2 ± 1.0 | [19.6, 24.9] | 24.8 | 18.3 ± 0.7 | 1.3 ± 1.0 | 0.0 ± 0.0 |
| VQA-Med 2019 | BiomedCLIP | 59.1 ± 0.7 | 43.1 ± 1.1 | [33.8, 52.4] | 34.9 | 10.8 ± 1.1 | 7.2 ± 1.1 | 0.0 ± 0.0 |
| VQA-Med 2019 | PubMedCLIP | 56.8 ± 1.0 | 41.1 ± 1.4 | [31.8, 50.4] | 32.2 | 12.1 ± 0.9 | 7.4 ± 0.7 | 0.0 ± 0.0 |
| VQA-Med 2019 | CLIP (OpenAI) | 55.1 ± 0.8 | 38.9 ± 1.3 | [29.4, 48.2] | 30.3 | 13.5 ± 0.8 | 5.0 ± 1.2 | 0.0 ± 0.0 |
| VQA-Med 2019 | SigLIP 2 | 56.5 ± 0.9 | 40.0 ± 1.7 | [30.7, 49.3] | 31.9 | 12.3 ± 1.4 | 7.4 ± 1.0 | 0.0 ± 0.0 |

## 6. Contrastive loss on SLAKE, for every encoder (weight 0.1)

| Encoder | Multimodal | Multimodal + contrastive | Difference (95% CI) | Pair accuracy: multimodal | Pair accuracy: + contrastive | Difference in pair accuracy (95% CI) |
|---|---|---|---|---|---|---|
| BiomedCLIP | 82.9 ± 0.7 | 82.9 ± 0.6 | 0.0 [-0.8, 0.8] | 71.7 ± 1.1 | 71.5 ± 1.4 | -0.2 [-2.4, 2.0] |
| PubMedCLIP | 79.7 ± 0.6 | 79.8 ± 0.4 | +0.1 [-0.7, 0.8] | 63.3 ± 0.8 | 63.9 ± 1.2 | +0.6 [-1.4, 2.7] |
| CLIP (OpenAI) | 77.5 ± 0.6 | 78.2 ± 1.3 | +0.6 [-0.5, 1.8] | 61.5 ± 1.8 | 62.5 ± 2.7 | +1.0 [-2.2, 4.2] |
| SigLIP 2 | 80.6 ± 0.7 | 80.4 ± 0.7 | -0.1 [-0.9, 0.7] | 64.1 ± 0.9 | 63.9 ± 1.6 | -0.2 [-2.1, 1.5] |

## 7. Where does the image help?

Test questions are grouped by how the same question was answered in training. Only training data decides the group. Values: question-only -> multimodal (number of test questions). Groups with few questions (VQA-RAD) are too small to read much into.

| Dataset | Encoder | Training answer always the same | Top training answer 50 to 99% | Top training answer below 50% | Question never seen in training |
|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 81.8 -> 82.6 (163) | 61.6 -> 86.5 (508) | 36.1 -> 83.3 (326) | 40.2 -> 54.1 (64) |
| SLAKE | PubMedCLIP | 79.6 -> 82.7 (163) | 61.2 -> 82.9 (508) | 36.7 -> 79.9 (326) | 39.5 -> 45.5 (64) |
| SLAKE | CLIP (OpenAI) | 80.5 -> 81.7 (163) | 61.7 -> 81.2 (508) | 36.2 -> 76.7 (326) | 37.2 -> 42.0 (64) |
| SLAKE | SigLIP 2 | 80.4 -> 83.5 (163) | 62.5 -> 83.1 (508) | 35.3 -> 81.0 (326) | 38.9 -> 50.5 (64) |
| VQA-RAD | BiomedCLIP | 56.8 -> 54.3 (47) | 50.5 -> 60.5 (19) | 1.5 -> 0.0 (13) | 35.8 -> 36.7 (366) |
| VQA-RAD | PubMedCLIP | 62.3 -> 56.4 (47) | 56.8 -> 46.8 (19) | 0.8 -> 1.5 (13) | 38.9 -> 35.7 (366) |
| VQA-RAD | CLIP (OpenAI) | 57.4 -> 54.7 (47) | 55.8 -> 50.0 (19) | 3.1 -> 0.0 (13) | 34.7 -> 35.5 (366) |
| VQA-RAD | SigLIP 2 | 59.6 -> 61.9 (47) | 53.2 -> 42.6 (19) | 6.2 -> 6.9 (13) | 38.9 -> 37.3 (366) |
| PathVQA | BiomedCLIP | 91.4 -> 86.1 (1158) | 82.7 -> 88.8 (966) | 10.5 -> 39.7 (2394) | 50.7 -> 51.9 (2201) |
| PathVQA | PubMedCLIP | 91.7 -> 86.5 (1158) | 83.0 -> 88.5 (966) | 10.4 -> 35.8 (2394) | 52.8 -> 53.1 (2201) |
| PathVQA | CLIP (OpenAI) | 91.3 -> 87.6 (1158) | 82.8 -> 89.6 (966) | 10.4 -> 37.4 (2394) | 53.1 -> 54.7 (2201) |
| PathVQA | SigLIP 2 | 90.4 -> 87.0 (1158) | 82.9 -> 90.0 (966) | 10.5 -> 39.8 (2394) | 54.5 -> 55.7 (2201) |
| VQA-Med 2019 | BiomedCLIP | 85.7 -> 85.7 (14) | 62.6 -> 87.0 (151) | 25.0 -> 50.9 (333) | 0.0 -> 70.0 (2) |
| VQA-Med 2019 | PubMedCLIP | 85.7 -> 84.3 (14) | 63.4 -> 85.0 (151) | 25.2 -> 48.3 (333) | 0.0 -> 50.0 (2) |
| VQA-Med 2019 | CLIP (OpenAI) | 84.3 -> 80.7 (14) | 62.1 -> 82.5 (151) | 24.9 -> 47.1 (333) | 5.0 -> 50.0 (2) |
| VQA-Med 2019 | SigLIP 2 | 85.7 -> 85.0 (14) | 62.3 -> 84.1 (151) | 25.1 -> 48.3 (333) | 15.0 -> 50.0 (2) |

The same questions grouped by whether the per-question lookup is right on the test item. This grouping looks at the test answer, and the question-only head behaves much like the lookup, so most of the contrast in the question-only numbers is built in. It is listed for reference only.

| Dataset | Encoder | Lookup is right | Lookup is wrong |
|---|---|---|---|
| SLAKE | BiomedCLIP | 90.1 -> 94.9 (565) | 12.7 -> 71.6 (432) |
| SLAKE | PubMedCLIP | 90.2 -> 95.2 (565) | 11.8 -> 64.5 (432) |
| SLAKE | CLIP (OpenAI) | 89.9 -> 93.6 (565) | 12.6 -> 61.8 (432) |
| SLAKE | SigLIP 2 | 89.6 -> 95.2 (565) | 13.2 -> 65.8 (432) |
| VQA-RAD | BiomedCLIP | 80.6 -> 71.1 (36) | 17.4 -> 26.5 (43) |
| VQA-RAD | PubMedCLIP | 87.5 -> 73.1 (36) | 20.2 -> 21.6 (43) |
| VQA-RAD | CLIP (OpenAI) | 90.3 -> 73.1 (36) | 12.8 -> 20.7 (43) |
| VQA-RAD | SigLIP 2 | 84.2 -> 81.9 (36) | 20.0 -> 20.0 (43) |
| PathVQA | BiomedCLIP | 97.7 -> 91.1 (2114) | 1.8 -> 36.6 (2404) |
| PathVQA | PubMedCLIP | 98.4 -> 91.9 (2114) | 1.3 -> 32.1 (2404) |
| PathVQA | CLIP (OpenAI) | 97.8 -> 92.3 (2114) | 1.6 -> 34.2 (2404) |
| PathVQA | SigLIP 2 | 97.4 -> 92.6 (2114) | 1.6 -> 36.3 (2404) |
| VQA-Med 2019 | BiomedCLIP | 94.7 -> 94.3 (189) | 3.6 -> 43.6 (309) |
| VQA-Med 2019 | PubMedCLIP | 96.0 -> 93.4 (189) | 3.3 -> 40.3 (309) |
| VQA-Med 2019 | CLIP (OpenAI) | 94.8 -> 92.3 (189) | 3.0 -> 38.3 (309) |
| VQA-Med 2019 | SigLIP 2 | 96.7 -> 94.3 (189) | 2.2 -> 39.4 (309) |

## 8. SLAKE question types, for every encoder

Values: question-only -> multimodal. CLOSED / OPEN is SLAKE's own label (CLOSED also holds some either-or questions whose answer is not yes or no).

| Question type | n | BiomedCLIP | PubMedCLIP | CLIP (OpenAI) | SigLIP 2 |
|---|---|---|---|---|---|
| SLAKE label CLOSED | 416 | 67 -> 86 | 66 -> 82 | 66 -> 80 | 67 -> 83 |
| SLAKE label OPEN | 645 | 48 -> 81 | 48 -> 78 | 48 -> 76 | 48 -> 79 |
| Abnormality | 150 | 59 -> 74 | 58 -> 67 | 57 -> 63 | 57 -> 68 |
| Color | 34 | 88 -> 91 | 89 -> 88 | 93 -> 94 | 91 -> 94 |
| KG | 148 | 57 -> 75 | 57 -> 73 | 55 -> 74 | 59 -> 74 |
| Modality | 108 | 46 -> 99 | 46 -> 98 | 48 -> 95 | 46 -> 98 |
| Organ | 253 | 60 -> 88 | 60 -> 88 | 59 -> 83 | 58 -> 85 |
| Plane | 58 | 71 -> 99 | 71 -> 100 | 70 -> 99 | 70 -> 98 |
| Position | 186 | 42 -> 75 | 42 -> 67 | 42 -> 65 | 43 -> 71 |
| Quantity | 52 | 54 -> 77 | 53 -> 75 | 55 -> 74 | 54 -> 74 |
| Shape | 7 | 44 -> 57 | 50 -> 67 | 56 -> 70 | 59 -> 73 |
| Size | 65 | 54 -> 88 | 53 -> 83 | 55 -> 79 | 52 -> 87 |

## 9. Test images with a near copy in training

Does the multimodal head, or the nearest-neighbour baseline, do better on test images that have a near copy in training? Values: multimodal / nearest neighbour (number of test questions). Shown where both groups hold at least 50 questions.

| Dataset | Encoder | Image has a near copy in training | Image has no near copy |
|---|---|---|---|
| SLAKE | BiomedCLIP | 78.9 / 80.4 (189) | 83.8 / 79.2 (872) |
| SLAKE | PubMedCLIP | 77.7 / 77.8 (189) | 80.1 / 77.1 (872) |
| SLAKE | CLIP (OpenAI) | 76.0 / 79.4 (189) | 77.9 / 76.3 (872) |
| SLAKE | SigLIP 2 | 79.5 / 81.5 (189) | 80.8 / 78.7 (872) |
| PathVQA | BiomedCLIP | 58.1 / 52.8 (144) | 58.8 / 52.4 (6575) |
| PathVQA | PubMedCLIP | 60.3 / 50.0 (144) | 57.8 / 47.6 (6575) |
| PathVQA | CLIP (OpenAI) | 55.8 / 53.5 (144) | 59.3 / 51.7 (6575) |
| PathVQA | SigLIP 2 | 58.1 / 57.6 (144) | 60.4 / 53.3 (6575) |

## 10. Sensitivity: four times longer training

The standard schedule (the one of step 2) stops after 100 epochs, or after 15 epochs without a better validation accuracy. Here every head is trained again with the same network sizes, up to 400 epochs and with a patience of 40. Values: standard -> longer. Runs at the limit = runs (of 10) of the longer multimodal head whose best epoch is among the last 40 allowed.

| Dataset | Encoder | Question-only | Multimodal | Gain from the image, standard | Gain from the image, longer | Mean best epoch of the multimodal head | Runs at the limit |
|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 55.6 -> 55.6 | 82.9 -> 83.1 | +27.4 [24.5, 30.4] | +27.5 [24.7, 30.5] | 60 -> 89 | 0 |
| SLAKE | PubMedCLIP | 55.2 -> 55.2 | 79.7 -> 79.9 | +24.5 [21.9, 27.1] | +24.7 [22.2, 27.3] | 76 -> 118 | 0 |
| SLAKE | CLIP (OpenAI) | 55.3 -> 55.3 | 77.5 -> 78.2 | +22.3 [19.6, 24.9] | +22.8 [20.0, 25.7] | 57 -> 112 | 0 |
| SLAKE | SigLIP 2 | 55.5 -> 56.1 | 80.6 -> 81.3 | +25.1 [22.5, 27.7] | +25.3 [22.7, 27.9] | 95 -> 182 | 0 |
| VQA-RAD | BiomedCLIP | 37.6 -> 37.8 | 38.5 -> 38.0 | +0.9 [-1.9, 3.7] | +0.2 [-3.1, 3.4] | 24 -> 77 | 0 |
| VQA-RAD | PubMedCLIP | 41.1 -> 40.9 | 37.3 -> 37.4 | -3.7 [-7.7, 0.4] | -3.5 [-7.6, 0.7] | 64 -> 79 | 0 |
| VQA-RAD | CLIP (OpenAI) | 37.1 -> 36.7 | 37.1 -> 37.9 | +0.1 [-3.0, 3.2] | +1.2 [-2.0, 4.5] | 51 -> 67 | 0 |
| VQA-RAD | SigLIP 2 | 40.7 -> 40.9 | 39.3 -> 38.8 | -1.5 [-4.5, 1.7] | -2.1 [-5.2, 1.0] | 76 -> 96 | 0 |
| PathVQA | BiomedCLIP | 48.0 -> 48.1 | 58.8 -> 59.2 | +10.8 [9.6, 12.0] | +11.0 [9.8, 12.2] | 66 -> 139 | 0 |
| PathVQA | PubMedCLIP | 48.7 -> 48.8 | 57.8 -> 58.3 | +9.1 [8.0, 10.2] | +9.5 [8.4, 10.6] | 80 -> 134 | 0 |
| PathVQA | CLIP (OpenAI) | 48.7 -> 48.9 | 59.2 -> 59.7 | +10.5 [9.4, 11.5] | +10.8 [9.7, 11.9] | 73 -> 143 | 0 |
| PathVQA | SigLIP 2 | 49.1 -> 49.3 | 60.4 -> 60.9 | +11.3 [10.2, 12.4] | +11.5 [10.5, 12.6] | 82 -> 130 | 0 |
| VQA-RAD (distributed split) | BiomedCLIP | 35.9 -> 36.6 | 37.0 -> 37.2 | +1.1 [-2.7, 4.9] | +0.6 [-3.4, 4.5] | 70 -> 118 | 0 |
| VQA-RAD (distributed split) | PubMedCLIP | 38.0 -> 37.8 | 37.4 -> 38.5 | -0.5 [-3.8, 2.7] | +0.7 [-3.1, 4.5] | 68 -> 117 | 0 |
| VQA-RAD (distributed split) | CLIP (OpenAI) | 36.3 -> 38.1 | 38.2 -> 38.2 | +1.8 [-1.7, 5.5] | +0.1 [-3.5, 3.7] | 85 -> 110 | 0 |
| VQA-RAD (distributed split) | SigLIP 2 | 36.1 -> 42.7 | 39.3 -> 38.9 | +3.2 [-1.4, 8.1] | -3.8 [-7.7, 0.0] | 64 -> 84 | 0 |
| VQA-Med 2019 | BiomedCLIP | 38.0 -> 38.0 | 62.9 -> 63.4 | +24.9 [20.9, 28.8] | +25.4 [21.4, 29.4] | 42 -> 66 | 0 |
| VQA-Med 2019 | PubMedCLIP | 38.3 -> 38.3 | 60.4 -> 60.6 | +22.1 [18.3, 26.0] | +22.4 [18.6, 26.2] | 42 -> 64 | 0 |
| VQA-Med 2019 | CLIP (OpenAI) | 37.7 -> 37.8 | 58.7 -> 58.6 | +21.1 [17.3, 24.9] | +20.8 [17.0, 24.6] | 75 -> 94 | 0 |
| VQA-Med 2019 | SigLIP 2 | 38.0 -> 37.8 | 60.2 -> 60.5 | +22.2 [18.5, 26.0] | +22.7 [18.9, 26.6] | 40 -> 69 | 0 |

Contrastive head minus multimodal head on SLAKE, standard -> longer: BiomedCLIP 0.0 [-0.8, 0.8] -> +0.1 [-0.6, 0.7]; PubMedCLIP +0.1 [-0.7, 0.8] -> +0.1 [-0.6, 0.8]; CLIP (OpenAI) +0.6 [-0.5, 1.8] -> +0.5 [-0.4, 1.4]; SigLIP 2 -0.1 [-0.9, 0.7] -> +0.3 [-0.3, 1.0].

## 11. Consistency with the first part of the project

The BiomedCLIP x SLAKE cell repeats step 2. Share of its test predictions (all seeds) that are identical to the stored predictions of step 2: image_only 100.00%, question_only 100.00%, multimodal 100.00%, contrastive 100.00%. Largest difference between the re-extracted and the stored BiomedCLIP embeddings: 0.0e+00.

## 12. Limits

- The probe is a small answer head on frozen, pooled embeddings. It shows what these embeddings make easy to read out, not what a fine-tuned or generative Med-VQA model would do.
- Scoring is exact match over the answers seen in training. A correct answer in other words counts as wrong, and so does every answer that never occurs in training.
- VQA-RAD is small (63 test images in one random split). No effect of the image is detectable there, which is not the same as showing that there is none.
- SLAKE is split by image, so near copies of test images are in training (sections 1 and 9), and the nearest-neighbour baseline without any training comes close to the trained head there.
- PathVQA repeats rows and holds conflicting reference answers (section 1); they are kept as distributed.
- The encoders differ in architecture as well as in training data (section 2).
- Whether any of the encoders saw images of these benchmarks during its own training is not known.
- Network sizes are chosen by the highest mean validation accuracy; of equal values the first in grid order is taken. The standard schedule stops some heads early (section 10).
