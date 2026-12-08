# SLAKE (English) results, frozen BiomedCLIP + MLP

Test split: 1061 questions on 96 images. 10 training seeds; values are mean ± SD over seeds, in percent. 95% intervals resample test images and training seeds.

Definitions. Sensitivity = accuracy with the original image minus accuracy after the image is replaced (it is not recall). Macro-F1 is averaged over the 131 answer classes that occur in the test set. Validation accuracy is the value at the best epoch on the split that is also used for early stopping, so it is optimistic.

## 1. Baseline

| Model | Val. acc. (best epoch) | Test acc. | 95% CI | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|---|
| Majority answer | n/a | 16.5 ± 0.0 | [14.8, 18.2] | 0.2 ± 0.0 | 4.7 ± 0.0 |
| Question-prior lookup | n/a | 54.0 ± 0.0 | [51.2, 56.7] | 27.1 ± 0.0 | 50.3 ± 0.0 |
| Image-only MLP | 20.5 ± 0.3 | 18.1 ± 0.6 | [16.4, 19.7] | 0.7 ± 0.2 | 10.1 ± 0.8 |
| Question-only MLP | 58.7 ± 0.8 | 55.6 ± 0.7 | [52.8, 58.2] | 28.8 ± 1.5 | 51.3 ± 1.1 |
| Multimodal MLP | 83.7 ± 0.5 | 82.9 ± 0.7 | [81.0, 84.9] | 56.6 ± 1.7 | 82.7 ± 0.7 |
| Multimodal + contrastive (λ=0.1) | 83.8 ± 0.2 | 82.9 ± 0.6 | [80.9, 84.9] | 56.0 ± 0.9 | 82.5 ± 0.5 |

Differences in test accuracy (percentage points, same test items):

- Multimodal MLP minus Question-only MLP: +27.4 [24.5, 30.4]
- Multimodal MLP minus Image-only MLP: +64.9 [62.4, 67.3]
- Multimodal MLP minus Question-prior lookup: +28.9 [26.1, 31.9]
- Question-only MLP minus Question-prior lookup: +1.5 [-0.1, 3.2]
- Multimodal + contrastive (λ=0.1) minus Multimodal MLP: -0.0 [-0.8, 0.8]
- Multimodal + contrastive (λ=0.3) minus Multimodal MLP: -0.6 [-1.5, 0.3]
- Multimodal + contrastive (λ=1.0) minus Multimodal MLP: -0.3 [-1.3, 0.7]

## 2. Image replacement (every other test image of the same modality)

Each test question is paired with every other test image of its modality. The average over these pairs is the expected result of a random same-modality shuffle.

| Model | Acc. original | Acc. replaced | Sensitivity | 95% CI | Predictions changed |
|---|---|---|---|---|---|
| Image-only MLP | 18.1 ± 0.6 | 16.5 ± 0.7 | 1.6 ± 1.2 | [0.7, 2.5] | 24.1 ± 12.0 |
| Question-only MLP | 55.6 ± 0.7 | 55.6 ± 0.7 | 0.0 ± 0.0 | [0.0, 0.0] | 0.0 ± 0.0 |
| Multimodal MLP | 82.9 ± 0.7 | 60.3 ± 0.3 | 22.7 ± 0.5 | [18.9, 26.4] | 36.7 ± 0.6 |
| Multimodal + contrastive (λ=0.1) | 82.9 ± 0.6 | 60.3 ± 0.2 | 22.7 ± 0.6 | [18.9, 26.5] | 36.6 ± 0.5 |

Sensitivity on subsets of the replacement pairs:

| Model | New image's own answer is known (857 items) | Same body region (666 items) | Other body region (same 666 items) |
|---|---|---|---|
| Image-only MLP | 1.3 ± 0.8 | 1.5 ± 0.8 | 2.2 ± 1.7 |
| Question-only MLP | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Multimodal MLP | 20.7 ± 0.7 | 18.5 ± 0.8 | 38.5 ± 0.5 |
| Multimodal + contrastive (λ=0.1) | 20.8 ± 0.4 | 18.4 ± 0.6 | 38.3 ± 0.9 |

Ceiling: on the 857 items where SLAKE asks the same question of the replacement image, a model that always answered correctly for the image it is shown would have a sensitivity of 35.4, because many replacement images have the same answer.

What the model answers after replacement, split by the replacement image's own answer to the same question:

| Model | Same answer: still gives it | Different answer: keeps original | Different answer: gives new image's answer | Question not asked of new image: keeps original |
|---|---|---|---|---|
| Image-only MLP | 20.0 ± 0.7 | 14.4 ± 2.0 | 18.3 ± 1.6 | 16.6 ± 0.7 |
| Question-only MLP | 62.2 ± 0.6 | 40.7 ± 1.4 | 29.5 ± 0.5 | 55.6 ± 0.7 |
| Multimodal MLP | 91.4 ± 0.7 | 12.8 ± 0.8 | 74.2 ± 1.2 | 59.8 ± 0.3 |
| Multimodal + contrastive (λ=0.1) | 91.8 ± 0.6 | 13.0 ± 0.9 | 74.2 ± 1.0 | 59.8 ± 0.2 |

Pairs: 34577 in total; same answer 3584, different answer 2266, not asked 28727.

## 3. Contrastive variant vs. standard multimodal

All three contrastive weights are shown. On validation they were within noise of each other and of the standard model, so the weight used in the other sections (λ=0.1) is not a tuned choice.

| Model | Val. acc. (best epoch) | Test acc. | Macro-F1 | Sensitivity | Acc. diff. vs multimodal (95% CI) | Sensitivity diff. (95% CI) |
|---|---|---|---|---|---|---|
| Multimodal MLP | 83.7 ± 0.5 | 82.9 ± 0.7 | 56.6 ± 1.7 | 22.7 ± 0.5 |  |  |
| Multimodal + contrastive (λ=0.1) | 83.8 ± 0.2 | 82.9 ± 0.6 | 56.0 ± 0.9 | 22.7 ± 0.6 | -0.0 [-0.8, 0.8] | +0.0 [-0.7, 0.8] |
| Multimodal + contrastive (λ=0.3) | 84.2 ± 0.3 | 82.3 ± 0.6 | 55.9 ± 2.0 | 22.2 ± 0.7 | -0.6 [-1.5, 0.3] | -0.4 [-1.3, 0.5] |
| Multimodal + contrastive (λ=1.0) | 84.3 ± 0.5 | 82.6 ± 0.6 | 56.0 ± 2.4 | 22.3 ± 0.7 | -0.3 [-1.3, 0.7] | -0.3 [-1.4, 0.7] |

## 4. Question types (test accuracy; S = sensitivity to same-modality replacement)

| Group | n | Prior lookup | Question-only | Image-only | Multimodal | Contrastive (λ=0.1) | S multimodal | S contrastive |
|---|---|---|---|---|---|---|---|---|
| content: Abnormality | 150 | 57.3 | 58.8 ± 0.8 | 29.4 ± 9.9 | 73.9 ± 1.4 | 74.7 ± 1.4 | 14.5 | 15.7 |
| content: Color | 34 | 76.5 | 88.2 ± 3.1 | 2.1 ± 1.4 | 91.5 ± 1.7 | 88.2 ± 1.4 | 9.8 | 7.5 |
| content: KG (knowledge-based) | 148 | 53.4 | 56.8 ± 2.1 | 14.8 ± 0.2 | 74.6 ± 1.9 | 73.6 ± 1.9 | 19.2 | 18.2 |
| content: Modality | 108 | 50.0 | 45.9 ± 2.3 | 8.4 ± 2.2 | 99.3 ± 0.7 | 99.3 ± 0.4 | 11.4 | 11.2 |
| content: Organ | 253 | 58.1 | 59.9 ± 0.9 | 34.8 ± 2.2 | 88.0 ± 0.8 | 88.0 ± 0.6 | 30.5 | 30.4 |
| content: Plane | 58 | 70.7 | 71.4 ± 2.6 | 15.7 ± 3.1 | 98.6 ± 1.4 | 99.1 ± 1.5 | 1.2 | 1.4 |
| content: Position | 186 | 40.9 | 42.0 ± 2.4 | 7.2 ± 5.5 | 75.1 ± 0.9 | 75.1 ± 1.1 | 31.2 | 30.9 |
| content: Quantity | 52 | 57.7 | 54.0 ± 1.7 | 0.0 ± 0.0 | 76.7 ± 3.2 | 78.1 ± 2.7 | 18.5 | 19.2 |
| content: Shape | 7 | 71.4 | 44.3 ± 15.7 | 0.0 ± 0.0 | 57.1 ± 6.7 | 65.7 ± 12.0 | 19.9 | 28.0 |
| content: Size | 65 | 44.6 | 54.5 ± 1.1 | 8.2 ± 7.8 | 87.7 ± 1.5 | 87.2 ± 1.6 | 42.5 | 43.2 |
| content: all except KG | 913 | 54.1 | 55.4 ± 0.7 | 18.6 ± 0.7 | 84.3 ± 0.6 | 84.4 ± 0.5 | 23.2 | 23.4 |
| answer type: CLOSED | 416 | 66.1 | 67.0 ± 1.3 | 40.9 ± 5.6 | 86.1 ± 1.0 | 85.8 ± 1.1 | 20.0 | 19.8 |
| answer type: OPEN | 645 | 46.2 | 48.1 ± 0.7 | 3.3 ± 3.4 | 80.9 ± 0.7 | 81.1 ± 0.6 | 24.3 | 24.5 |
| prior: training answer for this question is correct | 565 | 100.0 | 90.1 ± 2.1 | 22.8 ± 1.1 | 94.9 ± 1.1 | 95.0 ± 0.5 | 16.6 | 16.7 |
| prior: training answer for this question is wrong | 432 | 0.0 | 12.7 ± 2.5 | 13.6 ± 1.7 | 71.6 ± 1.3 | 71.9 ± 1.2 | 31.1 | 31.3 |
| prior: question not in training set | 64 | 12.5 | 40.2 ± 2.8 | 6.9 ± 1.7 | 54.1 ± 2.6 | 50.3 ± 1.8 | 19.4 | 16.8 |
