# A third answer head: attention over the patch tokens

The linear head and the MLP see one pooled vector per image. The attention head sees the encoder's patch tokens (196 per image; 49 for PubMedCLIP) and the question decides which patches it looks at (4 attention heads of 64 numbers, a learned vector per patch position). The attended vector and the question vector then go through an MLP whose size is chosen with the grid and rule of the MLP head. Encoders stay frozen. Values are test accuracy in percent, mean ± SD over 10 seeds; 95% intervals resample test images and training seeds.

All three heads use the longer schedule (up to 400 epochs, patience 40). MLP = the multimodal heads of step 7 with that schedule (cells_long); linear = step 10; question-only = the question-only MLP of cells_long, the reference for every gain from the image. The attention head and the MLP use the same learning rate (0.001) and the same grid for the size of their MLP (chosen under the longer schedule for the attention head, under the standard one for the MLP).

## 1. Accuracy of the three heads

| Dataset | Encoder | Question-only | Linear | MLP | Attention | Attention - MLP (95% CI) | Attention - linear (95% CI) | Gain from the image: MLP (95% CI) | Gain from the image: attention (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 55.6 ± 0.7 | 77.7 ± 0.5 | 83.1 ± 0.4 | 80.4 ± 0.9 | -2.6 [-3.9, -1.4] | +2.8 [0.9, 4.7] | +27.5 [24.7, 30.5] | +24.9 [22.1, 27.7] |
| SLAKE | PubMedCLIP | 55.2 ± 0.7 | 74.3 ± 0.6 | 79.9 ± 0.3 | 77.7 ± 1.0 | -2.2 [-3.8, -0.7] | +3.5 [1.6, 5.3] | +24.7 [22.2, 27.3] | +22.5 [20.1, 24.9] |
| SLAKE | CLIP (OpenAI) | 55.3 ± 0.5 | 73.0 ± 0.4 | 78.2 ± 0.5 | 77.0 ± 0.9 | -1.2 [-2.7, 0.5] | +4.1 [2.1, 6.1] | +22.8 [20.0, 25.7] | +21.7 [19.0, 24.4] |
| SLAKE | SigLIP 2 | 56.1 ± 0.5 | 73.9 ± 0.5 | 81.3 ± 0.4 | 78.2 ± 1.1 | -3.1 [-4.6, -1.6] | +4.4 [2.6, 6.2] | +25.3 [22.7, 27.9] | +22.1 [19.8, 24.6] |
| VQA-RAD | BiomedCLIP | 37.8 ± 1.4 | 36.8 ± 0.6 | 38.0 ± 0.7 | 36.7 ± 1.9 | -1.3 [-4.4, 1.7] | -0.1 [-3.6, 3.5] | +0.2 [-3.1, 3.4] | -1.1 [-4.7, 2.6] |
| VQA-RAD | PubMedCLIP | 40.9 ± 0.7 | 37.9 ± 0.5 | 37.4 ± 0.6 | 35.0 ± 1.8 | -2.4 [-6.0, 1.1] | -2.9 [-6.7, 0.9] | -3.5 [-7.6, 0.7] | -5.9 [-9.6, -2.3] |
| VQA-RAD | CLIP (OpenAI) | 36.7 ± 1.2 | 37.5 ± 1.1 | 37.9 ± 0.3 | 35.2 ± 1.8 | -2.7 [-6.8, 1.2] | -2.3 [-5.9, 1.1] | +1.2 [-2.0, 4.5] | -1.5 [-5.5, 2.4] |
| VQA-RAD | SigLIP 2 | 40.9 ± 0.7 | 38.9 ± 0.5 | 38.8 ± 0.6 | 36.8 ± 1.1 | -2.1 [-5.9, 1.6] | -2.1 [-5.9, 1.5] | -2.1 [-5.2, 1.0] | -4.2 [-7.7, -0.8] |
| PathVQA | BiomedCLIP | 48.1 ± 0.1 | 52.8 ± 0.1 | 59.2 ± 0.3 | 54.4 ± 0.6 | -4.8 [-5.6, -4.1] | +1.5 [0.6, 2.4] | +11.0 [9.8, 12.2] | +6.2 [5.0, 7.4] |
| PathVQA | PubMedCLIP | 48.8 ± 0.1 | 55.5 ± 0.2 | 58.3 ± 0.3 | 54.1 ± 0.5 | -4.2 [-5.0, -3.5] | -1.4 [-2.2, -0.6] | +9.5 [8.4, 10.6] | +5.3 [4.1, 6.5] |
| PathVQA | CLIP (OpenAI) | 48.9 ± 0.2 | 56.9 ± 0.1 | 59.7 ± 0.3 | 56.9 ± 0.3 | -2.8 [-3.4, -2.1] | 0.0 [-0.7, 0.8] | +10.8 [9.7, 11.9] | +8.0 [6.9, 9.1] |
| PathVQA | SigLIP 2 | 49.3 ± 0.1 | 57.6 ± 0.1 | 60.9 ± 0.2 | 57.5 ± 0.5 | -3.4 [-4.0, -2.7] | -0.1 [-0.9, 0.7] | +11.5 [10.5, 12.6] | +8.2 [7.1, 9.3] |
| VQA-Med 2019 | BiomedCLIP | 38.0 ± 0.5 | 61.1 ± 0.3 | 63.4 ± 0.6 | 61.8 ± 1.0 | -1.5 [-3.3, 0.2] | +0.8 [-1.7, 3.2] | +25.4 [21.4, 29.4] | +23.8 [20.1, 27.6] |
| VQA-Med 2019 | PubMedCLIP | 38.3 ± 0.6 | 59.2 ± 0.8 | 60.6 ± 0.6 | 59.2 ± 0.8 | -1.4 [-3.5, 0.6] | 0.0 [-2.4, 2.3] | +22.4 [18.6, 26.2] | +21.0 [17.4, 24.5] |
| VQA-Med 2019 | CLIP (OpenAI) | 37.8 ± 0.5 | 58.2 ± 0.8 | 58.6 ± 0.7 | 57.5 ± 1.2 | -1.0 [-3.3, 1.3] | -0.7 [-3.4, 2.0] | +20.8 [17.0, 24.6] | +19.7 [16.1, 23.4] |
| VQA-Med 2019 | SigLIP 2 | 37.8 ± 0.3 | 58.6 ± 0.7 | 60.5 ± 0.8 | 60.0 ± 1.6 | -0.4 [-2.6, 1.7] | +1.5 [-1.0, 4.0] | +22.7 [18.9, 26.6] | +22.3 [18.6, 26.0] |

## 2a. Questions whose answer is yes or no

| Dataset | Encoder | Questions / images | Question-only | Linear | MLP | Attention | Attention - MLP (95% CI) | Gain from the image: attention (95% CI) |
|---|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 355 / 96 | 69.5 ± 1.2 | 71.9 ± 0.9 | 87.9 ± 0.9 | 85.2 ± 1.4 | -2.6 [-4.9, -0.3] | +15.7 [11.8, 19.9] |
| SLAKE | PubMedCLIP | 355 / 96 | 68.8 ± 1.1 | 69.2 ± 0.8 | 85.0 ± 0.7 | 83.5 ± 1.5 | -1.5 [-3.8, 0.9] | +14.7 [11.0, 18.6] |
| SLAKE | CLIP (OpenAI) | 355 / 96 | 68.6 ± 1.6 | 68.1 ± 0.8 | 84.5 ± 0.7 | 82.0 ± 1.3 | -2.5 [-5.0, 0.0] | +13.4 [9.7, 17.2] |
| SLAKE | SigLIP 2 | 355 / 96 | 69.4 ± 0.6 | 67.2 ± 1.6 | 86.1 ± 1.1 | 83.2 ± 1.0 | -2.9 [-5.0, -0.9] | +13.7 [10.3, 17.4] |
| VQA-RAD | BiomedCLIP | 252 / 58 | 61.7 ± 2.4 | 58.1 ± 1.0 | 60.6 ± 1.2 | 60.2 ± 2.8 | -0.3 [-5.2, 4.6] | -1.5 [-7.7, 4.4] |
| VQA-RAD | PubMedCLIP | 252 / 58 | 66.8 ± 1.4 | 59.9 ± 0.8 | 60.3 ± 1.3 | 56.8 ± 2.8 | -3.5 [-8.8, 1.8] | -10.0 [-16.0, -4.2] |
| VQA-RAD | CLIP (OpenAI) | 252 / 58 | 59.4 ± 2.2 | 60.7 ± 1.4 | 60.0 ± 0.6 | 57.7 ± 2.7 | -2.3 [-9.1, 4.4] | -1.7 [-8.2, 4.9] |
| VQA-RAD | SigLIP 2 | 252 / 58 | 66.5 ± 1.1 | 61.2 ± 1.0 | 60.6 ± 1.0 | 58.4 ± 2.2 | -2.2 [-8.2, 3.6] | -8.1 [-13.8, -2.5] |
| PathVQA | BiomedCLIP | 3362 / 839 | 82.5 ± 0.2 | 74.1 ± 0.1 | 84.4 ± 0.3 | 79.0 ± 0.7 | -5.4 [-6.4, -4.5] | -3.5 [-4.6, -2.4] |
| PathVQA | PubMedCLIP | 3362 / 839 | 83.9 ± 0.2 | 81.0 ± 0.2 | 85.6 ± 0.3 | 81.4 ± 0.3 | -4.2 [-5.0, -3.4] | -2.5 [-3.6, -1.5] |
| PathVQA | CLIP (OpenAI) | 3362 / 839 | 84.0 ± 0.3 | 82.2 ± 0.2 | 87.1 ± 0.3 | 83.9 ± 0.6 | -3.2 [-4.0, -2.4] | 0.0 [-1.0, 1.0] |
| PathVQA | SigLIP 2 | 3362 / 839 | 84.9 ± 0.2 | 82.1 ± 0.2 | 87.5 ± 0.2 | 84.9 ± 0.6 | -2.5 [-3.3, -1.8] | +0.1 [-0.9, 1.0] |
| VQA-Med 2019 | BiomedCLIP | 64 / 64 | 60.5 ± 2.0 | 62.3 ± 1.7 | 81.4 ± 2.0 | 77.2 ± 2.6 | -4.2 [-9.1, 0.2] | +16.7 [5.9, 27.8] |
| VQA-Med 2019 | PubMedCLIP | 64 / 64 | 61.1 ± 1.7 | 65.0 ± 2.8 | 79.5 ± 2.0 | 78.0 ± 4.0 | -1.6 [-8.4, 5.3] | +16.9 [7.0, 27.0] |
| VQA-Med 2019 | CLIP (OpenAI) | 64 / 64 | 60.3 ± 2.0 | 60.6 ± 1.2 | 72.3 ± 2.8 | 72.2 ± 4.3 | -0.2 [-7.0, 6.6] | +11.9 [1.9, 22.3] |
| VQA-Med 2019 | SigLIP 2 | 64 / 64 | 60.8 ± 1.9 | 60.0 ± 2.4 | 79.5 ± 2.5 | 78.3 ± 2.8 | -1.2 [-6.1, 3.8] | +17.5 [7.5, 28.3] |

## 2b. Questions with any other answer

| Dataset | Encoder | Questions / images | Question-only | Linear | MLP | Attention | Attention - MLP (95% CI) | Gain from the image: attention (95% CI) |
|---|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 706 / 96 | 48.6 ± 0.8 | 80.6 ± 0.3 | 80.7 ± 0.5 | 78.0 ± 0.9 | -2.6 [-4.1, -1.3] | +29.4 [25.8, 33.3] |
| SLAKE | PubMedCLIP | 706 / 96 | 48.4 ± 0.7 | 76.8 ± 0.6 | 77.4 ± 0.4 | 74.8 ± 1.0 | -2.6 [-4.4, -0.8] | +26.4 [23.2, 29.8] |
| SLAKE | CLIP (OpenAI) | 706 / 96 | 48.7 ± 0.7 | 75.4 ± 0.4 | 75.0 ± 0.6 | 74.5 ± 1.1 | -0.5 [-2.4, 1.4] | +25.8 [22.2, 29.6] |
| SLAKE | SigLIP 2 | 706 / 96 | 49.3 ± 0.7 | 77.2 ± 0.6 | 78.9 ± 0.6 | 75.7 ± 1.2 | -3.2 [-5.2, -1.2] | +26.4 [23.2, 29.7] |
| VQA-RAD | BiomedCLIP | 193 / 54 | 6.6 ± 0.6 | 9.1 ± 1.0 | 8.7 ± 1.5 | 6.1 ± 1.0 | -2.6 [-5.0, -0.6] | -0.6 [-2.9, 1.9] |
| VQA-RAD | PubMedCLIP | 193 / 54 | 7.2 ± 1.2 | 9.2 ± 0.4 | 7.6 ± 0.5 | 6.5 ± 1.3 | -1.1 [-5.4, 2.7] | -0.6 [-3.3, 1.9] |
| VQA-RAD | CLIP (OpenAI) | 193 / 54 | 7.0 ± 0.4 | 7.3 ± 1.3 | 9.0 ± 0.4 | 5.8 ± 0.9 | -3.2 [-6.1, -0.6] | -1.2 [-3.7, 0.9] |
| VQA-RAD | SigLIP 2 | 193 / 54 | 7.6 ± 0.3 | 9.6 ± 0.3 | 10.4 ± 0.7 | 8.5 ± 1.3 | -1.9 [-4.8, 0.9] | +0.9 [-1.2, 2.9] |
| PathVQA | BiomedCLIP | 3357 / 849 | 13.8 ± 0.1 | 31.5 ± 0.2 | 33.9 ± 0.5 | 29.7 ± 0.8 | -4.2 [-5.3, -3.1] | +16.0 [13.9, 18.0] |
| PathVQA | PubMedCLIP | 3357 / 849 | 13.6 ± 0.1 | 29.9 ± 0.3 | 30.9 ± 0.4 | 26.7 ± 0.7 | -4.2 [-5.4, -3.1] | +13.0 [11.1, 15.0] |
| PathVQA | CLIP (OpenAI) | 3357 / 849 | 13.7 ± 0.1 | 31.4 ± 0.2 | 32.2 ± 0.3 | 29.8 ± 0.2 | -2.4 [-3.5, -1.3] | +16.1 [14.1, 18.0] |
| PathVQA | SigLIP 2 | 3357 / 849 | 13.7 ± 0.2 | 33.0 ± 0.2 | 34.2 ± 0.4 | 30.0 ± 0.6 | -4.2 [-5.3, -3.2] | +16.3 [14.3, 18.2] |
| VQA-Med 2019 | BiomedCLIP | 436 / 436 | 34.7 ± 0.5 | 60.9 ± 0.2 | 60.7 ± 0.4 | 59.6 ± 1.0 | -1.1 [-3.1, 0.8] | +24.9 [20.9, 28.9] |
| VQA-Med 2019 | PubMedCLIP | 436 / 436 | 34.9 ± 0.5 | 58.4 ± 0.8 | 57.9 ± 0.7 | 56.5 ± 0.8 | -1.4 [-3.6, 0.7] | +21.6 [17.7, 25.5] |
| VQA-Med 2019 | CLIP (OpenAI) | 436 / 436 | 34.5 ± 0.4 | 57.9 ± 0.8 | 56.6 ± 0.7 | 55.4 ± 1.2 | -1.2 [-3.6, 1.2] | +20.9 [16.9, 24.9] |
| VQA-Med 2019 | SigLIP 2 | 436 / 436 | 34.4 ± 0.4 | 58.4 ± 0.7 | 57.7 ± 0.8 | 57.4 ± 1.7 | -0.3 [-2.6, 2.0] | +23.0 [18.9, 27.2] |

## 3. Where does the attention head differ from the MLP?

Test questions grouped by how the same question was answered in training (training data only), as in section 7 of benchmark_summary.md. Values: MLP -> attention, and attention - MLP (95% CI); n = test questions.

| Dataset | Encoder | Training answers: always the same | Training answers: top answer 50 to 99% | Training answers: top answer below 50% | Question not in training set |
|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 81.9 -> 80.2, -1.7 [-4.7, 1.0] (n = 163) | 87.3 -> 84.3, -3.0 [-4.9, -1.1] (n = 508) | 83.0 -> 81.2, -1.8 [-3.6, -0.1] (n = 326) | 53.1 -> 47.0, -6.1 [-11.8, -0.7] (n = 64) |
| SLAKE | PubMedCLIP | 83.2 -> 80.0, -3.2 [-6.4, -0.2] (n = 163) | 83.3 -> 81.9, -1.4 [-3.7, 0.8] (n = 508) | 79.8 -> 77.2, -2.6 [-5.1, 0.0] (n = 326) | 46.1 -> 42.0, -4.1 [-11.8, 3.5] (n = 64) |
| SLAKE | CLIP (OpenAI) | 81.7 -> 80.2, -1.5 [-4.2, 1.2] (n = 163) | 82.1 -> 80.6, -1.5 [-3.7, 0.6] (n = 508) | 77.0 -> 77.1, +0.1 [-2.6, 2.9] (n = 326) | 44.2 -> 40.2, -4.1 [-11.0, 3.0] (n = 64) |
| SLAKE | SigLIP 2 | 84.0 -> 79.0, -5.0 [-8.4, -2.1] (n = 163) | 84.2 -> 82.1, -2.1 [-4.0, -0.2] (n = 508) | 81.1 -> 77.7, -3.4 [-6.4, -0.5] (n = 326) | 53.3 -> 48.1, -5.2 [-12.5, 2.4] (n = 64) |
| VQA-RAD | BiomedCLIP | 54.3 -> 49.8, -4.5 [-14.2, 4.8] (n = 47) | 58.4 -> 50.5, -7.9 [-24.5, 10.0] (n = 19) | 0.0 -> 0.0, 0.0 [0.0, 0.0] (n = 13) | 36.3 -> 35.7, -0.6 [-3.5, 2.4] (n = 366) |
| VQA-RAD | PubMedCLIP | 57.2 -> 51.5, -5.7 [-18.0, 5.9] (n = 47) | 48.9 -> 53.2, +4.2 [-5.8, 15.6] (n = 19) | 2.3 -> 1.5, -0.8 [-6.7, 3.1] (n = 13) | 35.5 -> 33.1, -2.4 [-6.3, 1.4] (n = 366) |
| VQA-RAD | CLIP (OpenAI) | 54.7 -> 55.7, +1.1 [-10.2, 11.5] (n = 47) | 54.7 -> 49.5, -5.3 [-27.0, 16.8] (n = 19) | 0.0 -> 0.0, 0.0 [0.0, 0.0] (n = 13) | 36.2 -> 33.0, -3.1 [-7.5, 1.0] (n = 366) |
| VQA-RAD | SigLIP 2 | 60.9 -> 55.5, -5.3 [-17.9, 7.5] (n = 47) | 41.6 -> 57.4, +15.8 [0.6, 35.0] (n = 19) | 7.7 -> 0.0, -7.7 [-25.0, 0.0] (n = 13) | 37.0 -> 34.6, -2.4 [-6.3, 1.3] (n = 366) |
| PathVQA | BiomedCLIP | 86.8 -> 80.3, -6.5 [-8.3, -4.8] (n = 1158) | 89.1 -> 83.6, -5.5 [-7.1, -4.0] (n = 966) | 40.4 -> 36.2, -4.1 [-5.5, -2.8] (n = 2394) | 51.9 -> 47.6, -4.3 [-5.3, -3.3] (n = 2201) |
| PathVQA | PubMedCLIP | 86.9 -> 80.4, -6.5 [-8.2, -4.9] (n = 1158) | 89.1 -> 83.3, -5.8 [-7.4, -4.1] (n = 966) | 36.6 -> 32.7, -4.0 [-5.4, -2.5] (n = 2394) | 53.2 -> 50.6, -2.6 [-3.6, -1.7] (n = 2201) |
| PathVQA | CLIP (OpenAI) | 87.9 -> 84.1, -3.8 [-5.1, -2.6] (n = 1158) | 90.4 -> 86.7, -3.8 [-5.1, -2.4] (n = 966) | 38.1 -> 35.9, -2.2 [-3.6, -0.8] (n = 2394) | 54.7 -> 52.2, -2.5 [-3.5, -1.6] (n = 2201) |
| PathVQA | SigLIP 2 | 87.5 -> 84.5, -3.0 [-4.2, -1.8] (n = 1158) | 90.3 -> 87.4, -3.0 [-4.3, -1.6] (n = 966) | 40.4 -> 36.0, -4.4 [-5.8, -3.1] (n = 2394) | 56.1 -> 53.5, -2.6 [-3.5, -1.7] (n = 2201) |
| VQA-Med 2019 | BiomedCLIP | 85.7 -> 82.1, -3.6 [-12.9, 0.0] (n = 14) | 87.2 -> 85.2, -2.1 [-5.3, 1.1] (n = 151) | 51.6 -> 50.5, -1.1 [-3.4, 1.0] (n = 333) | 65.0 -> 50.0, -15.0 [-50.0, 0.0] (n = 2) |
| VQA-Med 2019 | PubMedCLIP | 82.9 -> 77.9, -5.0 [-15.7, 2.1] (n = 14) | 84.8 -> 82.5, -2.4 [-6.4, 1.4] (n = 151) | 48.8 -> 47.9, -0.9 [-3.4, 1.6] (n = 333) | 55.0 -> 60.0, +5.0 [-10.0, 30.0] (n = 2) |
| VQA-Med 2019 | CLIP (OpenAI) | 80.0 -> 78.6, -1.4 [-8.6, 4.3] (n = 14) | 82.1 -> 79.7, -2.3 [-6.6, 1.8] (n = 151) | 47.1 -> 46.6, -0.5 [-3.4, 2.3] (n = 333) | 50.0 -> 55.0, +5.0 [0.0, 20.0] (n = 2) |
| VQA-Med 2019 | SigLIP 2 | 81.4 -> 80.0, -1.4 [-8.6, 1.4] (n = 14) | 85.1 -> 83.8, -1.3 [-4.8, 2.0] (n = 151) | 48.5 -> 48.5, 0.0 [-2.7, 2.8] (n = 333) | 50.0 -> 50.0, 0.0 [-20.0, 20.0] (n = 2) |

## 4. Pair test and the rule without training

Pair test: same question, two test images, two different correct answers; a pair counts only if both answers are right (section 5 of benchmark_summary.md). VQA-RAD has too few pairs to read. Nearest neighbour = the answer of the most similar training example, without training.

| Dataset | Encoder | Pair accuracy: MLP | Pair accuracy: attention | Attention - MLP, pair accuracy (95% CI) | Nearest neighbour | Attention - nearest neighbour (95% CI) |
|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 71.9 ± 0.7 [65.9, 77.6] | 68.1 ± 1.8 [63.1, 73.0] | -3.8 [-7.9, 0.5] | 79.5 | +1.0 [-0.8, 2.8] |
| SLAKE | PubMedCLIP | 63.7 ± 1.2 [58.4, 69.3] | 63.4 ± 1.6 [58.5, 68.5] | -0.3 [-3.7, 3.1] | 77.2 | +0.5 [-1.4, 2.5] |
| SLAKE | CLIP (OpenAI) | 63.8 ± 1.0 [58.1, 69.7] | 62.2 ± 1.6 [57.0, 67.7] | -1.7 [-5.3, 2.1] | 76.8 | +0.2 [-2.1, 2.6] |
| SLAKE | SigLIP 2 | 65.9 ± 1.1 [60.1, 71.8] | 63.6 ± 2.0 [58.4, 68.8] | -2.3 [-6.3, 1.6] | 79.2 | -1.0 [-3.2, 1.3] |
| VQA-RAD | BiomedCLIP | 13.1 ± 6.0 [0.0, 44.9] | 8.8 ± 8.5 [0.0, 26.0] | -4.3 [-32.5, 16.6] | 40.0 | -3.3 [-7.1, 0.5] |
| VQA-RAD | PubMedCLIP | 7.4 ± 3.6 [0.0, 31.6] | 3.6 ± 4.3 [0.0, 13.6] | -3.8 [-26.5, 7.4] | 34.4 | +0.6 [-3.4, 4.5] |
| VQA-RAD | CLIP (OpenAI) | 6.9 ± 0.0 [0.0, 31.3] | 5.5 ± 4.4 [0.0, 26.1] | -1.4 [-29.0, 23.8] | 33.3 | +1.9 [-2.5, 6.4] |
| VQA-RAD | SigLIP 2 | 5.5 ± 2.9 [0.0, 25.0] | 9.1 ± 7.7 [0.0, 29.6] | +3.6 [-15.9, 24.6] | 33.3 | +3.5 [0.3, 6.9] |
| PathVQA | BiomedCLIP | 23.0 ± 0.6 [20.0, 26.4] | 20.2 ± 1.0 [17.6, 23.2] | -2.8 [-4.7, -0.8] | 52.4 | +2.0 [0.8, 3.2] |
| PathVQA | PubMedCLIP | 19.7 ± 0.5 [17.0, 22.9] | 15.3 ± 0.9 [13.3, 17.4] | -4.5 [-6.7, -2.5] | 47.6 | +6.4 [5.2, 7.6] |
| PathVQA | CLIP (OpenAI) | 22.1 ± 0.8 [19.4, 25.2] | 20.1 ± 0.8 [17.2, 23.2] | -2.0 [-4.1, 0.1] | 51.8 | +5.1 [4.0, 6.2] |
| PathVQA | SigLIP 2 | 22.9 ± 0.4 [20.3, 25.7] | 21.3 ± 1.5 [18.5, 24.4] | -1.5 [-3.9, 1.3] | 53.4 | +4.1 [3.0, 5.1] |
| VQA-Med 2019 | BiomedCLIP | 44.5 ± 1.0 [35.2, 53.7] | 40.5 ± 2.1 [31.9, 49.1] | -4.0 [-9.1, 0.5] | 56.6 | +5.2 [2.2, 8.4] |
| VQA-Med 2019 | PubMedCLIP | 40.9 ± 1.2 [31.5, 50.2] | 39.0 ± 2.5 [30.8, 47.5] | -1.9 [-7.2, 3.4] | 55.2 | +4.0 [1.2, 6.9] |
| VQA-Med 2019 | CLIP (OpenAI) | 38.9 ± 1.4 [29.5, 48.1] | 35.3 ± 1.1 [27.1, 43.8] | -3.6 [-9.5, 1.9] | 50.6 | +6.9 [3.7, 10.3] |
| VQA-Med 2019 | SigLIP 2 | 40.7 ± 1.1 [31.4, 50.2] | 39.4 ± 2.8 [30.8, 48.2] | -1.3 [-5.7, 3.0] | 52.6 | +7.4 [4.1, 10.9] |

## 5. Training of the attention head

Runs at the limit = runs (of 10) whose best epoch is among the last 40 allowed. Validation accuracy: mean of the three tuning seeds at their best epoch, on the split that also stops training (optimistic).

| Dataset | Encoder | Patch tokens | MLP size chosen (hidden, depth, dropout) | Size of the MLP head of step 7 | Mean best epoch | Runs at the limit | Validation accuracy over the 8 sizes (lowest - highest) | Parameters: attention / MLP | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 196 | 1024, 1, 0.2 | 1024, 2, 0.5 | 72 | 0 | 81.7 - 83.4 | 1,655,644 / 2,455,900 | 11 |
| SLAKE | PubMedCLIP | 49 | 512, 1, 0.5 | 512, 2, 0.5 | 63 | 0 | 79.4 - 80.9 | 1,046,108 / 965,980 | 6 |
| SLAKE | CLIP (OpenAI) | 196 | 1024, 2, 0.5 | 1024, 2, 0.5 | 78 | 0 | 80.1 - 81.3 | 2,705,244 / 2,455,900 | 13 |
| SLAKE | SigLIP 2 | 196 | 512, 2, 0.5 | 1024, 1, 0.2 | 76 | 0 | 80.2 - 81.4 | 1,543,004 / 1,930,588 | 12 |
| VQA-RAD | BiomedCLIP | 196 | 512, 1, 0.5 | 1024, 1, 0.2 | 31 | 0 | 31.9 - 34.6 | 1,150,430 / 1,539,550 | 2 |
| VQA-RAD | PubMedCLIP | 49 | 512, 1, 0.2 | 512, 1, 0.2 | 26 | 0 | 31.3 - 34.0 | 1,112,798 / 770,014 | 1 |
| VQA-RAD | CLIP (OpenAI) | 196 | 512, 2, 0.5 | 1024, 1, 0.5 | 23 | 0 | 33.1 - 34.5 | 1,413,086 / 1,539,550 | 2 |
| VQA-RAD | SigLIP 2 | 196 | 512, 1, 0.5 | 1024, 1, 0.2 | 45 | 0 | 35.3 - 37.4 | 1,347,038 / 2,063,838 | 2 |
| PathVQA | BiomedCLIP | 196 | 1024, 2, 0.2 | 1024, 1, 0.5 | 75 | 0 | 54.2 - 55.6 | 5,785,369 / 4,486,425 | 62 |
| PathVQA | PubMedCLIP | 49 | 1024, 1, 0.5 | 1024, 1, 0.5 | 50 | 0 | 53.0 - 54.6 | 4,698,137 / 4,486,425 | 39 |
| PathVQA | CLIP (OpenAI) | 196 | 512, 1, 0.5 | 1024, 1, 0.5 | 122 | 0 | 56.0 - 57.6 | 2,625,305 / 4,486,425 | 58 |
| PathVQA | SigLIP 2 | 196 | 1024, 1, 0.2 | 1024, 1, 0.5 | 65 | 0 | 57.2 - 58.4 | 5,063,449 / 5,010,713 | 46 |
| VQA-Med 2019 | BiomedCLIP | 196 | 1024, 1, 0.5 | 512, 1, 0.5 | 24 | 0 | 62.8 - 64.4 | 3,019,919 / 1,386,127 | 52 |
| VQA-Med 2019 | PubMedCLIP | 49 | 1024, 1, 0.5 | 1024, 1, 0.5 | 27 | 0 | 59.2 - 60.1 | 2,982,287 / 2,770,575 | 39 |
| VQA-Med 2019 | CLIP (OpenAI) | 196 | 1024, 1, 0.5 | 1024, 1, 0.5 | 34 | 0 | 57.2 - 58.9 | 3,019,919 / 2,770,575 | 50 |
| VQA-Med 2019 | SigLIP 2 | 196 | 1024, 1, 0.5 | 512, 2, 0.5 | 43 | 0 | 59.5 - 60.3 | 3,347,599 / 1,910,927 | 49 |

## 6. Pooled vector + attended patches

The attention head differs from the MLP in two ways: it attends over the patch tokens, and it does not get the encoder's pooled image vector. The pooled + attention head keeps the attention part unchanged and gives the MLP on top the pooled image vector as well: MLP([attended vector, pooled image vector, question vector]). Same training, grid and rule as the attention head. Trained on SLAKE only.

| Dataset | Encoder | MLP | Attention | Pooled + attention | Pooled + attention - MLP (95% CI) | Pooled + attention - attention (95% CI) | Gain from the image: pooled + attention (95% CI) |
|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 83.1 ± 0.4 | 80.4 ± 0.9 | 80.7 ± 0.5 | -2.4 [-3.6, -1.2] | +0.3 [-0.8, 1.3] | +25.1 [22.4, 27.9] |
| SLAKE | PubMedCLIP | 79.9 ± 0.3 | 77.7 ± 1.0 | 77.6 ± 0.8 | -2.4 [-3.8, -0.9] | -0.2 [-1.4, 1.1] | +22.3 [19.9, 24.8] |
| SLAKE | CLIP (OpenAI) | 78.2 ± 0.5 | 77.0 ± 0.9 | 77.2 ± 0.6 | -1.0 [-2.4, 0.5] | +0.2 [-0.9, 1.4] | +21.9 [19.1, 24.7] |
| SLAKE | SigLIP 2 | 81.3 ± 0.4 | 78.2 ± 1.1 | 78.5 ± 1.1 | -2.8 [-4.2, -1.5] | +0.3 [-1.1, 1.6] | +22.4 [20.1, 24.8] |

By kind of answer (values: MLP / attention / pooled + attention, then pooled + attention - MLP).

| Dataset | Encoder | Yes/no | Yes/no: pooled + attention - MLP (95% CI) | Other answers | Other answers: pooled + attention - MLP (95% CI) |
|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 87.9 / 85.2 / 84.5 | -3.4 [-5.5, -1.3] | 80.7 / 78.0 / 78.8 | -1.9 [-3.4, -0.4] |
| SLAKE | PubMedCLIP | 85.0 / 83.5 / 84.1 | -0.8 [-3.3, 1.7] | 77.4 / 74.8 / 74.2 | -3.2 [-4.9, -1.5] |
| SLAKE | CLIP (OpenAI) | 84.5 / 82.0 / 82.8 | -1.6 [-4.1, 0.9] | 75.0 / 74.5 / 74.4 | -0.6 [-2.4, 1.2] |
| SLAKE | SigLIP 2 | 86.1 / 83.2 / 83.7 | -2.4 [-4.6, -0.2] | 78.9 / 75.7 / 75.9 | -3.0 [-4.8, -1.4] |

Pair test and training of the pooled + attention head (runs at the limit and validation accuracy as in section 5).

| Dataset | Encoder | Pair accuracy: pooled + attention | Pooled + attention - MLP, pair accuracy (95% CI) | MLP size chosen (hidden, depth, dropout) | Mean best epoch | Runs at the limit | Parameters: pooled + attention / attention / MLP | Minutes |
|---|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 68.0 ± 1.4 [63.0, 72.9] | -3.8 [-7.7, -0.2] | 1024, 2, 0.5 | 87 | 0 | 3,229,532 / 1,655,644 / 2,455,900 | 25 |
| SLAKE | PubMedCLIP | 63.8 ± 1.3 [58.7, 69.0] | 0.0 [-3.3, 3.5] | 512, 2, 0.2 | 72 | 0 | 1,570,908 / 1,046,108 / 965,980 | 9 |
| SLAKE | CLIP (OpenAI) | 61.6 ± 1.2 [56.0, 67.4] | -2.3 [-5.9, 1.4] | 1024, 2, 0.5 | 96 | 0 | 3,229,532 / 2,705,244 / 2,455,900 | 17 |
| SLAKE | SigLIP 2 | 63.7 ± 2.0 [58.5, 69.0] | -2.2 [-5.9, 1.1] | 1024, 2, 0.5 | 69 | 0 | 3,819,356 / 1,543,004 / 1,930,588 | 20 |

## 7. Limits

- The attention part has fixed sizes (256 numbers, 4 heads) and the learning rate of the MLP (0.001); only the size of the MLP on top is chosen on the validation split. Other choices could do better.
- The patch tokens come from the encoder's last layer, which already mixes information across the whole image. A patch token is therefore not a pure description of its own patch, and attention to a patch is not proof that the answer rests on what that patch shows.
- The two heads do not see the same image information. The MLP gets the encoder's pooled image vector: the class token (BiomedCLIP, CLIP, PubMedCLIP) or the attention pooling of SigLIP 2, passed through the encoder's projection where it has one; pooling and projection were trained together with the text encoder. The attention head gets only the patch tokens: no class token and none of the encoder's pooling or projection, which it has to replace with what it learns from the training questions (4,919 on SLAKE, 1,351 on VQA-RAD, 19,654 on PathVQA). Attention - MLP is therefore the effect of attention together with the loss of the pooled vector. Section 6 adds a head that gets both the pooled vector and the attended patches (SLAKE only), meant to separate the two.
- Section 5 gives the parameters of both heads (all parameters of the step-2 answer head counted, as built). Neither head has more parameters in every cell.
- The size of the MLP on top of the attention part was chosen under the longer schedule; the MLP heads of cells_long reuse the sizes chosen under the standard schedule. This favours the attention head.
- The tokens are stored as float16 (rounding at most the value given in features\token_info.json).
- Only the multimodal head is new. Its gain from the image is measured against the question-only MLP, a different kind of head; a negative gain (as for some encoders on VQA-RAD, and on the yes/no questions of PathVQA) can come from the difference between the heads rather than from the image.
- VQA-RAD is small (63 test images); its intervals are wide.
