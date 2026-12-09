# Ablation: the answer head without its hidden layer

The answer head of the benchmark is an MLP (one or two hidden layers). Here the question-only and the multimodal head are trained again as ONE linear layer from the embeddings to the answer scores. Everything else is unchanged: frozen embeddings, the training code of step 2, 10 seeds, exact-match scoring. Values are test accuracy in percent, mean ± SD over 10 seeds; 95% intervals resample test images and training seeds.

Both kinds of head use the longer schedule (up to 400 epochs, patience 40). MLP = the heads of step 7 with that schedule (section 10 of benchmark_summary.md). The learning rate of the linear head is chosen on the validation split from 0.001, 0.003, 0.01, 0.03; where the largest value wins, 0.1 and then 0.3 are tried as well (section 4). The MLP heads keep their learning rate of 0.001 and have their size chosen instead.

Why a linear layer is a meaningful comparison. With one linear layer on [image embedding, question embedding] the score of every answer is a part that depends only on the image plus a part that depends only on the question. The question can narrow down the kind of answer and the image can pick among them. For a yes/no question the head compares the score of "yes" with the score of "no", and the image part of that comparison is the same whatever is asked. The image can therefore only push every yes/no question about it the same way; it cannot support yes for one question and no for another. A hidden layer removes that restriction.

What this does and does not imply. The image can still move all yes/no answers of one image together, so a gain of exactly zero is not implied; how much is left is a result (section 2a). The same restriction holds between any two answers, not only yes and no; the tables show what it costs for each kind of answer. And a hidden layer is not the only way around it: a rule that is not a sum of an image part and a question part, such as the nearest-neighbour rule, is not restricted either (section 3).

## 1. All test questions

| Dataset | Encoder | Question-only: linear | Question-only: MLP | Multimodal: linear | Multimodal: MLP | Hidden layer adds, multimodal (95% CI) | Hidden layer adds, question-only (95% CI) | Gain from the image: linear (95% CI) | Gain from the image: MLP (95% CI) | Difference of the two gains (95% CI) |
|---|---|---|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 55.6 ± 0.6 | 55.6 ± 0.7 | 77.7 ± 0.5 | 83.1 ± 0.4 | +5.4 [3.5, 7.4] | 0.0 [-1.1, 1.1] | +22.1 [19.2, 25.1] | +27.5 [24.7, 30.5] | +5.4 [3.4, 7.4] |
| SLAKE | PubMedCLIP | 55.0 ± 0.7 | 55.2 ± 0.7 | 74.3 ± 0.6 | 79.9 ± 0.3 | +5.7 [3.9, 7.5] | +0.2 [-0.9, 1.3] | +19.3 [16.7, 21.9] | +24.7 [22.2, 27.3] | +5.4 [3.5, 7.5] |
| SLAKE | CLIP (OpenAI) | 55.5 ± 0.5 | 55.3 ± 0.5 | 73.0 ± 0.4 | 78.2 ± 0.5 | +5.2 [3.3, 7.1] | -0.2 [-1.3, 0.8] | +17.4 [15.0, 20.0] | +22.8 [20.0, 25.7] | +5.4 [3.4, 7.4] |
| SLAKE | SigLIP 2 | 55.4 ± 0.4 | 56.1 ± 0.5 | 73.9 ± 0.5 | 81.3 ± 0.4 | +7.5 [5.9, 9.1] | +0.6 [-0.4, 1.6] | +18.4 [15.9, 21.0] | +25.3 [22.7, 27.9] | +6.8 [5.0, 8.7] |
| VQA-RAD | BiomedCLIP | 37.9 ± 1.5 | 37.8 ± 1.4 | 36.8 ± 0.6 | 38.0 ± 0.7 | +1.2 [-0.9, 3.4] | 0.0 [-2.5, 2.8] | -1.0 [-4.1, 2.1] | +0.2 [-3.1, 3.4] | +1.2 [-2.2, 4.6] |
| VQA-RAD | PubMedCLIP | 40.6 ± 0.4 | 40.9 ± 0.7 | 37.9 ± 0.5 | 37.4 ± 0.6 | -0.5 [-2.7, 1.6] | +0.3 [-1.6, 2.2] | -2.7 [-6.8, 1.5] | -3.5 [-7.6, 0.7] | -0.8 [-3.4, 1.8] |
| VQA-RAD | CLIP (OpenAI) | 37.0 ± 0.6 | 36.7 ± 1.2 | 37.5 ± 1.1 | 37.9 ± 0.3 | +0.4 [-2.7, 3.2] | -0.3 [-2.6, 1.9] | +0.5 [-2.3, 3.6] | +1.2 [-2.0, 4.5] | +0.7 [-2.8, 4.1] |
| VQA-RAD | SigLIP 2 | 39.3 ± 0.8 | 40.9 ± 0.7 | 38.9 ± 0.5 | 38.8 ± 0.6 | 0.0 [-1.4, 1.4] | +1.6 [-0.4, 3.8] | -0.5 [-3.6, 2.7] | -2.1 [-5.2, 1.0] | -1.6 [-3.9, 0.5] |
| PathVQA | BiomedCLIP | 43.9 ± 0.2 | 48.1 ± 0.1 | 52.8 ± 0.1 | 59.2 ± 0.3 | +6.3 [5.5, 7.2] | +4.3 [3.5, 5.0] | +9.0 [7.9, 10.1] | +11.0 [9.8, 12.2] | +2.1 [1.2, 2.9] |
| PathVQA | PubMedCLIP | 47.1 ± 0.3 | 48.8 ± 0.1 | 55.5 ± 0.2 | 58.3 ± 0.3 | +2.8 [2.1, 3.5] | +1.7 [1.1, 2.2] | +8.4 [7.4, 9.4] | +9.5 [8.4, 10.6] | +1.1 [0.4, 1.8] |
| PathVQA | CLIP (OpenAI) | 47.7 ± 0.1 | 48.9 ± 0.2 | 56.9 ± 0.1 | 59.7 ± 0.3 | +2.8 [2.2, 3.4] | +1.1 [0.6, 1.7] | +9.2 [8.2, 10.2] | +10.8 [9.7, 11.9] | +1.6 [0.9, 2.4] |
| PathVQA | SigLIP 2 | 47.7 ± 0.1 | 49.3 ± 0.1 | 57.6 ± 0.1 | 60.9 ± 0.2 | +3.3 [2.7, 3.9] | +1.6 [1.1, 2.2] | +9.9 [8.9, 10.9] | +11.5 [10.5, 12.6] | +1.7 [1.0, 2.4] |
| VQA-Med 2019 | BiomedCLIP | 38.1 ± 0.2 | 38.0 ± 0.5 | 61.1 ± 0.3 | 63.4 ± 0.6 | +2.3 [0.3, 4.4] | -0.1 [-1.2, 1.1] | +23.0 [19.0, 27.2] | +25.4 [21.4, 29.4] | +2.4 [0.2, 4.7] |
| VQA-Med 2019 | PubMedCLIP | 37.9 ± 0.3 | 38.3 ± 0.6 | 59.2 ± 0.8 | 60.6 ± 0.6 | +1.4 [-0.6, 3.4] | +0.4 [-0.5, 1.3] | +21.3 [17.6, 25.1] | +22.4 [18.6, 26.2] | +1.1 [-1.1, 3.2] |
| VQA-Med 2019 | CLIP (OpenAI) | 37.8 ± 0.4 | 37.8 ± 0.5 | 58.2 ± 0.8 | 58.6 ± 0.7 | +0.4 [-1.5, 2.2] | 0.0 [-0.9, 0.9] | +20.4 [16.6, 24.3] | +20.8 [17.0, 24.6] | +0.4 [-1.7, 2.4] |
| VQA-Med 2019 | SigLIP 2 | 37.8 ± 0.4 | 37.8 ± 0.3 | 58.6 ± 0.7 | 60.5 ± 0.8 | +1.9 [-0.4, 4.3] | 0.0 [-0.9, 0.8] | +20.8 [17.0, 24.7] | +22.7 [18.9, 26.6] | +1.9 [-0.5, 4.4] |

Difference of the two gains = gain from the image with the MLP minus gain from the image with the linear head. It equals what the hidden layer adds to the multimodal head minus what it adds to the question-only head.

## 2a. Questions whose answer is yes or no

| Dataset | Encoder | Questions / images | Question-only: linear | Question-only: MLP | Multimodal: linear | Multimodal: MLP | Hidden layer adds, multimodal (95% CI) | Hidden layer adds, question-only (95% CI) | Gain from the image: linear (95% CI) | Gain from the image: MLP (95% CI) | Difference of the two gains (95% CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 355 / 96 | 69.1 ± 0.5 | 69.5 ± 1.2 | 71.9 ± 0.9 | 87.9 ± 0.9 | +16.0 [11.8, 20.1] | +0.4 [-1.7, 2.5] | +2.8 [-0.1, 6.0] | +18.4 [14.2, 22.7] | +15.6 [11.5, 19.6] |
| SLAKE | PubMedCLIP | 355 / 96 | 68.5 ± 1.5 | 68.8 ± 1.1 | 69.2 ± 0.8 | 85.0 ± 0.7 | +15.7 [11.6, 19.8] | +0.3 [-1.7, 2.3] | +0.7 [-2.3, 3.5] | +16.1 [12.4, 20.0] | +15.4 [11.2, 20.0] |
| SLAKE | CLIP (OpenAI) | 355 / 96 | 68.8 ± 1.0 | 68.6 ± 1.6 | 68.1 ± 0.8 | 84.5 ± 0.7 | +16.4 [12.5, 20.3] | -0.1 [-1.9, 1.8] | -0.7 [-3.1, 1.6] | +15.8 [12.0, 19.8] | +16.5 [12.5, 20.7] |
| SLAKE | SigLIP 2 | 355 / 96 | 68.2 ± 0.6 | 69.4 ± 0.6 | 67.2 ± 1.6 | 86.1 ± 1.1 | +18.9 [15.2, 22.6] | +1.2 [-0.5, 2.9] | -1.0 [-4.2, 2.1] | +16.7 [12.7, 20.7] | +17.7 [13.8, 21.6] |
| VQA-RAD | BiomedCLIP | 252 / 58 | 61.3 ± 2.6 | 61.7 ± 2.4 | 58.1 ± 1.0 | 60.6 ± 1.2 | +2.5 [-0.6, 6.0] | +0.5 [-3.9, 5.3] | -3.2 [-8.3, 1.7] | -1.2 [-7.1, 4.3] | +2.0 [-3.8, 7.6] |
| VQA-RAD | PubMedCLIP | 252 / 58 | 66.5 ± 0.9 | 66.8 ± 1.4 | 59.9 ± 0.8 | 60.3 ± 1.3 | +0.4 [-2.9, 3.6] | +0.3 [-2.7, 3.2] | -6.6 [-13.2, -0.1] | -6.5 [-13.2, 0.1] | +0.1 [-3.9, 4.0] |
| VQA-RAD | CLIP (OpenAI) | 252 / 58 | 59.5 ± 1.0 | 59.4 ± 2.2 | 60.7 ± 1.4 | 60.0 ± 0.6 | -0.7 [-5.8, 3.9] | -0.1 [-4.1, 3.9] | +1.2 [-3.7, 6.4] | +0.6 [-4.9, 6.0] | -0.6 [-6.8, 5.3] |
| VQA-RAD | SigLIP 2 | 252 / 58 | 64.9 ± 1.4 | 66.5 ± 1.1 | 61.2 ± 1.0 | 60.6 ± 1.0 | -0.6 [-2.9, 1.6] | +1.6 [-1.6, 5.3] | -3.7 [-8.7, 1.5] | -5.9 [-10.7, -1.0] | -2.2 [-6.1, 1.4] |
| PathVQA | BiomedCLIP | 3362 / 839 | 74.0 ± 0.3 | 82.5 ± 0.2 | 74.1 ± 0.1 | 84.4 ± 0.3 | +10.3 [8.9, 11.7] | +8.5 [7.2, 9.9] | +0.1 [-0.7, 1.0] | +1.9 [0.9, 2.9] | +1.8 [0.5, 3.1] |
| PathVQA | PubMedCLIP | 3362 / 839 | 80.7 ± 0.3 | 83.9 ± 0.2 | 81.0 ± 0.2 | 85.6 ± 0.3 | +4.6 [3.6, 5.6] | +3.2 [2.1, 4.3] | +0.3 [-0.5, 1.1] | +1.7 [0.8, 2.5] | +1.4 [0.3, 2.4] |
| PathVQA | CLIP (OpenAI) | 3362 / 839 | 81.6 ± 0.1 | 84.0 ± 0.3 | 82.2 ± 0.2 | 87.1 ± 0.3 | +4.9 [3.9, 5.9] | +2.3 [1.3, 3.4] | +0.6 [-0.2, 1.4] | +3.1 [2.3, 4.0] | +2.5 [1.4, 3.7] |
| PathVQA | SigLIP 2 | 3362 / 839 | 81.6 ± 0.3 | 84.9 ± 0.2 | 82.1 ± 0.2 | 87.5 ± 0.2 | +5.4 [4.5, 6.3] | +3.3 [2.3, 4.3] | +0.5 [-0.2, 1.2] | +2.6 [1.8, 3.5] | +2.1 [1.1, 3.1] |
| VQA-Med 2019 | BiomedCLIP | 64 / 64 | 60.2 ± 0.8 | 60.5 ± 2.0 | 62.3 ± 1.7 | 81.4 ± 2.0 | +19.1 [7.8, 30.8] | +0.3 [-7.5, 7.5] | +2.2 [-6.1, 10.5] | +20.9 [9.7, 32.3] | +18.8 [6.9, 31.6] |
| VQA-Med 2019 | PubMedCLIP | 64 / 64 | 60.5 ± 1.5 | 61.1 ± 1.7 | 65.0 ± 2.8 | 79.5 ± 2.0 | +14.5 [4.2, 25.2] | +0.6 [-2.2, 3.7] | +4.5 [-3.8, 13.3] | +18.4 [8.6, 29.1] | +13.9 [3.6, 24.7] |
| VQA-Med 2019 | CLIP (OpenAI) | 64 / 64 | 60.5 ± 1.5 | 60.3 ± 2.0 | 60.6 ± 1.2 | 72.3 ± 2.8 | +11.7 [2.7, 21.1] | -0.2 [-4.5, 3.7] | +0.2 [-7.3, 7.3] | +12.0 [1.6, 22.5] | +11.9 [2.2, 22.3] |
| VQA-Med 2019 | SigLIP 2 | 64 / 64 | 60.2 ± 1.5 | 60.8 ± 1.9 | 60.0 ± 2.4 | 79.5 ± 2.5 | +19.5 [9.4, 30.0] | +0.6 [-3.3, 4.4] | -0.2 [-7.2, 6.7] | +18.8 [8.4, 29.5] | +18.9 [8.0, 30.5] |

## 2b. Questions with any other answer

| Dataset | Encoder | Questions / images | Question-only: linear | Question-only: MLP | Multimodal: linear | Multimodal: MLP | Hidden layer adds, multimodal (95% CI) | Hidden layer adds, question-only (95% CI) | Gain from the image: linear (95% CI) | Gain from the image: MLP (95% CI) | Difference of the two gains (95% CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 706 / 96 | 48.8 ± 0.8 | 48.6 ± 0.8 | 80.6 ± 0.3 | 80.7 ± 0.5 | +0.1 [-1.5, 1.8] | -0.2 [-1.5, 1.1] | +31.8 [27.9, 35.9] | +32.1 [28.5, 36.0] | +0.3 [-1.7, 2.4] |
| SLAKE | PubMedCLIP | 706 / 96 | 48.2 ± 0.6 | 48.4 ± 0.7 | 76.8 ± 0.6 | 77.4 ± 0.4 | +0.6 [-1.0, 2.2] | +0.2 [-1.0, 1.4] | +28.6 [25.1, 32.3] | +29.0 [25.5, 32.7] | +0.4 [-1.4, 2.2] |
| SLAKE | CLIP (OpenAI) | 706 / 96 | 48.9 ± 0.5 | 48.7 ± 0.7 | 75.4 ± 0.4 | 75.0 ± 0.6 | -0.4 [-2.1, 1.2] | -0.2 [-1.7, 1.2] | +26.6 [23.1, 30.3] | +26.4 [22.5, 30.3] | -0.2 [-2.3, 1.9] |
| SLAKE | SigLIP 2 | 706 / 96 | 49.0 ± 0.6 | 49.3 ± 0.7 | 77.2 ± 0.6 | 78.9 ± 0.6 | +1.7 [0.4, 3.1] | +0.3 [-0.9, 1.5] | +28.2 [24.8, 31.7] | +29.6 [26.1, 33.2] | +1.4 [-0.5, 3.3] |
| VQA-RAD | BiomedCLIP | 193 / 54 | 7.3 ± 0.4 | 6.6 ± 0.6 | 9.1 ± 1.0 | 8.7 ± 1.5 | -0.5 [-2.6, 1.4] | -0.7 [-2.3, 0.8] | +1.8 [-1.5, 5.3] | +2.0 [-0.4, 4.9] | +0.2 [-2.2, 2.6] |
| VQA-RAD | PubMedCLIP | 193 / 54 | 6.8 ± 0.3 | 7.2 ± 1.2 | 9.2 ± 0.4 | 7.6 ± 0.5 | -1.6 [-3.9, 0.2] | +0.3 [-1.7, 2.3] | +2.4 [-0.9, 6.6] | +0.5 [-3.4, 4.7] | -1.9 [-5.1, 0.8] |
| VQA-RAD | CLIP (OpenAI) | 193 / 54 | 7.6 ± 0.3 | 7.0 ± 0.4 | 7.3 ± 1.3 | 9.0 ± 0.4 | +1.7 [-1.4, 5.2] | -0.6 [-1.9, 0.5] | -0.3 [-2.6, 1.9] | +2.0 [-0.9, 5.2] | +2.3 [-1.1, 5.8] |
| VQA-RAD | SigLIP 2 | 193 / 54 | 6.0 ± 0.6 | 7.6 ± 0.3 | 9.6 ± 0.3 | 10.4 ± 0.7 | +0.8 [-0.4, 2.2] | +1.7 [-0.4, 3.9] | +3.7 [1.0, 6.8] | +2.8 [0.1, 6.0] | -0.9 [-3.1, 1.1] |
| PathVQA | BiomedCLIP | 3357 / 849 | 13.7 ± 0.1 | 13.8 ± 0.1 | 31.5 ± 0.2 | 33.9 ± 0.5 | +2.3 [1.4, 3.3] | 0.0 [-0.3, 0.3] | +17.8 [15.8, 19.8] | +20.1 [18.0, 22.2] | +2.3 [1.4, 3.3] |
| PathVQA | PubMedCLIP | 3357 / 849 | 13.5 ± 0.5 | 13.6 ± 0.1 | 29.9 ± 0.3 | 30.9 ± 0.4 | +1.0 [0.1, 1.9] | +0.2 [-0.2, 0.6] | +16.4 [14.5, 18.3] | +17.3 [15.3, 19.3] | +0.8 [-0.1, 1.9] |
| PathVQA | CLIP (OpenAI) | 3357 / 849 | 13.7 ± 0.1 | 13.7 ± 0.1 | 31.4 ± 0.2 | 32.2 ± 0.3 | +0.7 [-0.1, 1.5] | 0.0 [-0.4, 0.3] | +17.7 [15.8, 19.6] | +18.5 [16.5, 20.5] | +0.8 [-0.1, 1.6] |
| PathVQA | SigLIP 2 | 3357 / 849 | 13.8 ± 0.2 | 13.7 ± 0.2 | 33.0 ± 0.2 | 34.2 ± 0.4 | +1.2 [0.4, 2.1] | 0.0 [-0.4, 0.3] | +19.2 [17.4, 21.1] | +20.5 [18.5, 22.5] | +1.2 [0.3, 2.2] |
| VQA-Med 2019 | BiomedCLIP | 436 / 436 | 34.8 ± 0.2 | 34.7 ± 0.5 | 60.9 ± 0.2 | 60.7 ± 0.4 | -0.1 [-1.7, 1.4] | -0.1 [-0.9, 0.7] | +26.1 [21.7, 30.6] | +26.0 [21.9, 30.3] | 0.0 [-1.8, 1.7] |
| VQA-Med 2019 | PubMedCLIP | 436 / 436 | 34.6 ± 0.3 | 34.9 ± 0.5 | 58.4 ± 0.8 | 57.9 ± 0.7 | -0.5 [-2.1, 1.1] | +0.3 [-0.6, 1.4] | +23.8 [19.7, 28.0] | +23.0 [18.9, 27.3] | -0.8 [-2.7, 1.0] |
| VQA-Med 2019 | CLIP (OpenAI) | 436 / 436 | 34.5 ± 0.6 | 34.5 ± 0.4 | 57.9 ± 0.8 | 56.6 ± 0.7 | -1.3 [-2.9, 0.3] | 0.0 [-0.8, 0.9] | +23.4 [19.1, 27.8] | +22.0 [17.9, 26.2] | -1.3 [-3.1, 0.5] |
| VQA-Med 2019 | SigLIP 2 | 436 / 436 | 34.5 ± 0.4 | 34.4 ± 0.4 | 58.4 ± 0.7 | 57.7 ± 0.8 | -0.7 [-2.8, 1.4] | -0.1 [-1.0, 0.7] | +23.9 [19.7, 28.1] | +23.3 [19.1, 27.5] | -0.6 [-2.8, 1.7] |

The two groups are defined by the reference answer of the test question. The intervals resample test images (second number of the third column), not questions.

## 3. Against two rules without training

Per-question lookup = the most frequent training answer for exactly this question. Nearest neighbour = the answer of the most similar training example (image similarity + question similarity). Both are the rules of benchmark_summary.md. The last column is the MLP of the main benchmark tables, trained with the standard schedule.

All test questions:

| Dataset | Encoder | Per-question lookup | Nearest neighbour | Multimodal: linear | Multimodal: MLP | Linear - nearest neighbour (95% CI) | MLP - nearest neighbour (95% CI) | Multimodal: MLP, standard schedule |
|---|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 54.0 | 79.5 | 77.7 ± 0.5 | 83.1 ± 0.4 | -1.8 [-4.1, 0.6] | +3.6 [1.8, 5.4] | 82.9 ± 0.7 |
| SLAKE | PubMedCLIP | 54.0 | 77.2 | 74.3 ± 0.6 | 79.9 ± 0.3 | -2.9 [-5.2, -0.6] | +2.8 [0.8, 4.7] | 79.7 ± 0.6 |
| SLAKE | CLIP (OpenAI) | 54.0 | 76.8 | 73.0 ± 0.4 | 78.2 ± 0.5 | -3.9 [-6.5, -1.1] | +1.4 [-0.9, 3.6] | 77.5 ± 0.6 |
| SLAKE | SigLIP 2 | 54.0 | 79.2 | 73.9 ± 0.5 | 81.3 ± 0.4 | -5.3 [-7.6, -3.0] | +2.1 [0.2, 4.1] | 80.6 ± 0.7 |
| VQA-RAD | BiomedCLIP | 32.8 | 40.0 | 36.8 ± 0.6 | 38.0 ± 0.7 | -3.2 [-7.7, 1.3] | -2.0 [-5.6, 1.8] | 38.5 ± 1.1 |
| VQA-RAD | PubMedCLIP | 32.8 | 34.4 | 37.9 ± 0.5 | 37.4 ± 0.6 | +3.5 [-0.3, 7.4] | +3.1 [-0.9, 7.0] | 37.3 ± 1.4 |
| VQA-RAD | CLIP (OpenAI) | 32.8 | 33.3 | 37.5 ± 1.1 | 37.9 ± 0.3 | +4.2 [-0.5, 9.0] | +4.6 [0.0, 9.2] | 37.1 ± 1.4 |
| VQA-RAD | SigLIP 2 | 32.8 | 33.3 | 38.9 ± 0.5 | 38.8 ± 0.6 | +5.6 [1.3, 10.1] | +5.6 [1.5, 9.8] | 39.3 ± 0.7 |
| PathVQA | BiomedCLIP | 40.8 | 52.4 | 52.8 ± 0.1 | 59.2 ± 0.3 | +0.5 [-0.8, 1.7] | +6.8 [5.7, 7.9] | 58.8 ± 0.3 |
| PathVQA | PubMedCLIP | 40.8 | 47.6 | 55.5 ± 0.2 | 58.3 ± 0.3 | +7.8 [6.6, 9.0] | +10.6 [9.5, 11.8] | 57.8 ± 0.2 |
| PathVQA | CLIP (OpenAI) | 40.8 | 51.8 | 56.9 ± 0.1 | 59.7 ± 0.3 | +5.1 [3.9, 6.3] | +7.9 [6.8, 9.0] | 59.2 ± 0.2 |
| PathVQA | SigLIP 2 | 40.8 | 53.4 | 57.6 ± 0.1 | 60.9 ± 0.2 | +4.1 [3.0, 5.3] | +7.4 [6.4, 8.5] | 60.4 ± 0.5 |
| VQA-Med 2019 | BiomedCLIP | 37.8 | 56.6 | 61.1 ± 0.3 | 63.4 ± 0.6 | +4.5 [1.0, 8.0] | +6.8 [3.8, 9.8] | 62.9 ± 0.6 |
| VQA-Med 2019 | PubMedCLIP | 37.8 | 55.2 | 59.2 ± 0.8 | 60.6 ± 0.6 | +4.0 [0.9, 7.2] | +5.4 [2.8, 8.2] | 60.4 ± 0.8 |
| VQA-Med 2019 | CLIP (OpenAI) | 37.8 | 50.6 | 58.2 ± 0.8 | 58.6 ± 0.7 | +7.6 [4.1, 11.2] | +8.0 [4.8, 11.3] | 58.7 ± 0.8 |
| VQA-Med 2019 | SigLIP 2 | 37.8 | 52.6 | 58.6 ± 0.7 | 60.5 ± 0.8 | +6.0 [2.5, 9.4] | +7.9 [4.6, 11.3] | 60.2 ± 1.0 |

Questions whose answer is yes or no:

| Dataset | Encoder | Per-question lookup | Nearest neighbour | Multimodal: linear | Multimodal: MLP | Linear - nearest neighbour (95% CI) | MLP - nearest neighbour (95% CI) | Multimodal: MLP, standard schedule |
|---|---|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 70.7 | 84.2 | 71.9 ± 0.9 | 87.9 ± 0.9 | -12.3 [-16.8, -7.7] | +3.7 [0.4, 7.1] | 87.6 ± 1.1 |
| SLAKE | PubMedCLIP | 70.7 | 83.4 | 69.2 ± 0.8 | 85.0 ± 0.7 | -14.1 [-18.9, -9.5] | +1.6 [-2.1, 5.3] | 84.9 ± 0.6 |
| SLAKE | CLIP (OpenAI) | 70.7 | 83.4 | 68.1 ± 0.8 | 84.5 ± 0.7 | -15.3 [-20.4, -10.1] | +1.1 [-2.0, 4.1] | 82.6 ± 1.9 |
| SLAKE | SigLIP 2 | 70.7 | 86.5 | 67.2 ± 1.6 | 86.1 ± 1.1 | -19.3 [-23.3, -15.2] | -0.4 [-3.7, 3.0] | 84.3 ± 1.3 |
| VQA-RAD | BiomedCLIP | 56.3 | 63.5 | 58.1 ± 1.0 | 60.6 ± 1.2 | -5.4 [-13.3, 2.1] | -2.9 [-9.8, 3.5] | 61.7 ± 1.4 |
| VQA-RAD | PubMedCLIP | 56.3 | 52.8 | 59.9 ± 0.8 | 60.3 ± 1.3 | +7.1 [0.5, 13.3] | +7.5 [0.7, 14.2] | 60.5 ± 1.3 |
| VQA-RAD | CLIP (OpenAI) | 56.3 | 52.8 | 60.7 ± 1.4 | 60.0 ± 0.6 | +7.9 [-0.2, 16.1] | +7.2 [-0.1, 14.1] | 60.1 ± 0.7 |
| VQA-RAD | SigLIP 2 | 56.3 | 51.6 | 61.2 ± 1.0 | 60.6 ± 1.0 | +9.6 [3.0, 16.4] | +9.0 [2.7, 15.4] | 61.2 ± 1.2 |
| PathVQA | BiomedCLIP | 68.1 | 71.0 | 74.1 ± 0.1 | 84.4 ± 0.3 | +3.1 [1.1, 5.0] | +13.4 [11.8, 14.9] | 84.2 ± 0.3 |
| PathVQA | PubMedCLIP | 68.1 | 66.6 | 81.0 ± 0.2 | 85.6 ± 0.3 | +14.4 [12.7, 16.1] | +19.0 [17.6, 20.5] | 85.3 ± 0.2 |
| PathVQA | CLIP (OpenAI) | 68.1 | 72.5 | 82.2 ± 0.2 | 87.1 ± 0.3 | +9.8 [8.1, 11.4] | +14.6 [13.2, 16.0] | 86.8 ± 0.4 |
| PathVQA | SigLIP 2 | 68.1 | 75.1 | 82.1 ± 0.2 | 87.5 ± 0.2 | +6.9 [5.3, 8.5] | +12.3 [10.9, 13.7] | 87.0 ± 0.4 |
| VQA-Med 2019 | BiomedCLIP | 59.4 | 71.9 | 62.3 ± 1.7 | 81.4 ± 2.0 | -9.5 [-21.9, 3.1] | +9.5 [0.6, 18.9] | 81.1 ± 2.1 |
| VQA-Med 2019 | PubMedCLIP | 59.4 | 70.3 | 65.0 ± 2.8 | 79.5 ± 2.0 | -5.3 [-18.4, 7.7] | +9.2 [0.6, 18.3] | 79.2 ± 2.0 |
| VQA-Med 2019 | CLIP (OpenAI) | 59.4 | 65.6 | 60.6 ± 1.2 | 72.3 ± 2.8 | -5.0 [-17.5, 6.9] | +6.7 [-4.2, 17.2] | 73.0 ± 2.8 |
| VQA-Med 2019 | SigLIP 2 | 59.4 | 70.3 | 60.0 ± 2.4 | 79.5 ± 2.5 | -10.3 [-24.1, 3.1] | +9.2 [-1.1, 20.0] | 77.2 ± 3.1 |

Where the nearest-neighbour rule is as good as the MLP, the comparison with the linear head shows what a head that only adds an image part to a question part cannot do. It does not show that the hidden layer does more than copy the answer of the most similar training example.

## 4. Training of the linear head

Runs at the limit = runs (of 10) whose best epoch is among the last 40 allowed. Validation accuracy: mean of the three tuning seeds, each at its best epoch on the split that also stops training, so these values are optimistic.

| Dataset | Encoder | Learning rate chosen: question-only / multimodal | Mean best epoch: question-only / multimodal | Runs at the limit: question-only / multimodal | Validation accuracy by learning rate, question-only head | Validation accuracy by learning rate, multimodal head |
|---|---|---|---|---|---|---|
| SLAKE | BiomedCLIP | 0.01 / 0.003 | 64 / 104 | 0 / 0 | 0.001: 57.4, 0.003: 58.5, 0.01: 58.6, 0.03: 58.0 | 0.001: 74.5, 0.003: 74.9, 0.01: 74.8, 0.03: 74.7 |
| SLAKE | PubMedCLIP | 0.01 / 0.01 | 60 / 68 | 0 / 0 | 0.001: 57.7, 0.003: 58.2, 0.01: 59.3, 0.03: 58.8 | 0.001: 74.3, 0.003: 75.3, 0.01: 75.7, 0.03: 75.7 |
| SLAKE | CLIP (OpenAI) | 0.01 / 0.01 | 65 / 70 | 0 / 0 | 0.001: 58.2, 0.003: 58.5, 0.01: 59.3, 0.03: 58.7 | 0.001: 74.9, 0.003: 75.1, 0.01: 75.2, 0.03: 74.8 |
| SLAKE | SigLIP 2 | 0.01 / 0.03 | 70 / 70 | 0 / 0 | 0.001: 58.0, 0.003: 58.7, 0.01: 59.2, 0.03: 58.9 | 0.001: 73.8, 0.003: 74.1, 0.01: 74.8, 0.03: 75.1, 0.1: 74.1 |
| VQA-RAD | BiomedCLIP | 0.1 / 0.1 | 23 / 42 | 0 / 0 | 0.001: 28.6, 0.003: 30.7, 0.01: 31.5, 0.03: 32.7, 0.1: 33.5, 0.3: 33.2 | 0.001: 31.4, 0.003: 33.9, 0.01: 36.0, 0.03: 37.2, 0.1: 37.7, 0.3: 37.1 |
| VQA-RAD | PubMedCLIP | 0.1 / 0.1 | 36 / 38 | 0 / 0 | 0.001: 29.6, 0.003: 32.8, 0.01: 34.4, 0.03: 35.0, 0.1: 36.5, 0.3: 36.5 | 0.001: 28.3, 0.003: 35.3, 0.01: 35.8, 0.03: 36.7, 0.1: 36.8, 0.3: 36.7 |
| VQA-RAD | CLIP (OpenAI) | 0.1 / 0.3 | 42 / 36 | 0 / 0 | 0.001: 30.3, 0.003: 31.1, 0.01: 33.1, 0.03: 34.4, 0.1: 35.2, 0.3: 34.9 | 0.001: 32.3, 0.003: 33.3, 0.01: 33.5, 0.03: 35.3, 0.1: 36.0, 0.3: 36.4 |
| VQA-RAD | SigLIP 2 | 0.1 / 0.03 | 44 / 78 | 0 / 0 | 0.001: 30.7, 0.003: 31.0, 0.01: 36.1, 0.03: 36.3, 0.1: 36.4, 0.3: 36.3 | 0.001: 37.2, 0.003: 37.1, 0.01: 40.1, 0.03: 40.3, 0.1: 39.7 |
| PathVQA | BiomedCLIP | 0.01 / 0.003 | 61 / 81 | 0 / 0 | 0.001: 42.7, 0.003: 42.9, 0.01: 43.1, 0.03: 42.7 | 0.001: 52.7, 0.003: 52.9, 0.01: 52.8, 0.03: 52.0 |
| PathVQA | PubMedCLIP | 0.03 / 0.003 | 49 / 191 | 0 / 0 | 0.001: 46.0, 0.003: 46.2, 0.01: 46.4, 0.03: 46.5, 0.1: 45.8 | 0.001: 55.0, 0.003: 55.4, 0.01: 55.3, 0.03: 55.0 |
| PathVQA | CLIP (OpenAI) | 0.01 / 0.003 | 73 / 197 | 0 / 0 | 0.001: 46.2, 0.003: 46.4, 0.01: 46.7, 0.03: 46.6 | 0.001: 56.9, 0.003: 57.2, 0.01: 57.2, 0.03: 56.6 |
| PathVQA | SigLIP 2 | 0.01 / 0.01 | 46 / 70 | 0 / 0 | 0.001: 47.0, 0.003: 47.2, 0.01: 47.3, 0.03: 47.2 | 0.001: 58.2, 0.003: 58.2, 0.01: 58.3, 0.03: 57.7 |
| VQA-Med 2019 | BiomedCLIP | 0.003 / 0.001 | 41 / 110 | 0 / 0 | 0.001: 35.5, 0.003: 35.6, 0.01: 35.6, 0.03: 35.4 | 0.001: 63.3, 0.003: 63.2, 0.01: 63.0, 0.03: 62.2 |
| VQA-Med 2019 | PubMedCLIP | 0.01 / 0.01 | 25 / 63 | 0 / 0 | 0.001: 35.6, 0.003: 35.6, 0.01: 35.7, 0.03: 35.4 | 0.001: 59.4, 0.003: 59.9, 0.01: 60.0, 0.03: 59.7 |
| VQA-Med 2019 | CLIP (OpenAI) | 0.03 / 0.003 | 29 / 130 | 0 / 0 | 0.001: 35.4, 0.003: 35.6, 0.01: 35.6, 0.03: 35.7, 0.1: 35.1 | 0.001: 57.8, 0.003: 58.5, 0.01: 58.5, 0.03: 58.3 |
| VQA-Med 2019 | SigLIP 2 | 0.01 / 0.01 | 24 / 60 | 0 / 0 | 0.001: 35.6, 0.003: 35.7, 0.01: 35.7, 0.03: 35.5 | 0.001: 59.3, 0.003: 59.9, 0.01: 60.0, 0.03: 59.7 |

How the rule for the learning rate came about. A first run tried only the four values 0.001, 0.003, 0.01, 0.03 (log: logs\linear_head.log). Every VQA-RAD head then chose the largest of them, so 0.1 and 0.3 were added and all cells were trained again. The test accuracies of the first run had been seen when the rule was extended.

Heads whose learning rate changed, test accuracy first run -> final: VQA-RAD / BiomedCLIP / question-only 38.6 -> 37.9; VQA-RAD / BiomedCLIP / multimodal 37.0 -> 36.8; VQA-RAD / PubMedCLIP / question-only 42.2 -> 40.6; VQA-RAD / PubMedCLIP / multimodal 38.1 -> 37.9; VQA-RAD / CLIP (OpenAI) / question-only 38.2 -> 37.0; VQA-RAD / CLIP (OpenAI) / multimodal 37.7 -> 37.5; VQA-RAD / SigLIP 2 / question-only 40.5 -> 39.3.

## 5. Limits

- The two kinds of head are not tuned in the same way: the MLP has its size chosen (8 settings, learning rate 0.001), the linear head has its learning rate chosen (4 values, up to 6 where the largest wins). Each is chosen on the validation split with the same three tuning seeds. The MLP sizes were chosen with the standard schedule and reused for the longer one; the learning rate of the linear head was chosen with the longer schedule.
- The MLP differs from the linear head in more than one hidden layer: it uses dropout (0.2 or 0.5), and 7 of 16 question-only and 4 of 16 multimodal heads have two hidden layers.
- The intervals cover test images and training seeds, not the choice of learning rate or network size. On VQA-RAD the choice of learning rate alone moved the test accuracy of a linear head by up to 1.6 points (section 4), as much as the differences between the heads there.
- Many intervals are shown and none is adjusted for their number. One interval that just excludes 0, or just includes it, is weak evidence.
- For 1 linear head the largest learning rate tried (0.3) is the one chosen (VQA-RAD / CLIP (OpenAI) / multimodal), so a still larger value was not ruled out.
- The linear head is one linear layer on the two embeddings put side by side. Other heads without a hidden layer are possible, for example one that first multiplies the two embeddings; they are not tested, so the result is about this head.
- The nearest-neighbour rule needs no training and no hidden layer and is not restricted like the linear head (section 3). The ablation shows what the linear head cannot do, not that the MLP has learned more than such a rule.
- Only the question-only and the multimodal head are repeated, not the image-only head and not the contrastive head.
- VQA-RAD is small (63 test images); its intervals are wide.
- As everywhere in this benchmark, the encoders are frozen and give one embedding per image and per question. The comparison shows what the hidden layer adds on top of these embeddings, not what a larger fusion module on patch-level features would add.
