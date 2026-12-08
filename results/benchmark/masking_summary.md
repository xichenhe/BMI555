# Grounding by masking (SLAKE test split)

223 of 1061 test questions name a region that has a box in their image. 14 of them belong to the 6 image-region combinations that were left out because a control box of the same size did not fit, and 1 has a correct answer outside the training vocabulary, so 208 questions are analysed (131 image-region combinations on 75 images). The masked boxes cover 4.3% of the image on average (median 2.3%); 29 of the 131 regions are smaller than one 16 x 16 patch of the 224-pixel input, and 62 are smaller than one 32 x 32 patch (the patch size of PubMedCLIP).

Probability = the probability the answer head gives to the correct answer, in percent. Drop = original minus masked. Gap = drop when the named region is masked minus drop when a control region is masked. Values are mean ± SD over 10 seeds; intervals resample test images and seeds. Main analysis: the boxes are filled with the mean colour of the image, and control = the average over 20 random placements. Sections 7 and 8 show how far the result depends on these choices.

## 1. Questions that name the masked region

| Encoder | Model | Items | Probability original | Drop: region masked | Drop: control masked | Gap (95% CI) | Answer changes: region | Answer changes: control | Change gap 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| BiomedCLIP | Multimodal | 208 | 63.0 ± 1.6 | 3.1 ± 0.7 | 2.4 ± 0.5 | 0.7 ± 0.7 [-1.6, 3.1] | 19.7 ± 3.0 | 15.8 ± 1.5 | [0.5, 7.7] |
| BiomedCLIP | Multimodal + contrastive | 208 | 62.2 ± 1.4 | 2.7 ± 0.8 | 1.9 ± 0.4 | 0.8 ± 0.9 [-1.5, 3.1] | 21.0 ± 2.2 | 16.0 ± 1.2 | [1.3, 9.0] |
| PubMedCLIP | Multimodal | 208 | 55.6 ± 1.6 | 5.5 ± 0.9 | 1.6 ± 0.4 | 3.9 ± 0.7 [1.7, 6.1] | 17.4 ± 1.7 | 13.6 ± 1.5 | [0.3, 7.4] |
| PubMedCLIP | Multimodal + contrastive | 208 | 55.6 ± 1.8 | 7.0 ± 0.8 | 2.0 ± 0.3 | 5.0 ± 0.6 [2.4, 7.9] | 18.7 ± 2.0 | 14.0 ± 1.8 | [0.8, 9.0] |
| CLIP (OpenAI) | Multimodal | 208 | 53.2 ± 2.8 | 3.5 ± 0.5 | 2.2 ± 0.3 | 1.3 ± 0.3 [-0.3, 2.8] | 12.7 ± 2.0 | 12.7 ± 1.8 | [-2.8, 2.8] |
| CLIP (OpenAI) | Multimodal + contrastive | 208 | 54.7 ± 3.0 | 3.2 ± 0.6 | 2.2 ± 0.5 | 1.0 ± 0.2 [-0.9, 2.9] | 13.8 ± 2.0 | 13.1 ± 1.3 | [-2.3, 3.6] |
| SigLIP 2 | Multimodal | 208 | 57.5 ± 1.6 | 2.1 ± 0.3 | -0.3 ± 0.2 | 2.3 ± 0.2 [0.8, 4.2] | 17.3 ± 1.5 | 14.5 ± 1.3 | [-0.3, 6.2] |
| SigLIP 2 | Multimodal + contrastive | 208 | 56.0 ± 2.2 | 2.5 ± 0.5 | -0.1 ± 0.3 | 2.6 ± 0.4 [0.9, 4.5] | 16.0 ± 2.7 | 13.4 ± 1.8 | [-0.3, 5.9] |

Accuracy on the same questions (multimodal):

| Encoder | Original | Region masked | Control masked | Control - region, 95% CI |
|---|---|---|---|---|
| BiomedCLIP | 67.2 ± 1.6 | 63.4 ± 1.1 | 64.1 ± 0.8 | [-2.5, 4.0] |
| PubMedCLIP | 63.2 ± 2.2 | 55.5 ± 2.3 | 60.9 ± 1.5 | [2.1, 8.8] |
| CLIP (OpenAI) | 60.3 ± 1.5 | 56.1 ± 1.8 | 57.0 ± 1.4 | [-1.5, 3.3] |
| SigLIP 2 | 63.6 ± 2.5 | 62.0 ± 1.6 | 62.6 ± 1.1 | [-1.8, 2.9] |

## 2. Is the effect specific to the question? (multimodal)

The same masked images, shown with the other questions about the same image.

| Encoder | Gap, questions that name the region | Other questions (n) | Gap, other questions (95% CI) | Difference (95% CI) |
|---|---|---|---|---|
| BiomedCLIP | 0.7 ± 0.7 | 756 | 1.1 ± 0.3 [0.3, 1.9] | -0.4 [-2.6, 1.9] |
| PubMedCLIP | 3.9 ± 0.7 | 756 | 1.0 ± 0.2 [0.2, 1.9] | +2.9 [0.7, 5.2] |
| CLIP (OpenAI) | 1.3 ± 0.3 | 756 | 0.7 ± 0.1 [0.1, 1.3] | +0.6 [-1.0, 2.2] |
| SigLIP 2 | 2.3 ± 0.2 | 756 | 0.6 ± 0.1 [-0.1, 1.3] | +1.7 [0.1, 3.6] |

## 3. "Does the picture contain X?" (correct answer yes, X is the masked region; multimodal)

| Encoder | Items | Says no: original | Says no: X masked | Says no: control masked | Difference 95% CI |
|---|---|---|---|---|---|
| BiomedCLIP | 31 | 18.1 ± 5.3 | 18.1 ± 5.5 | 14.1 ± 3.9 | [-3.9, 12.3] |
| PubMedCLIP | 31 | 22.9 ± 4.9 | 40.6 ± 6.7 | 25.3 ± 4.8 | [5.3, 26.4] |
| CLIP (OpenAI) | 31 | 25.5 ± 6.0 | 32.3 ± 5.0 | 30.9 ± 5.3 | [-5.0, 8.4] |
| SigLIP 2 | 31 | 31.9 ± 8.4 | 23.2 ± 3.7 | 25.2 ± 3.3 | [-10.9, 4.7] |

## 4. Where the region is named (multimodal gap)

| Encoder | Named in the question (n) | Gap (95% CI) | Named only in the answer (n) | Gap (95% CI) |
|---|---|---|---|---|
| BiomedCLIP | 136 | 0.0 ± 0.9 [-2.9, 2.9] | 72 | 1.9 ± 0.9 [-1.4, 6.1] |
| PubMedCLIP | 136 | 4.2 ± 0.9 [1.8, 6.7] | 72 | 3.3 ± 0.5 [0.6, 6.9] |
| CLIP (OpenAI) | 136 | 1.4 ± 0.3 [-0.5, 3.3] | 72 | 1.0 ± 0.8 [-1.8, 4.0] |
| SigLIP 2 | 136 | 2.9 ± 0.3 [1.1, 4.8] | 72 | 1.3 ± 0.4 [-2.1, 5.3] |

## 5. Does the size of the masked region matter? (multimodal gap)

| Encoder | Larger regions (n, mean share of the image) | Gap (95% CI) | Smaller regions (n, mean share) | Gap (95% CI) |
|---|---|---|---|---|
| BiomedCLIP | 104, 9.7% | 0.7 ± 1.0 [-2.9, 4.9] | 104, 1.0% | 0.6 ± 0.7 [-1.5, 3.0] |
| PubMedCLIP | 104, 9.7% | 7.6 ± 1.3 [3.4, 12.3] | 104, 1.0% | 0.2 ± 0.3 [-1.0, 1.4] |
| CLIP (OpenAI) | 104, 9.7% | 1.3 ± 0.4 [-1.7, 4.0] | 104, 1.0% | 1.3 ± 0.6 [0.0, 2.8] |
| SigLIP 2 | 104, 9.7% | 3.1 ± 0.5 [0.1, 7.1] | 104, 1.0% | 1.6 ± 0.3 [0.1, 3.2] |

## 6. Checks

| Encoder | Contrastive gap minus multimodal gap (95% CI) | Retrained heads identical to step 7 | Image embedding moved, mean colour fill: region / control | Image embedding moved, black fill: region / control | Image embedding moved, mid-grey fill: region / control |
|---|---|---|---|---|---|
| BiomedCLIP | +0.1 [-0.9, 1.1] | 100.00% | 0.092 / 0.060 | 0.087 / 0.049 | 0.083 / 0.057 |
| PubMedCLIP | +1.2 [0.3, 2.2] | 100.00% | 0.033 / 0.027 | 0.034 / 0.028 | 0.028 / 0.023 |
| CLIP (OpenAI) | -0.3 [-1.1, 0.5] | 100.00% | 0.027 / 0.023 | 0.031 / 0.024 | 0.024 / 0.020 |
| SigLIP 2 | +0.3 [-0.3, 0.8] | 100.00% | 0.026 / 0.021 | 0.026 / 0.022 | 0.023 / 0.018 |

Image embedding moved = 1 - cosine similarity between the masked and the original image.

Share of non-black pixels: 93% in the named boxes, 88% in the control boxes. Control placements for which the non-black rule was dropped: 414 of 2620.

## 7. How robust is the gap? (multimodal)

What the boxes are filled with. The same control placements are used for every fill.

| Encoder | Gap, mean colour fill | Gap, black fill | Gap, mid-grey fill | Difference to other questions, mean colour fill | Difference to other questions, black fill | Difference to other questions, mid-grey fill |
|---|---|---|---|---|---|---|
| BiomedCLIP | 0.7 [-1.6, 3.1] | 5.3 [2.8, 8.0] | 1.1 [-1.1, 3.4] | -0.4 [-2.6, 1.9] | +3.3 [1.1, 5.7] | +0.7 [-1.5, 3.0] |
| PubMedCLIP | 3.9 [1.7, 6.1] | 4.7 [2.0, 7.6] | 2.3 [0.7, 4.0] | +2.9 [0.7, 5.2] | +3.9 [1.1, 6.8] | +1.9 [0.1, 3.8] |
| CLIP (OpenAI) | 1.3 [-0.3, 2.8] | 0.8 [-0.8, 2.3] | 1.0 [-0.5, 2.4] | +0.6 [-1.0, 2.2] | +0.6 [-1.1, 2.1] | +0.1 [-1.6, 1.6] |
| SigLIP 2 | 2.3 [0.8, 4.2] | 2.7 [0.8, 4.7] | 2.5 [0.7, 4.3] | +1.7 [0.1, 3.6] | +2.0 [0.2, 4.0] | +1.6 [-0.3, 3.4] |

Accuracy on the questions that name the region, region masked / control masked (95% CI of control minus region):

| Encoder | mean colour fill | black fill | mid-grey fill |
|---|---|---|---|
| BiomedCLIP | 63.4 / 64.1 [-2.5, 4.0] | 59.0 / 65.7 [3.4, 10.1] | 63.3 / 64.2 [-2.1, 4.1] |
| PubMedCLIP | 55.5 / 60.9 [2.1, 8.8] | 54.8 / 61.1 [2.3, 10.7] | 58.6 / 61.7 [0.4, 5.9] |
| CLIP (OpenAI) | 56.1 / 57.0 [-1.5, 3.3] | 57.3 / 57.2 [-2.2, 2.2] | 56.6 / 56.7 [-2.3, 2.5] |
| SigLIP 2 | 62.0 / 62.6 [-1.8, 2.9] | 61.1 / 63.0 [-0.8, 4.9] | 60.9 / 62.2 [-1.6, 4.0] |

Where the control boxes are put. The 20 control placements are 4 independent blocks of 5. Gap with each block alone (mean-colour fill):

| Encoder | Block 1 | Block 2 | Block 3 | Block 4 |
|---|---|---|---|---|
| BiomedCLIP | 0.8 [-1.4, 3.2] | 0.9 [-1.5, 3.4] | 0.7 [-1.7, 3.1] | 0.3 [-2.0, 2.8] |
| PubMedCLIP | 3.9 [1.8, 6.2] | 3.9 [1.6, 6.2] | 3.6 [1.5, 5.8] | 4.1 [2.0, 6.4] |
| CLIP (OpenAI) | 1.1 [-0.5, 2.7] | 1.3 [-0.5, 2.9] | 1.6 [0.1, 3.1] | 1.2 [-0.3, 2.6] |
| SigLIP 2 | 2.4 [0.8, 4.3] | 2.2 [0.5, 4.0] | 2.5 [0.8, 4.3] | 2.3 [0.6, 4.2] |

Difference to the other questions with each block alone:

| Encoder | Block 1 | Block 2 | Block 3 | Block 4 |
|---|---|---|---|---|
| BiomedCLIP | -0.1 [-2.2, 2.1] | -0.2 [-2.5, 2.1] | -0.4 [-2.7, 1.9] | -0.8 [-3.0, 1.6] |
| PubMedCLIP | +3.1 [0.9, 5.4] | +2.9 [0.6, 5.3] | +2.6 [0.5, 4.9] | +3.1 [0.9, 5.5] |
| CLIP (OpenAI) | +0.5 [-1.1, 2.1] | +0.6 [-1.2, 2.4] | +0.9 [-0.7, 2.5] | +0.4 [-1.1, 1.9] |
| SigLIP 2 | +1.9 [0.2, 3.8] | +1.5 [-0.2, 3.4] | +1.9 [0.1, 3.8] | +1.7 [-0.1, 3.7] |

Parts of the questions (mean-colour fill). Covering a region cannot make the answer "no" wrong, so the first column leaves those questions out. The liver is by far the most frequent region, but its questions come from few images. n = questions / images.

| Encoder | Without questions whose answer is no (n) | Gap (95% CI) | Liver (n) | Gap (95% CI) | All other regions (n) | Gap (95% CI) |
|---|---|---|---|---|---|---|
| BiomedCLIP | 200 / 74 | 1.0 [-1.4, 3.7] | 47 / 13 | -1.2 [-5.3, 4.0] | 161 / 69 | 1.2 [-1.2, 3.8] |
| PubMedCLIP | 200 / 74 | 4.2 [1.8, 6.8] | 47 / 13 | 11.1 [3.5, 21.6] | 161 / 69 | 1.8 [0.4, 3.2] |
| CLIP (OpenAI) | 200 / 74 | 1.6 [-0.1, 3.2] | 47 / 13 | 3.7 [-0.6, 8.4] | 161 / 69 | 0.6 [-1.0, 2.2] |
| SigLIP 2 | 200 / 74 | 2.5 [0.7, 4.6] | 47 / 13 | 5.7 [0.4, 14.8] | 161 / 69 | 1.4 [0.0, 2.8] |

In how many of these checks does the 95% interval exclude 0?

| Encoder | Gap: fills (of 3) | Gap: control blocks (of 4) | Difference to other questions: fills (of 3) | Difference to other questions: control blocks (of 4) | Accuracy, control minus region: fills (of 3) |
|---|---|---|---|---|---|
| BiomedCLIP | 1 | 0 | 1 | 0 | 1 |
| PubMedCLIP | 3 | 4 | 3 | 4 | 3 |
| CLIP (OpenAI) | 0 | 1 | 0 | 0 | 0 |
| SigLIP 2 | 3 | 4 | 2 | 2 | 0 |

An interval that ends within about 0.1 of zero can fall on the other side with a different bootstrap seed, so a count can differ by one (several intervals of SigLIP 2 are that close).

## 8. Limits of this test

- The effects are small. With the named region covered, the heads still answer 55 to 63% of these questions correctly (60 to 67% on the original images).
- Named and control boxes are not alike in brightness (mean grey level 124 of 255 in the named boxes, 109 in the control boxes), so a fill does not change both by the same amount. Mean absolute change of the pixel values, named / control boxes: mean colour fill 86 / 79; black fill 124 / 109; mid-grey fill 44 / 56. A gap that shows only under the fill that changes the named boxes most, compared with the control boxes, can come from this difference and not from what the region shows. Encoders whose gap interval excludes 0: mean colour fill: PubMedCLIP, SigLIP 2; black fill: BiomedCLIP, PubMedCLIP, SigLIP 2; mid-grey fill: PubMedCLIP, SigLIP 2.
- 1099 of the 2620 control placements (42%) touch the box of another organ or lesion in the same image. A control region is therefore not empty tissue: covering it can remove something else a question is about.
- In 27 of 131 image-region combinations the named boxes overlap each other, while control boxes never overlap. The control boxes then cover more of the image (on average over all combinations 1.04 times the named area). This works against finding a gap.
- The linking rule only finds questions that use the name of a box label. Questions about a boxed region that do not name it (for example "where is the abnormality located?") count as other questions, which makes the difference to the other questions smaller than it should be.
- The control placements are fixed random draws. The intervals do not include that randomness; the four blocks in section 7 show how much it matters.
- Many intervals are shown (4 encoders, 2 heads, several analyses). One interval that just excludes 0 is weak evidence; a result counts here only if it holds across the fills and blocks of section 7.
- Each image is one pooled embedding. The test shows what that embedding and the answer head pick up from a region, not where a model with spatial attention would look.
