# Grounding of the attention head (SLAKE test split)

The masking test of step 8 (209 test questions whose question or answer names a boxed region; 208 analysed, the rest have a correct answer outside the training vocabulary; 131 image-region combinations on 75 images), now also for the attention head of step 12. Probability = the probability the head gives to the correct answer, in percent. Drop = original minus masked. Gap = drop when the named region is masked minus drop when a control region of the same size is masked. Mean ± SD over 10 seeds; intervals resample test images and seeds. Main analysis: mean-colour fill, control = average over 20 placements. MLP (longer schedule) is the closest comparison for the attention head: both are trained for up to 400 epochs with patience 40.

## 1. Checks

| Encoder | MLP (standard) against step 8: numbers compared, largest difference | Heads that give their stored test predictions: MLP standard / MLP longer / attention / pooled + attention | Tokens of the original images encoded again (one image at a time) against the stored tokens: largest difference, relative to the largest value |
|---|---|---|---|
| BiomedCLIP | 210, 0.0e+00 | 100.00% / 100.00% / 100.00% / - | 6.4e-04 |
| PubMedCLIP | 210, 0.0e+00 | 100.00% / 100.00% / 100.00% / - | 2.9e-03 |
| CLIP (OpenAI) | 210, 0.0e+00 | 100.00% / 100.00% / 100.00% / - | 6.5e-04 |
| SigLIP 2 | 210, 0.0e+00 | 100.00% / 100.00% / 100.00% / - | 7.9e-04 |

## 2. Questions that name the masked region (mean-colour fill)

| Encoder | Head | Probability original | Drop: region masked | Drop: control masked | Gap (95% CI) | Answer changes: region / control (95% CI of the difference) | Accuracy: original / region masked / control masked |
|---|---|---|---|---|---|---|---|
| BiomedCLIP | MLP, standard schedule | 63.0 ± 1.6 | 3.1 ± 0.7 | 2.4 ± 0.5 | 0.7 ± 0.7 [-1.6, 3.1] | 19.7 / 15.8 [0.5, 7.7] | 67.2 / 63.4 / 64.1 |
| BiomedCLIP | MLP, longer schedule | 64.3 ± 1.4 | 3.4 ± 0.9 | 2.6 ± 0.7 | 0.8 ± 1.0 [-1.9, 3.5] | 22.1 / 16.7 [1.7, 9.2] | 66.4 / 63.5 / 63.9 |
| BiomedCLIP | Attention | 61.3 ± 2.9 | 6.4 ± 3.4 | 3.8 ± 1.9 | 2.6 ± 2.0 [0.2, 5.1] | 28.0 / 22.2 [2.5, 9.5] | 62.5 / 55.6 / 58.4 |
| PubMedCLIP | MLP, standard schedule | 55.6 ± 1.6 | 5.5 ± 0.9 | 1.6 ± 0.4 | 3.9 ± 0.7 [1.7, 6.1] | 17.4 / 13.6 [0.3, 7.4] | 63.2 / 55.5 / 60.9 |
| PubMedCLIP | MLP, longer schedule | 57.5 ± 1.9 | 6.5 ± 0.6 | 1.7 ± 0.2 | 4.8 ± 0.4 [2.3, 7.5] | 20.1 / 15.1 [1.3, 9.1] | 62.4 / 53.7 / 60.5 |
| PubMedCLIP | Attention | 57.2 ± 2.0 | 5.7 ± 2.0 | 2.5 ± 1.4 | 3.3 ± 0.9 [1.2, 5.6] | 20.1 / 18.3 [-1.3, 5.0] | 59.4 / 53.7 / 56.7 |
| CLIP (OpenAI) | MLP, standard schedule | 53.2 ± 2.8 | 3.5 ± 0.5 | 2.2 ± 0.3 | 1.3 ± 0.3 [-0.3, 2.8] | 12.7 / 12.7 [-2.8, 2.8] | 60.3 / 56.1 / 57.0 |
| CLIP (OpenAI) | MLP, longer schedule | 57.8 ± 1.1 | 4.1 ± 1.0 | 2.8 ± 0.6 | 1.3 ± 0.6 [-0.9, 3.5] | 16.8 / 15.3 [-1.9, 5.1] | 60.6 / 56.4 / 57.4 |
| CLIP (OpenAI) | Attention | 54.4 ± 3.8 | 2.3 ± 0.8 | 1.7 ± 1.4 | 0.5 ± 1.4 [-1.4, 2.5] | 18.5 / 19.2 [-3.3, 1.9] | 57.8 / 55.2 / 55.4 |
| SigLIP 2 | MLP, standard schedule | 57.5 ± 1.6 | 2.1 ± 0.3 | -0.3 ± 0.2 | 2.3 ± 0.2 [0.8, 4.2] | 17.3 / 14.5 [-0.3, 6.2] | 63.6 / 62.0 / 62.6 |
| SigLIP 2 | MLP, longer schedule | 61.6 ± 1.9 | 3.0 ± 0.7 | 0.9 ± 0.6 | 2.1 ± 0.3 [0.3, 4.1] | 21.7 / 16.9 [1.1, 9.0] | 64.8 / 61.0 / 62.8 |
| SigLIP 2 | Attention | 56.4 ± 2.4 | 6.3 ± 1.1 | 2.8 ± 1.8 | 3.5 ± 1.5 [1.3, 5.6] | 27.4 / 24.2 [-0.2, 6.7] | 59.0 / 52.3 / 56.6 |

## 3. Attention head against the MLP (longer schedule), by fill

Gap and difference to other questions (the gap of the questions that name the region minus the gap of the other questions about the same image, step 8 section 2). Attention - MLP: 95% CI with the seeds of the two heads resampled independently.

| Encoder | Fill | Gap: MLP (95% CI) | Gap: attention (95% CI) | Gap: attention - MLP (95% CI) | Difference to other questions: MLP (95% CI) | Same: attention (95% CI) | Same: attention - MLP (95% CI) |
|---|---|---|---|---|---|---|---|
| BiomedCLIP | mean colour | 0.8 [-1.9, 3.5] | 2.6 [0.2, 5.1] | +1.8 [-1.3, 5.0] | -0.1 [-2.6, 2.6] | +1.2 [-1.2, 3.6] | +1.3 [-2.1, 4.5] |
| BiomedCLIP | black | 5.6 [2.8, 8.6] | 7.3 [4.4, 10.5] | +1.7 [-1.8, 5.1] | +3.8 [1.3, 6.6] | +5.4 [2.6, 8.4] | +1.6 [-2.0, 5.1] |
| BiomedCLIP | mid-grey | 1.1 [-1.5, 3.8] | 1.6 [-0.7, 3.9] | +0.5 [-2.5, 3.4] | +1.0 [-1.5, 3.6] | +0.9 [-1.3, 3.1] | -0.1 [-3.3, 2.9] |
| PubMedCLIP | mean colour | 4.8 [2.3, 7.5] | 3.3 [1.2, 5.6] | -1.5 [-3.8, 0.6] | +3.8 [1.1, 6.7] | +2.3 [0.2, 4.4] | -1.5 [-4.0, 0.7] |
| PubMedCLIP | black | 5.6 [2.3, 9.0] | 4.6 [1.9, 7.7] | -0.9 [-4.2, 2.4] | +4.6 [1.2, 8.2] | +3.6 [1.1, 6.4] | -1.0 [-4.5, 2.4] |
| PubMedCLIP | mid-grey | 2.9 [0.9, 5.0] | 2.8 [1.0, 4.7] | -0.1 [-2.2, 1.9] | +2.5 [0.4, 4.7] | +2.2 [0.4, 4.0] | -0.3 [-2.5, 1.8] |
| CLIP (OpenAI) | mean colour | 1.3 [-0.9, 3.5] | 0.5 [-1.4, 2.5] | -0.8 [-3.3, 1.6] | +0.4 [-1.9, 2.7] | +0.1 [-1.9, 2.0] | -0.3 [-2.8, 2.0] |
| CLIP (OpenAI) | black | 0.4 [-1.6, 2.4] | 0.6 [-1.2, 2.5] | +0.2 [-2.1, 2.5] | 0.0 [-2.1, 2.0] | +0.3 [-1.7, 2.3] | +0.2 [-2.3, 2.7] |
| CLIP (OpenAI) | mid-grey | 0.4 [-1.6, 2.3] | 0.3 [-1.4, 2.1] | -0.1 [-2.5, 2.2] | -0.8 [-3.0, 1.4] | -0.1 [-1.9, 1.6] | +0.7 [-1.9, 3.2] |
| SigLIP 2 | mean colour | 2.1 [0.3, 4.1] | 3.5 [1.3, 5.6] | +1.4 [-1.4, 4.1] | +1.5 [-0.5, 3.6] | +3.3 [1.0, 5.6] | +1.8 [-1.2, 4.8] |
| SigLIP 2 | black | 2.6 [0.5, 4.9] | 3.3 [0.8, 5.7] | +0.7 [-2.3, 3.6] | +1.8 [-0.3, 4.2] | +2.9 [0.5, 5.4] | +1.1 [-1.9, 4.1] |
| SigLIP 2 | mid-grey | 2.1 [-0.1, 4.5] | 3.4 [1.3, 5.6] | +1.3 [-1.5, 4.0] | +1.2 [-1.1, 3.5] | +3.0 [0.8, 5.2] | +1.8 [-1.1, 4.7] |

## 4. How robust is the gap of the attention head?

Number of 95% intervals that exclude 0, as in step 8 section 7 (3 fills, 4 blocks of control placements), and the gap on parts of the questions (n = questions / images).

| Encoder | Head | Gap: fills (of 3) | Gap: blocks (of 4) | Difference to other questions: fills (of 3) | Same: blocks (of 4) | Without answer no: gap (95% CI) | Liver: gap (95% CI) | Other regions: gap (95% CI) |
|---|---|---|---|---|---|---|---|---|
| BiomedCLIP | MLP, longer schedule | 1 | 0 | 1 | 0 | 200 / 74: 1.0 [-1.7, 4.1] | 47 / 13: -1.7 [-6.8, 4.2] | 161 / 69: 1.5 [-1.3, 4.5] |
| BiomedCLIP | Attention | 2 | 2 | 1 | 0 | 200 / 74: 2.8 [0.3, 5.3] | 47 / 13: 4.1 [-3.0, 12.1] | 161 / 69: 2.2 [-0.1, 4.5] |
| PubMedCLIP | MLP, longer schedule | 3 | 4 | 3 | 4 | 200 / 74: 5.1 [2.4, 8.2] | 47 / 13: 13.8 [4.5, 26.3] | 161 / 69: 2.2 [0.8, 3.7] |
| PubMedCLIP | Attention | 3 | 4 | 3 | 4 | 200 / 74: 3.6 [1.3, 6.2] | 47 / 13: 5.5 [-1.2, 15.1] | 161 / 69: 2.6 [0.8, 4.6] |
| CLIP (OpenAI) | MLP, longer schedule | 0 | 0 | 0 | 0 | 200 / 74: 1.7 [-0.6, 4.0] | 47 / 13: 4.2 [-0.2, 9.8] | 161 / 69: 0.5 [-1.9, 3.1] |
| CLIP (OpenAI) | Attention | 0 | 0 | 0 | 0 | 200 / 74: 0.7 [-1.2, 2.6] | 47 / 13: 1.4 [-4.6, 7.1] | 161 / 69: 0.3 [-1.4, 1.9] |
| SigLIP 2 | MLP, longer schedule | 2 | 3 | 0 | 0 | 200 / 74: 2.2 [0.2, 4.5] | 47 / 13: 4.4 [-0.6, 11.9] | 161 / 69: 1.4 [-0.4, 3.5] |
| SigLIP 2 | Attention | 3 | 4 | 3 | 4 | 200 / 74: 3.8 [1.6, 6.0] | 47 / 13: 8.0 [3.0, 14.2] | 161 / 69: 2.1 [-0.1, 4.4] |

## 5. "Does the picture contain X?" (correct answer yes, X is the masked region)

| Encoder | Head | Items | Says no: original | Says no: X masked | Says no: control masked | Difference 95% CI |
|---|---|---|---|---|---|---|
| BiomedCLIP | MLP, longer schedule | 31 | 21.0 ± 2.7 | 21.0 ± 3.8 | 16.4 ± 2.6 | [-5.7, 15.0] |
| BiomedCLIP | Attention | 31 | 22.9 ± 4.2 | 21.9 ± 5.4 | 20.6 ± 4.1 | [-4.8, 7.8] |
| PubMedCLIP | MLP, longer schedule | 31 | 23.5 ± 6.6 | 42.6 ± 7.4 | 28.0 ± 4.5 | [3.9, 26.3] |
| PubMedCLIP | Attention | 31 | 27.7 ± 7.6 | 35.5 ± 9.4 | 29.2 ± 7.0 | [0.9, 12.2] |
| CLIP (OpenAI) | MLP, longer schedule | 31 | 23.9 ± 5.5 | 31.0 ± 3.1 | 30.7 ± 4.4 | [-8.5, 8.2] |
| CLIP (OpenAI) | Attention | 31 | 26.5 ± 7.4 | 27.4 ± 5.9 | 24.7 ± 6.0 | [-2.5, 8.9] |
| SigLIP 2 | MLP, longer schedule | 31 | 26.8 ± 6.6 | 21.9 ± 2.0 | 22.4 ± 2.7 | [-9.9, 7.2] |
| SigLIP 2 | Attention | 31 | 26.5 ± 10.1 | 32.6 ± 15.2 | 26.3 ± 8.1 | [-2.6, 15.0] |

## 6. Where does the attention head look?

Share of the attention (mean of the 4 attention heads, original image) on the patches of the region the question is about, in percent. Each question is compared with the other questions about the same image, measured on the same region (their mean share); a question about one region of an image counts as an other question for another region of it. Even spread = the share if attention were spread evenly over all patches. The query of the attention comes from the question alone (the weights also depend on the image), so only questions whose own text names the region can show the question text moving the attention. Questions whose region is named only in the answer (for example "What is the largest organ in the picture?" -> "Liver") show attention landing on the answer's region. Pooled + attention = the attention part of that head, measured the same way. n = questions / images.

| Encoder | Head | Patches | Region named | n | Share on the region | Other questions, same region | Even spread | Difference (95% CI) | Ratio (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| BiomedCLIP | Attention | 14 x 14 | all | 208 / 74 | 12.1 ± 1.4 | 8.9 ± 0.9 | 5.4 | +3.2 [2.2, 4.3] | 1.36 [1.26, 1.47] |
| BiomedCLIP | Attention | 14 x 14 | named in the question | 136 / 57 | 9.8 ± 1.4 | 7.9 ± 0.8 | 4.8 | +1.9 [0.8, 3.2] | 1.24 [1.10, 1.40] |
| BiomedCLIP | Attention | 14 x 14 | named only in the answer | 72 / 52 | 16.5 ± 2.0 | 10.8 ± 1.1 | 6.4 | +5.7 [4.0, 7.6] | 1.53 [1.38, 1.68] |
| PubMedCLIP | Attention | 7 x 7 | all | 208 / 74 | 7.3 ± 1.0 | 6.0 ± 0.5 | 5.4 | +1.3 [0.4, 2.3] | 1.22 [1.08, 1.35] |
| PubMedCLIP | Attention | 7 x 7 | named in the question | 136 / 57 | 6.3 ± 1.0 | 5.4 ± 0.4 | 4.8 | +0.9 [0.1, 1.8] | 1.16 [1.01, 1.31] |
| PubMedCLIP | Attention | 7 x 7 | named only in the answer | 72 / 52 | 9.1 ± 1.5 | 7.0 ± 0.6 | 6.4 | +2.1 [0.6, 3.6] | 1.30 [1.10, 1.49] |
| CLIP (OpenAI) | Attention | 14 x 14 | all | 208 / 74 | 5.0 ± 0.4 | 4.9 ± 0.2 | 5.4 | +0.1 [-0.2, 0.3] | 1.01 [0.96, 1.06] |
| CLIP (OpenAI) | Attention | 14 x 14 | named in the question | 136 / 57 | 4.3 ± 0.4 | 4.4 ± 0.2 | 4.8 | -0.1 [-0.3, 0.1] | 0.98 [0.93, 1.02] |
| CLIP (OpenAI) | Attention | 14 x 14 | named only in the answer | 72 / 52 | 6.2 ± 0.6 | 5.8 ± 0.3 | 6.4 | +0.4 [-0.1, 0.9] | 1.06 [0.98, 1.15] |
| SigLIP 2 | Attention | 14 x 14 | all | 208 / 74 | 6.4 ± 0.7 | 5.5 ± 0.4 | 5.4 | +0.9 [0.2, 1.5] | 1.16 [1.05, 1.25] |
| SigLIP 2 | Attention | 14 x 14 | named in the question | 136 / 57 | 5.7 ± 0.5 | 5.0 ± 0.3 | 4.8 | +0.8 [0.2, 1.4] | 1.16 [1.04, 1.25] |
| SigLIP 2 | Attention | 14 x 14 | named only in the answer | 72 / 52 | 7.5 ± 1.2 | 6.5 ± 0.5 | 6.4 | +1.0 [0.1, 2.0] | 1.16 [1.02, 1.29] |

The same questions, compared with the other boxed organs and lesions of their image (the pixels of the named boxes left out; questions are left out when their image has no other box outside the named ones). Ratio = share of the attention / share of the patches. A ratio above 1 on the other boxes means the head looks at the anatomy in general; the last column asks whether the named region gets more than the rest of it.

| Encoder | Head | Region named | n | Ratio on the named region | Ratio on the other boxes | Named / other boxes (95% CI) |
|---|---|---|---|---|---|---|
| BiomedCLIP | Attention | all | 113 | 2.71 | 2.07 | 1.31 [1.12, 1.59] |
| BiomedCLIP | Attention | named in the question | 81 | 2.44 | 1.93 | 1.26 [1.04, 1.59] |
| BiomedCLIP | Attention | named only in the answer | 32 | 3.20 | 2.45 | 1.30 [1.03, 1.94] |
| PubMedCLIP | Attention | all | 113 | 1.69 | 1.45 | 1.17 [1.04, 1.33] |
| PubMedCLIP | Attention | named in the question | 81 | 1.67 | 1.33 | 1.25 [1.09, 1.46] |
| PubMedCLIP | Attention | named only in the answer | 32 | 1.74 | 1.79 | 0.97 [0.83, 1.27] |
| CLIP (OpenAI) | Attention | all | 113 | 0.95 | 0.95 | 1.00 [0.91, 1.10] |
| CLIP (OpenAI) | Attention | named in the question | 81 | 0.93 | 0.93 | 1.00 [0.91, 1.08] |
| CLIP (OpenAI) | Attention | named only in the answer | 32 | 0.99 | 1.01 | 0.98 [0.84, 1.16] |
| SigLIP 2 | Attention | all | 113 | 1.23 | 0.95 | 1.30 [1.11, 1.49] |
| SigLIP 2 | Attention | named in the question | 81 | 1.28 | 0.92 | 1.40 [1.17, 1.68] |
| SigLIP 2 | Attention | named only in the answer | 32 | 1.13 | 1.04 | 1.09 [0.86, 1.30] |

## 7. Limits

- The patch tokens come from the encoder's last layer, which mixes information across the whole image. Attention on a patch is therefore not proof that the answer rests on what that patch shows, and masking a region also changes the tokens of patches outside it.
- Many regions are small: 29 of the 131 regions are smaller than one 16 x 16 patch, 62 smaller than one 32 x 32 patch (PubMedCLIP). The share of attention on such a region can only be small.
- Attention is the mean of the 4 attention heads. One head could look at the region while the others do not; this mean would hide that.
- Part of the attention goes to patches on the black background (fig15), and the CLIP head gives the body less than an even share. Vision transformers are known to keep image-wide information in a few low-information patches (Darcet et al., "Vision Transformers Need Registers", ICLR 2024), so attention there most likely reads that information, not the background itself. This was not tested here.
- The probabilities on the original image use the stored embeddings and tokens (encoded in batches of 64, as in step 8); the masked versions are encoded in one batch of 63. The batch changes the numbers very slightly (section 1). The gap and the difference to other questions do not depend on it, because the original image cancels out; the drops and accuracies carry a small offset.
- The attention head and the MLP do not see the same image information (attention_head_summary.md, Limits): a difference between them is not the effect of attention alone. The pooled + attention head sees both; it can also answer from the pooled vector alone and ignore what it attends to, so its attention shares say where it looks, not how much the answer rests on it.
- The limits of step 8 apply unchanged: named and control boxes differ in brightness, a third of the control placements touch another organ's box, the linking rule finds only questions that use a box label, and many intervals are shown.
