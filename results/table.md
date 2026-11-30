### CASTELLA test (1,347 queries; mean ± std over seeds)

| Model | seeds | R1@0.5 | R1@0.7 | mAP@0.5 | mAP@0.75 | mAP | mIoU | Params | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| Official DCASE'26 QD-DETR (CASTELLA only, reported) | - | 23.16 | 10.32 | 20.34 | 6.96 | 9.11 | - | - | - |
| Zero-shot sliding-window CLAP (no training) | - | 16.70 | 10.62 | 15.02 | 7.47 | 8.07 | 18.26 | 0 | - |
| QD-DETR (our re-implementation) | 3 | 21.88 ± 1.46 | 10.05 ± 0.89 | 19.48 ± 0.87 | 7.60 ± 0.77 | 9.02 ± 0.73 | 23.31 ± 0.92 | 7.11M | 4.08 |
| + (3) cross-attention changes | 3 | 21.90 ± 3.99 | 10.34 ± 2.80 | 19.30 ± 3.33 | 7.32 ± 1.84 | 8.85 ± 1.92 | 23.06 ± 2.87 | 7.39M | 2.05 |
| + (1a) saliency bias in decoder | 3 | 23.09 ± 1.76 | 10.69 ± 1.46 | 20.77 ± 1.35 | 7.76 ± 0.69 | 9.46 ± 0.80 | 23.75 ± 1.26 | 7.11M | 1.83 |
| + (2) saliency-mass heads | 3 | 23.71 ± 1.00 | 11.33 ± 0.95 | 20.57 ± 1.05 | 7.96 ± 0.66 | 9.66 ± 0.71 | 24.19 ± 0.59 | 7.12M | 1.92 |
| + (1b) saliency-mass scoring | 3 | 23.24 ± 1.60 | 10.76 ± 1.13 | 21.12 ± 1.34 | 7.96 ± 0.77 | 9.76 ± 0.73 | 23.79 ± 1.22 | 7.11M | 1.92 |
| + (1)+(2) decoder interaction | 3 | 24.62 ± 1.23 | 11.98 ± 0.03 | 21.36 ± 1.03 | 8.56 ± 0.15 | 10.12 ± 0.46 | 24.99 ± 0.28 | 7.12M | 1.87 |
| SG-QD-DETR: (1)+(2)+(3) | 3 | 23.93 ± 1.01 | 11.51 ± 0.79 | 21.09 ± 0.41 | 8.29 ± 0.66 | 9.93 ± 0.43 | 24.34 ± 0.74 | 7.39M | 4.89 |
| SG-QD-DETR, saliency detached | 3 | 22.99 ± 0.96 | 11.36 ± 0.53 | 20.62 ± 0.84 | 8.64 ± 0.62 | 9.97 ± 0.48 | 24.00 ± 0.65 | 7.39M | 2.18 |
| QD-DETR + CLAP prior | 3 | 24.38 ± 1.39 | 11.53 ± 0.72 | 21.53 ± 0.85 | 8.71 ± 0.38 | 10.22 ± 0.39 | 24.94 ± 0.88 | 7.11M | 2.71 |
| SG-QD-DETR + CLAP prior | 3 | 24.67 ± 2.73 | 11.98 ± 1.39 | 22.10 ± 1.42 | 9.13 ± 0.48 | 10.62 ± 0.73 | 25.32 ± 1.86 | 7.39M | 10.09 |
| SG-QD-DETR + saliency-seeded queries | 3 | 29.45 ± 2.93 | 16.90 ± 3.40 | 26.39 ± 2.94 | 12.90 ± 2.79 | 14.00 ± 2.50 | 28.95 ± 2.13 | 7.39M | 0.00 |
| SG-QD-DETR + seeded queries + IoU-aware | 3 | 31.75 ± 0.61 | 19.33 ± 0.94 | 27.84 ± 0.92 | 14.29 ± 0.76 | 15.08 ± 0.75 | 30.91 ± 0.56 | 7.39M | 0.00 |
| SG-QD-DETR + distractor-splicing augmentation | 3 | 29.89 ± 0.47 | 15.81 ± 0.53 | 26.49 ± 0.41 | 11.95 ± 0.74 | 13.51 ± 0.44 | 28.82 ± 0.58 | 7.39M | 2.30 |
| SG-QD-DETR + seeded + IoU + augmentation | 3 | 33.98 ± 0.19 | 21.80 ± 0.39 | 29.98 ± 0.22 | 16.32 ± 0.33 | 17.32 ± 0.22 | 32.97 ± 0.23 | 7.39M | 2.06 |
| SG-QD-DETR, pre-trained on Clotho-Moment | 3 | 29.77 ± 1.05 | 17.32 ± 0.96 | 25.70 ± 0.56 | 13.00 ± 0.45 | 13.95 ± 0.30 | 28.36 ± 0.67 | 7.39M | 0.00 |
| SG-QD-DETR + seeded + IoU, pre-trained | 3 | 36.38 ± 1.27 | 23.95 ± 0.71 | 31.28 ± 0.82 | 18.05 ± 0.34 | 18.58 ± 0.48 | 34.26 ± 0.91 | 7.39M | 0.00 |
| SG-QD-DETR + seeded queries, pre-trained | 3 | 35.34 ± 2.21 | 22.94 ± 1.10 | 30.65 ± 1.18 | 17.77 ± 0.59 | 18.30 ± 0.54 | 33.42 ± 1.24 | 7.39M | 3.46 |
| SG-QD-DETR + seeded + IoU + augmentation, pre-trained | 3 | 37.42 ± 0.99 | 25.39 ± 0.91 | 32.73 ± 0.98 | 19.27 ± 0.72 | 19.95 ± 0.55 | 35.15 ± 0.68 | 7.39M | 2.39 |

### Real-audio test (12 two-minute recordings, 24 queries, ESC-50 events with known timestamps)

| Model | R1@0.3 | R1@0.5 | R1@0.7 | mAP | mIoU |
|---|---|---|---|---|---|
| Zero-shot sliding-window CLAP | 58.33 | 41.67 | 25.00 | 18.53 | 38.95 |
| QD-DETR (our re-implementation) | 76.39 ± 7.08 | 50.00 ± 5.89 | 18.06 ± 7.86 | 19.92 ± 3.65 | 45.27 ± 2.65 |
| + (3) cross-attention changes | 69.44 ± 7.08 | 44.44 ± 1.96 | 22.22 ± 5.20 | 18.17 ± 5.64 | 41.57 ± 2.80 |
| + (1a) saliency bias in decoder | 77.78 ± 10.94 | 47.22 ± 13.75 | 20.83 ± 9.00 | 20.69 ± 6.64 | 45.09 ± 8.46 |
| + (2) saliency-mass heads | 63.89 ± 7.08 | 44.44 ± 1.96 | 23.61 ± 5.20 | 21.06 ± 3.51 | 40.81 ± 2.89 |
| + (1b) saliency-mass scoring | 70.83 ± 3.40 | 47.22 ± 1.96 | 22.22 ± 10.39 | 22.70 ± 3.78 | 43.10 ± 4.24 |
| + (1)+(2) decoder interaction | 65.28 ± 1.96 | 52.78 ± 10.39 | 20.83 ± 6.80 | 20.60 ± 5.15 | 44.32 ± 3.83 |
| SG-QD-DETR: (1)+(2)+(3) | 63.89 ± 12.88 | 51.39 ± 10.39 | 25.00 ± 10.21 | 22.94 ± 7.01 | 43.49 ± 7.73 |
| SG-QD-DETR, saliency detached | 58.33 ± 3.40 | 40.28 ± 1.96 | 20.83 ± 0.00 | 20.14 ± 2.96 | 39.62 ± 3.04 |
| QD-DETR + CLAP prior | 66.67 ± 3.40 | 48.61 ± 3.93 | 23.61 ± 5.20 | 22.49 ± 0.38 | 43.56 ± 0.68 |
| SG-QD-DETR + CLAP prior | 73.61 ± 5.20 | 48.61 ± 1.96 | 20.83 ± 3.40 | 24.45 ± 1.10 | 46.39 ± 2.58 |
| SG-QD-DETR + saliency-seeded queries | 65.28 ± 5.20 | 50.00 ± 14.83 | 29.17 ± 21.25 | 34.07 ± 15.61 | 48.87 ± 12.06 |
| SG-QD-DETR + seeded queries + IoU-aware | 69.44 ± 1.96 | 54.17 ± 9.00 | 30.56 ± 7.08 | 35.79 ± 5.36 | 49.44 ± 2.85 |
| SG-QD-DETR + distractor-splicing augmentation | 72.22 ± 5.20 | 58.33 ± 3.40 | 29.17 ± 3.40 | 31.16 ± 3.61 | 50.85 ± 2.45 |
| SG-QD-DETR + seeded + IoU + augmentation | 76.39 ± 7.86 | 62.50 ± 3.40 | 40.28 ± 5.20 | 42.33 ± 3.40 | 58.23 ± 4.45 |
| SG-QD-DETR, pre-trained on Clotho-Moment | 79.17 ± 5.89 | 68.06 ± 8.56 | 44.44 ± 1.96 | 41.98 ± 3.19 | 59.57 ± 4.66 |
| SG-QD-DETR + seeded + IoU, pre-trained | 80.56 ± 7.08 | 66.67 ± 9.00 | 45.83 ± 5.89 | 45.81 ± 5.13 | 62.58 ± 4.52 |
| SG-QD-DETR + seeded queries, pre-trained | 77.78 ± 1.96 | 63.89 ± 1.96 | 38.89 ± 1.96 | 43.30 ± 2.96 | 57.63 ± 0.84 |
| SG-QD-DETR + seeded + IoU + augmentation, pre-trained | 76.39 ± 1.96 | 62.50 ± 0.00 | 45.83 ± 3.40 | 41.17 ± 2.49 | 57.44 ± 2.43 |

### Paired bootstrap vs our QD-DETR baseline (CASTELLA test, per-query, seed-averaged, 5,000 resamples)

| Model | metric | difference (points) | 95% CI | P(diff ≤ 0) |
|---|---|---|---|---|
| SG-QD-DETR: (1)+(2)+(3) | mIoU | +1.02 | [+0.20, +1.87] | 0.008 |
| SG-QD-DETR: (1)+(2)+(3) | R1@0.5 | +2.05 | [+0.67, +3.46] | 0.002 |
| SG-QD-DETR: (1)+(2)+(3) | R1@0.7 | +1.46 | [+0.37, +2.52] | 0.005 |
| SG-QD-DETR + CLAP prior | mIoU | +2.01 | [+1.14, +2.86] | 0.000 |
| SG-QD-DETR + CLAP prior | R1@0.5 | +2.80 | [+1.39, +4.21] | 0.000 |
| SG-QD-DETR + CLAP prior | R1@0.7 | +1.93 | [+0.82, +3.07] | 0.000 |
| + (1)+(2) decoder interaction | mIoU | +1.68 | [+0.83, +2.54] | 0.000 |
| + (1)+(2) decoder interaction | R1@0.5 | +2.75 | [+1.36, +4.13] | 0.000 |
| + (1)+(2) decoder interaction | R1@0.7 | +1.93 | [+0.79, +3.02] | 0.000 |
| SG-QD-DETR + seeded queries + IoU-aware | mIoU | +7.60 | [+6.45, +8.76] | 0.000 |
| SG-QD-DETR + seeded queries + IoU-aware | R1@0.5 | +9.87 | [+8.07, +11.71] | 0.000 |
| SG-QD-DETR + seeded queries + IoU-aware | R1@0.7 | +9.28 | [+7.72, +10.79] | 0.000 |
| SG-QD-DETR, pre-trained on Clotho-Moment | mIoU | +5.05 | [+3.92, +6.18] | 0.000 |
| SG-QD-DETR, pre-trained on Clotho-Moment | R1@0.5 | +7.89 | [+6.19, +9.55] | 0.000 |
| SG-QD-DETR, pre-trained on Clotho-Moment | R1@0.7 | +7.28 | [+5.84, +8.71] | 0.000 |
| SG-QD-DETR + seeded + IoU, pre-trained | mIoU | +10.94 | [+9.56, +12.33] | 0.000 |
| SG-QD-DETR + seeded + IoU, pre-trained | R1@0.5 | +14.50 | [+12.50, +16.56] | 0.000 |
| SG-QD-DETR + seeded + IoU, pre-trained | R1@0.7 | +13.91 | [+12.10, +15.71] | 0.000 |
| SG-QD-DETR + distractor-splicing augmentation | mIoU | +5.51 | [+4.51, +6.53] | 0.000 |
| SG-QD-DETR + distractor-splicing augmentation | R1@0.5 | +8.02 | [+6.38, +9.68] | 0.000 |
| SG-QD-DETR + distractor-splicing augmentation | R1@0.7 | +5.77 | [+4.50, +7.05] | 0.000 |
| SG-QD-DETR + seeded queries, pre-trained | mIoU | +10.11 | [+8.83, +11.35] | 0.000 |
| SG-QD-DETR + seeded queries, pre-trained | R1@0.5 | +13.46 | [+11.56, +15.32] | 0.000 |
| SG-QD-DETR + seeded queries, pre-trained | R1@0.7 | +12.89 | [+11.16, +14.58] | 0.000 |
| SG-QD-DETR + seeded + IoU + augmentation, pre-trained | mIoU | +11.84 | [+10.49, +13.19] | 0.000 |
| SG-QD-DETR + seeded + IoU + augmentation, pre-trained | R1@0.5 | +15.54 | [+13.54, +17.59] | 0.000 |
| SG-QD-DETR + seeded + IoU + augmentation, pre-trained | R1@0.7 | +15.34 | [+13.59, +17.15] | 0.000 |
| SG-QD-DETR + seeded + IoU + augmentation | mIoU | +9.66 | [+8.40, +10.91] | 0.000 |
| SG-QD-DETR + seeded + IoU + augmentation | R1@0.5 | +12.10 | [+10.22, +13.96] | 0.000 |
| SG-QD-DETR + seeded + IoU + augmentation | R1@0.7 | +11.75 | [+10.12, +13.46] | 0.000 |
