## Model build parity

40 dataset images, app normalization. A logit-gap difference below ~0.05 is negligible after calibration (slopes are ~0.2).

| Check | Max \|gap diff\| | Mean | OK |
|---|---|---|---|
| commfor-224: PyTorch vs ONNX export, same input | 0.0000 | 0.0000 | yes |
| commfor-224: authors' preprocessing + PyTorch vs app preprocessing + ONNX | 0.0000 | 0.0000 | yes |
| bundled: fp32 vs fp16 weights | 0.0157 | 0.0051 | yes |
| commfor-224: fp32 vs fp16 weights | 0.0072 | 0.0023 | yes |
| ai-image-detector.onnx: loadable by the app's ONNX Runtime 1.19 (IR 8 ≤ 10, opset 17 ≤ 21) | – | – | yes |
| commfor-224.onnx: loadable by the app's ONNX Runtime 1.19 (IR 8 ≤ 10, opset 17 ≤ 21) | – | – | yes |

| File | fp32 MB | Shipped (fp16 weights) MB |
|---|---|---|
| ai-image-detector.onnx | 70.1 | 35.2 |
| commfor-224.onnx | 86.8 | 43.5 |
# App ensemble: bundled + Community Forensics 224

Scores come from the exact ONNX files the app bundles (fp16 weights). The ensemble score is the mean of both models' standardized logits; standardization is fit on the photo scores and shared with video: mean_d=0.4238, std_d=3.7369, mean_c=-0.1274, std_c=5.1507.

### Photos: each model alone vs the ensemble

| Score | AUC defactify | AUC mj-dalle-sd-nbp | AI caught @5% FA defactify | AI caught @5% FA mj-dalle-sd-nbp |
|---|---|---|---|---|
| Bundled (two views) | 0.953 | 0.831 | 78.3% | 42.5% |
| Community Forensics 224 | 0.980 | 0.779 | 91.6% | 36.1% |
| **Ensemble** | 0.995 | 0.853 | 97.6% | 49.5% |

## Preprocess: `ensemble (photos)`

| Dataset | n | AUC | ECE raw | ECE fit-on-other-dataset | ECE pooled fit | >99%/<1% raw | >99%/<1% calibrated |
|---|---|---|---|---|---|---|---|
| defactify | 1500 | 0.995 | 0.254 | 0.098 | 0.059 | 0.0% | 24.7% |
| mj-dalle-sd-nbp | 1500 | 0.853 | 0.138 | 0.142 | 0.055 | 0.0% | 6.9% |

Pooled fit: **slope = 3.7246, intercept = 0.3705**  (P(ai) = sigmoid(slope · (ai − human) + intercept))

Worst case over every dataset × condition, calibrated scores:

| Threshold | Real images ≥ threshold (would show HIGH) | AI images < threshold (would show LOW) |
|---|---|---|
| 0.05 | 84.8% | 2.0% |
| 0.10 | 70.0% | 8.0% |
| 0.15 | 57.2% | 10.8% |
| 0.20 | 50.4% | 12.8% |
| 0.25 | 43.2% | 15.2% |
| 0.30 | 38.8% | 17.2% |
| 0.35 | 32.4% | 20.8% |
| 0.40 | 27.2% | 26.0% |
| 0.45 | 22.4% | 28.8% |
| 0.50 | 20.0% | 32.4% |
| 0.55 | 17.2% | 35.2% |
| 0.60 | 14.8% | 37.6% |
| 0.65 | 12.0% | 41.2% |
| 0.70 | 10.8% | 44.8% |
| 0.75 | 8.8% | 48.8% |
| 0.80 | 6.4% | 52.0% |
| 0.85 | 5.2% | 56.8% |
| 0.90 | 2.8% | 63.6% |
| 0.95 | 1.2% | 71.6% |

Recommendation: **HIGH ≥ 0.90**, **LOW < 0.10** → worst case 2.8% of real images shown HIGH (target ≤5%), 8.0% of AI images shown LOW (target ≤10%).

At the app's bands (HIGH ≥ 0.90, LOW < 0.15), worst case: **2.8% of real shown HIGH**, 10.8% of AI shown LOW, and at least 36.4% of AI shown HIGH.

### Video: each model alone vs the ensemble

| Score | AUC deepaction | AUC df26 | AI caught @5% FA deepaction | AI caught @5% FA df26 |
|---|---|---|---|---|
| Bundled (two views) | 0.702 | 0.771 | 24.0% | 26.0% |
| Community Forensics 224 | 0.923 | 0.818 | 67.0% | 55.0% |
| **Ensemble** | 0.882 | 0.826 | 57.0% | 46.0% |

## Preprocess: `ensemble (video)`

| Dataset | n | AUC | ECE raw | ECE fit-on-other-dataset | ECE pooled fit | >99%/<1% raw | >99%/<1% calibrated |
|---|---|---|---|---|---|---|---|
| deepaction | 200 | 0.882 | 0.187 | 0.089 | 0.059 | 0.0% | 2.5% |
| df26 | 200 | 0.826 | 0.181 | 0.117 | 0.082 | 0.0% | 1.0% |

Pooled fit: **slope = 3.0439, intercept = -0.9761**  (P(ai) = sigmoid(slope · (ai − human) + intercept))

Worst case over every dataset × condition, calibrated scores:

| Threshold | Real images ≥ threshold (would show HIGH) | AI images < threshold (would show LOW) |
|---|---|---|
| 0.05 | 96.0% | 0.0% |
| 0.10 | 89.0% | 2.0% |
| 0.15 | 80.0% | 3.0% |
| 0.20 | 70.0% | 6.0% |
| 0.25 | 61.0% | 10.0% |
| 0.30 | 55.0% | 13.0% |
| 0.35 | 48.0% | 16.0% |
| 0.40 | 43.0% | 18.0% |
| 0.45 | 36.0% | 22.0% |
| 0.50 | 33.0% | 28.0% |
| 0.55 | 28.0% | 35.0% |
| 0.60 | 22.0% | 38.0% |
| 0.65 | 16.0% | 44.0% |
| 0.70 | 10.0% | 51.0% |
| 0.75 | 9.0% | 59.0% |
| 0.80 | 7.0% | 65.0% |
| 0.85 | 1.0% | 68.0% |
| 0.90 | 0.0% | 78.0% |
| 0.95 | 0.0% | 85.0% |

Recommendation: **HIGH ≥ 0.85**, **LOW < 0.25** → worst case 1.0% of real images shown HIGH (target ≤5%), 10.0% of AI images shown LOW (target ≤10%).

At the app's bands (HIGH ≥ 0.90, LOW < 0.15), worst case: **0.0% of real shown HIGH**, 3.0% of AI shown LOW, and at least 22.0% of AI shown HIGH.

# Genned detector accuracy benchmark

Model: bundled `Dafilab/ai-image-detector` ONNX export. `squash` = what the app does today; `social` = long edge ≤1080 + JPEG q75 (Instagram re-upload). Every condition then gets the app's own normalization (long edge ≤2048, JPEG q92), as on-device. Threshold 0.5 for accuracy/FPR/FNR; bands use the app's LOW <15% / HIGH ≥90% (meaningful for calibrated rows such as 'app as shipped').

> If the model was trained on one of these datasets, its numbers there are inflated. Treat a dataset that scores far better than the others with suspicion.

## Overall

| Dataset | Model | Condition | Preprocess | n (AI/real) | AUC | Accuracy | FPR (real→AI) | FNR (AI missed) | Real shown HIGH | AI shown LOW | ECE | Scores >99% or <1% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepaction | app as shipped | video | video5 | 100/100 | 0.702 | 52.5% | 0.0% | 95.0% | 0.0% | 1.0% | 0.237 | 0.0% |
| deepaction | commfor-224 (app onnx) | video | video5 | 100/100 | 0.923 | 85.0% | 19.0% | 11.0% | 3.0% | 3.0% | 0.054 | 23.5% |
| defactify | app as shipped | original | avg | 250/250 | 0.953 | 87.4% | 12.4% | 12.8% | 0.8% | 1.6% | 0.045 | 14.2% |
| defactify | app as shipped | jpeg75 | avg | 250/250 | 0.953 | 86.8% | 13.6% | 12.8% | 0.8% | 1.6% | 0.037 | 14.4% |
| defactify | app as shipped | social | avg | 250/250 | 0.953 | 86.8% | 13.6% | 12.8% | 0.8% | 1.6% | 0.037 | 14.4% |
| defactify | commfor-224 (app onnx) | original | native | 250/250 | 0.981 | 93.6% | 3.6% | 9.2% | 0.4% | 4.8% | 0.031 | 51.4% |
| defactify | commfor-224 (app onnx) | jpeg75 | native | 250/250 | 0.980 | 93.8% | 3.2% | 9.2% | 0.4% | 4.8% | 0.028 | 50.6% |
| defactify | commfor-224 (app onnx) | social | native | 250/250 | 0.980 | 93.8% | 3.2% | 9.2% | 0.4% | 4.8% | 0.028 | 50.6% |
| df26 | app as shipped | video | video5 | 100/100 | 0.771 | 56.5% | 0.0% | 87.0% | 0.0% | 0.0% | 0.190 | 0.0% |
| df26 | commfor-224 (app onnx) | video | video5 | 100/100 | 0.818 | 73.0% | 31.0% | 23.0% | 6.0% | 14.0% | 0.157 | 25.0% |
| mj-dalle-sd-nbp | app as shipped | original | avg | 250/250 | 0.855 | 77.4% | 32.4% | 12.8% | 5.6% | 2.8% | 0.095 | 8.6% |
| mj-dalle-sd-nbp | app as shipped | jpeg75 | avg | 250/250 | 0.808 | 72.8% | 32.8% | 21.6% | 5.6% | 5.6% | 0.100 | 6.6% |
| mj-dalle-sd-nbp | app as shipped | social | avg | 250/250 | 0.830 | 74.6% | 33.6% | 17.2% | 8.0% | 3.6% | 0.099 | 9.0% |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | original | native | 250/250 | 0.813 | 71.6% | 12.8% | 44.0% | 4.4% | 28.4% | 0.180 | 31.6% |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | jpeg75 | native | 250/250 | 0.781 | 68.4% | 12.4% | 50.8% | 4.8% | 33.6% | 0.211 | 30.6% |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | social | native | 250/250 | 0.741 | 67.6% | 13.6% | 51.2% | 4.4% | 34.8% | 0.215 | 26.4% |

## Key metrics with 95% confidence intervals

Intervals by stratified bootstrap (1,000 resamples). AP = average precision. *Caught @1% / @5% FA* = share of AI images caught when at most 1% / 5% of real images are flagged. *"Likely AI" right* = share of HIGH answers that are AI, at this dataset's real/AI mix. *Answered* = share not UNCERTAIN. The last three use the app's bands and only mean something for calibrated rows (app as shipped, app ensemble).

| Dataset | Model | Condition | Preprocess | AUC | AP | Caught @1% FA | Caught @5% FA | Real shown HIGH | AI shown LOW | "Likely AI" right | "Likely not" right | Answered | Mean AP per generator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepaction | app as shipped | video | video5 | 0.702 [0.629–0.772] | 0.714 [0.647–0.783] | 13.0% [5.0%–24.0%] | 24.0% [11.0%–37.0%] | 0.0% [0.0%–0.0%] | 1.0% [0.0%–3.0%] | n/a | 90.0% | 5.0% [2.0%–8.5%] | 0.347 |
| deepaction | commfor-224 (app onnx) | video | video5 | 0.923 [0.883–0.957] | 0.930 [0.894–0.961] | 52.0% [26.0%–71.0%] | 67.0% [50.0%–84.0%] | 3.0% [0.0%–7.0%] | 3.0% [0.0%–6.0%] | 95.4% [90.1%–100.0%] | 94.4% | 59.5% [52.0%–66.0%] | 0.734 |
| defactify | app as shipped | original | avg | 0.953 [0.935–0.968] | 0.957 [0.941–0.971] | 61.2% [49.2%–73.6%] | 78.0% [69.2%–85.2%] | 0.8% [0.0%–2.0%] | 1.6% [0.4%–3.2%] | 98.7% [96.6%–100.0%] | 97.4% | 60.4% [56.4%–64.4%] | 0.866 |
| defactify | app as shipped | jpeg75 | avg | 0.953 [0.936–0.968] | 0.957 [0.942–0.971] | 61.6% [49.2%–73.2%] | 78.4% [70.0%–84.0%] | 0.8% [0.0%–2.0%] | 1.6% [0.4%–3.2%] | 98.7% [96.6%–100.0%] | 97.4% | 61.2% [57.0%–65.2%] | 0.866 |
| defactify | app as shipped | social | avg | 0.953 [0.936–0.968] | 0.957 [0.942–0.971] | 61.6% [49.2%–73.2%] | 78.4% [70.0%–84.0%] | 0.8% [0.0%–2.0%] | 1.6% [0.4%–3.2%] | 98.7% [96.6%–100.0%] | 97.4% | 61.2% [57.0%–65.2%] | 0.866 |
| defactify | commfor-224 (app onnx) | original | native | 0.981 [0.969–0.990] | 0.984 [0.976–0.992] | 88.8% [78.0%–92.8%] | 91.6% [87.2%–95.2%] | 0.4% [0.0%–1.2%] | 4.8% [2.0%–7.6%] | 99.5% [98.5%–100.0%] | 94.7% | 86.6% [83.2%–89.6%] | 0.952 |
| defactify | commfor-224 (app onnx) | jpeg75 | native | 0.980 [0.969–0.990] | 0.984 [0.976–0.991] | 88.8% [78.8%–92.8%] | 91.6% [87.2%–94.8%] | 0.4% [0.0%–1.2%] | 4.8% [2.0%–7.6%] | 99.5% [98.5%–100.0%] | 94.7% | 86.6% [83.4%–89.6%] | 0.952 |
| defactify | commfor-224 (app onnx) | social | native | 0.980 [0.969–0.990] | 0.984 [0.976–0.991] | 88.8% [78.8%–92.8%] | 91.6% [87.2%–94.8%] | 0.4% [0.0%–1.2%] | 4.8% [2.0%–7.6%] | 99.5% [98.5%–100.0%] | 94.7% | 86.6% [83.4%–89.6%] | 0.952 |
| df26 | app as shipped | video | video5 | 0.771 [0.704–0.830] | 0.765 [0.702–0.827] | 14.0% [8.0%–32.0%] | 26.0% [13.0%–40.0%] | 0.0% [0.0%–0.0%] | 0.0% [0.0%–0.0%] | n/a | n/a | 0.0% [0.0%–0.0%] | 0.348 |
| df26 | commfor-224 (app onnx) | video | video5 | 0.818 [0.760–0.869] | 0.859 [0.816–0.899] | 47.0% [38.0%–59.0%] | 55.0% [43.0%–65.0%] | 6.0% [2.0%–11.0%] | 14.0% [8.0%–21.0%] | 90.3% [82.9%–96.6%] | 76.3% | 60.5% [53.5%–67.0%] | 0.603 |
| mj-dalle-sd-nbp | app as shipped | original | avg | 0.855 [0.820–0.886] | 0.860 [0.821–0.892] | 21.2% [10.8%–40.4%] | 46.4% [35.6%–58.0%] | 5.6% [2.8%–8.8%] | 2.8% [0.8%–5.2%] | 89.7% [84.2%–94.7%] | 92.1% | 45.0% [40.8%–49.2%] | 0.860 |
| mj-dalle-sd-nbp | app as shipped | jpeg75 | avg | 0.808 [0.768–0.845] | 0.818 [0.774–0.857] | 15.2% [6.8%–35.2%] | 38.0% [30.0%–50.4%] | 5.6% [2.8%–8.8%] | 5.6% [3.2%–8.4%] | 88.0% [81.6%–93.9%] | 85.6% | 42.8% [38.6%–47.0%] | 0.818 |
| mj-dalle-sd-nbp | app as shipped | social | avg | 0.830 [0.792–0.867] | 0.835 [0.795–0.871] | 17.2% [11.2%–32.0%] | 40.8% [29.6%–51.6%] | 8.0% [4.8%–12.0%] | 3.6% [1.6%–6.4%] | 85.5% [79.3%–90.9%] | 89.3% | 44.4% [40.2%–48.6%] | 0.835 |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | original | native | 0.813 [0.772–0.850] | 0.824 [0.782–0.863] | 20.8% [4.8%–36.8%] | 39.2% [30.8%–53.6%] | 4.4% [2.0%–6.8%] | 28.4% [22.8%–34.0%] | 89.4% [83.3%–94.8%] | 72.2% | 71.8% [67.8%–75.4%] | 0.824 |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | jpeg75 | native | 0.781 [0.738–0.822] | 0.793 [0.749–0.837] | 12.0% [3.6%–32.8%] | 33.6% [27.2%–46.8%] | 4.8% [2.4%–7.6%] | 33.6% [28.0%–39.6%] | 87.4% [80.7%–93.5%] | 68.8% | 72.8% [68.8%–76.6%] | 0.793 |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | social | native | 0.741 [0.697–0.785] | 0.769 [0.726–0.815] | 13.2% [3.2%–33.2%] | 35.2% [28.0%–46.0%] | 4.4% [2.0%–7.2%] | 34.8% [28.8%–40.8%] | 88.5% [82.0%–94.4%] | 66.7% | 71.4% [67.2%–75.2%] | 0.769 |

## Per generator (bundled: squash; candidates: native; app ensemble: as shipped)

Share classified correctly at 0.5 (for `real`: share *not* flagged as AI).

### deepaction · app as shipped

| Generator | video |
|---|---|
| real | 100.0% (n=100) |
| BDAnimateDiffLightning | 29.4% (n=17) |
| CogVideoX5B | 0.0% (n=17) |
| RunwayML | 0.0% (n=17) |
| StableDiffusion | 0.0% (n=16) |
| Veo | 0.0% (n=17) |
| VideoPoet | 0.0% (n=16) |

### deepaction · commfor-224 (app onnx)

| Generator | video |
|---|---|
| real | 81.0% (n=100) |
| BDAnimateDiffLightning | 100.0% (n=17) |
| CogVideoX5B | 82.4% (n=17) |
| RunwayML | 76.5% (n=17) |
| StableDiffusion | 100.0% (n=16) |
| Veo | 88.2% (n=17) |
| VideoPoet | 87.5% (n=16) |

### defactify · commfor-224 (app onnx)

| Generator | original | jpeg75 | social |
|---|---|---|---|
| real | 96.4% (n=250) | 96.8% (n=250) | 96.8% (n=250) |
| dalle3 | 88.0% (n=50) | 88.0% (n=50) | 88.0% (n=50) |
| midjourney6 | 74.0% (n=50) | 74.0% (n=50) | 74.0% (n=50) |
| sd21 | 100.0% (n=50) | 100.0% (n=50) | 100.0% (n=50) |
| sd3 | 96.0% (n=50) | 96.0% (n=50) | 96.0% (n=50) |
| sdxl | 96.0% (n=50) | 96.0% (n=50) | 96.0% (n=50) |

### df26 · app as shipped

| Generator | video |
|---|---|
| real | 100.0% (n=100) |
| Grok_Imagine | 50.0% (n=10) |
| HunyuanVideo_1.5_14b_i2v | 20.0% (n=10) |
| HunyuanVideo_1.5_14b_t2v | 10.0% (n=10) |
| Kling_3.0 | 10.0% (n=10) |
| LTX_2.3_distilled_i2v | 0.0% (n=10) |
| LTX_2.3_distilled_t2v | 0.0% (n=10) |
| Veo_3.1 | 0.0% (n=10) |
| Wan_2.2_14b_i2v | 0.0% (n=10) |
| Wan_2.2_14b_t2v | 0.0% (n=10) |
| Wan_2.6 | 40.0% (n=10) |

### df26 · commfor-224 (app onnx)

| Generator | video |
|---|---|
| real | 69.0% (n=100) |
| Grok_Imagine | 100.0% (n=10) |
| HunyuanVideo_1.5_14b_i2v | 60.0% (n=10) |
| HunyuanVideo_1.5_14b_t2v | 70.0% (n=10) |
| Kling_3.0 | 90.0% (n=10) |
| LTX_2.3_distilled_i2v | 30.0% (n=10) |
| LTX_2.3_distilled_t2v | 70.0% (n=10) |
| Veo_3.1 | 100.0% (n=10) |
| Wan_2.2_14b_i2v | 60.0% (n=10) |
| Wan_2.2_14b_t2v | 90.0% (n=10) |
| Wan_2.6 | 100.0% (n=10) |

### mj-dalle-sd-nbp · commfor-224 (app onnx)

| Generator | original | jpeg75 | social |
|---|---|---|---|
| real | 87.2% (n=250) | 87.6% (n=250) | 86.4% (n=250) |
| ai | 56.0% (n=250) | 49.2% (n=250) | 48.8% (n=250) |

## Calibration (original, squash)

When the model says X%, how often is the image actually AI?

### deepaction · app as shipped

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 1 | 9.9% | 0.0% |
| 0.1-0.2 | 50 | 17.0% | 30.0% |
| 0.2-0.3 | 93 | 24.5% | 48.4% |
| 0.3-0.4 | 41 | 33.9% | 65.9% |
| 0.4-0.5 | 10 | 44.3% | 80.0% |
| 0.5-0.6 | 3 | 57.9% | 100.0% |
| 0.6-0.7 | 2 | 63.2% | 100.0% |
| 0.7-0.8 | 0 | n/a | n/a |
| 0.8-0.9 | 0 | n/a | n/a |
| 0.9-1.0 | 0 | n/a | n/a |

### deepaction · commfor-224 (app onnx)

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 46 | 3.7% | 4.3% |
| 0.1-0.2 | 15 | 15.0% | 6.7% |
| 0.2-0.3 | 16 | 25.7% | 25.0% |
| 0.3-0.4 | 8 | 34.6% | 12.5% |
| 0.4-0.5 | 7 | 44.6% | 42.9% |
| 0.5-0.6 | 7 | 55.0% | 28.6% |
| 0.6-0.7 | 11 | 66.4% | 63.6% |
| 0.7-0.8 | 15 | 74.7% | 80.0% |
| 0.8-0.9 | 10 | 85.4% | 60.0% |
| 0.9-1.0 | 65 | 98.0% | 95.4% |

### defactify · commfor-224 (app onnx)

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 209 | 2.0% | 3.8% |
| 0.1-0.2 | 25 | 14.0% | 20.0% |
| 0.2-0.3 | 8 | 26.0% | 50.0% |
| 0.3-0.4 | 15 | 35.1% | 26.7% |
| 0.4-0.5 | 7 | 45.7% | 28.6% |
| 0.5-0.6 | 7 | 55.8% | 57.1% |
| 0.6-0.7 | 5 | 63.6% | 20.0% |
| 0.7-0.8 | 6 | 76.2% | 100.0% |
| 0.8-0.9 | 12 | 85.5% | 91.7% |
| 0.9-1.0 | 206 | 98.9% | 99.5% |

### df26 · app as shipped

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 0 | n/a | n/a |
| 0.1-0.2 | 14 | 18.6% | 7.1% |
| 0.2-0.3 | 77 | 25.2% | 35.1% |
| 0.3-0.4 | 64 | 34.6% | 56.2% |
| 0.4-0.5 | 32 | 43.4% | 71.9% |
| 0.5-0.6 | 11 | 53.3% | 100.0% |
| 0.6-0.7 | 2 | 66.7% | 100.0% |
| 0.7-0.8 | 0 | n/a | n/a |
| 0.8-0.9 | 0 | n/a | n/a |
| 0.9-1.0 | 0 | n/a | n/a |

### df26 · commfor-224 (app onnx)

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 48 | 4.0% | 18.8% |
| 0.1-0.2 | 19 | 14.5% | 31.6% |
| 0.2-0.3 | 11 | 24.9% | 36.4% |
| 0.3-0.4 | 7 | 34.8% | 14.3% |
| 0.4-0.5 | 7 | 46.0% | 42.9% |
| 0.5-0.6 | 5 | 54.2% | 40.0% |
| 0.6-0.7 | 11 | 65.3% | 45.5% |
| 0.7-0.8 | 10 | 75.9% | 40.0% |
| 0.8-0.9 | 20 | 84.4% | 50.0% |
| 0.9-1.0 | 62 | 97.9% | 90.3% |

### mj-dalle-sd-nbp · commfor-224 (app onnx)

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 236 | 2.5% | 26.3% |
| 0.1-0.2 | 36 | 14.6% | 44.4% |
| 0.2-0.3 | 21 | 24.8% | 47.6% |
| 0.3-0.4 | 19 | 35.4% | 68.4% |
| 0.4-0.5 | 16 | 45.2% | 56.2% |
| 0.5-0.6 | 17 | 54.5% | 47.1% |
| 0.6-0.7 | 11 | 64.6% | 63.6% |
| 0.7-0.8 | 14 | 74.9% | 71.4% |
| 0.8-0.9 | 26 | 85.0% | 84.6% |
| 0.9-1.0 | 104 | 97.5% | 89.4% |

