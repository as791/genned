## Model build parity

40 dataset images, app normalization. A logit-gap difference below ~0.05 is negligible after calibration (slopes are ~0.2).

| Check | Max \|gap diff\| | Mean | OK |
|---|---|---|---|
| commfor-224: PyTorch vs ONNX export, same input | 0.0000 | 0.0000 | yes |
| commfor-224: authors' preprocessing + PyTorch vs app preprocessing + ONNX | 0.0000 | 0.0000 | yes |
| bundled: fp32 vs fp16 weights | 0.0000 | 0.0000 | yes |
| commfor-224: fp32 vs fp16 weights | 0.0072 | 0.0023 | yes |
| ai-image-detector.onnx: loadable by the app's ONNX Runtime 1.19 (IR 8 ≤ 10, opset 17 ≤ 21) | – | – | yes |
| commfor-224.onnx: loadable by the app's ONNX Runtime 1.19 (IR 8 ≤ 10, opset 17 ≤ 21) | – | – | yes |

| File | fp32 MB | Shipped (fp16 weights) MB |
|---|---|---|
| ai-image-detector.onnx | 35.2 | 35.2 |
| commfor-224.onnx | 86.8 | 43.5 |
# App ensemble: bundled + Community Forensics 224

Scores come from the exact ONNX files the app bundles (fp16 weights). The ensemble score is the mean of both models' standardized logits; standardization is fit on the photo scores and shared with video: mean_d=-0.0905, std_d=3.4163, mean_c=-0.1274, std_c=5.1507.

### Photos: each model alone vs the ensemble

| Score | AUC defactify | AUC mj-dalle-sd-nbp | AI caught @5% FA defactify | AI caught @5% FA mj-dalle-sd-nbp |
|---|---|---|---|---|
| Bundled (two views) | 0.957 | 0.855 | 78.1% | 49.5% |
| Community Forensics 224 | 0.980 | 0.779 | 91.6% | 36.1% |
| **Ensemble** | 0.996 | 0.867 | 97.2% | 51.9% |

## Preprocess: `ensemble (photos)`

| Dataset | n | AUC | ECE raw | ECE fit-on-other-dataset | ECE pooled fit | >99%/<1% raw | >99%/<1% calibrated |
|---|---|---|---|---|---|---|---|
| defactify | 1500 | 0.996 | 0.258 | 0.080 | 0.045 | 0.0% | 27.9% |
| mj-dalle-sd-nbp | 1500 | 0.867 | 0.144 | 0.125 | 0.052 | 0.0% | 9.4% |

Pooled fit: **slope = 3.9263, intercept = 0.3819**  (P(ai) = sigmoid(slope · (ai − human) + intercept))

Worst case over every dataset × condition, calibrated scores:

| Threshold | Real images ≥ threshold (would show HIGH) | AI images < threshold (would show LOW) |
|---|---|---|
| 0.05 | 82.0% | 2.0% |
| 0.10 | 67.6% | 6.0% |
| 0.15 | 56.8% | 8.4% |
| 0.20 | 49.6% | 12.0% |
| 0.25 | 43.6% | 14.8% |
| 0.30 | 38.0% | 18.0% |
| 0.35 | 32.4% | 20.8% |
| 0.40 | 26.0% | 22.8% |
| 0.45 | 22.0% | 26.4% |
| 0.50 | 19.2% | 30.0% |
| 0.55 | 16.8% | 32.8% |
| 0.60 | 14.4% | 35.2% |
| 0.65 | 12.8% | 36.4% |
| 0.70 | 11.6% | 40.0% |
| 0.75 | 10.0% | 43.6% |
| 0.80 | 8.8% | 48.8% |
| 0.85 | 5.6% | 52.4% |
| 0.90 | 2.4% | 60.4% |
| 0.95 | 1.2% | 68.8% |

Recommendation: **HIGH ≥ 0.90**, **LOW < 0.15** → worst case 2.4% of real images shown HIGH (target ≤5%), 8.4% of AI images shown LOW (target ≤10%).

At the app's bands (HIGH ≥ 0.90, LOW < 0.15), worst case: **2.4% of real shown HIGH**, 8.4% of AI shown LOW, and at least 39.6% of AI shown HIGH.

### Video: each model alone vs the ensemble

| Score | AUC deepaction | AUC df26 | AI caught @5% FA deepaction | AI caught @5% FA df26 |
|---|---|---|---|---|
| Bundled (two views) | 0.731 | 0.764 | 26.0% | 20.0% |
| Community Forensics 224 | 0.923 | 0.818 | 67.0% | 55.0% |
| **Ensemble** | 0.894 | 0.825 | 55.0% | 47.0% |

## Preprocess: `ensemble (video)`

| Dataset | n | AUC | ECE raw | ECE fit-on-other-dataset | ECE pooled fit | >99%/<1% raw | >99%/<1% calibrated |
|---|---|---|---|---|---|---|---|
| deepaction | 200 | 0.894 | 0.207 | 0.103 | 0.075 | 0.0% | 3.0% |
| df26 | 200 | 0.825 | 0.172 | 0.122 | 0.083 | 0.0% | 1.5% |

Pooled fit: **slope = 3.0423, intercept = -1.1794**  (P(ai) = sigmoid(slope · (ai − human) + intercept))

Worst case over every dataset × condition, calibrated scores:

| Threshold | Real images ≥ threshold (would show HIGH) | AI images < threshold (would show LOW) |
|---|---|---|
| 0.05 | 96.0% | 0.0% |
| 0.10 | 91.0% | 1.0% |
| 0.15 | 85.0% | 4.0% |
| 0.20 | 74.0% | 6.0% |
| 0.25 | 64.0% | 9.0% |
| 0.30 | 55.0% | 13.0% |
| 0.35 | 45.0% | 14.0% |
| 0.40 | 40.0% | 16.0% |
| 0.45 | 38.0% | 21.0% |
| 0.50 | 32.0% | 28.0% |
| 0.55 | 29.0% | 31.0% |
| 0.60 | 24.0% | 38.0% |
| 0.65 | 16.0% | 46.0% |
| 0.70 | 12.0% | 54.0% |
| 0.75 | 8.0% | 58.0% |
| 0.80 | 8.0% | 64.0% |
| 0.85 | 5.0% | 68.0% |
| 0.90 | 1.0% | 77.0% |
| 0.95 | 0.0% | 86.0% |

Recommendation: **HIGH ≥ 0.85**, **LOW < 0.25** → worst case 5.0% of real images shown HIGH (target ≤5%), 9.0% of AI images shown LOW (target ≤10%).

At the app's bands (HIGH ≥ 0.90, LOW < 0.15), worst case: **1.0% of real shown HIGH**, 4.0% of AI shown LOW, and at least 23.0% of AI shown HIGH.

# Genned detector accuracy benchmark

Model: bundled `Dafilab/ai-image-detector` ONNX export. `squash` = what the app does today; `social` = long edge ≤1080 + JPEG q75 (Instagram re-upload). Every condition then gets the app's own normalization (long edge ≤2048, JPEG q92), as on-device. Threshold 0.5 for accuracy/FPR/FNR; bands use the app's LOW <15% / HIGH ≥90% (meaningful for calibrated rows such as 'app as shipped').

> If the model was trained on one of these datasets, its numbers there are inflated. Treat a dataset that scores far better than the others with suspicion.

## Overall

| Dataset | Model | Condition | Preprocess | n (AI/real) | AUC | Accuracy | FPR (real→AI) | FNR (AI missed) | Real shown HIGH | AI shown LOW | ECE | Scores >99% or <1% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepaction | app as shipped | video | video5 | 100/100 | 0.731 | 52.0% | 0.0% | 96.0% | 0.0% | 1.0% | 0.249 | 0.0% |
| deepaction | commfor-224 (app onnx) | video | video5 | 100/100 | 0.923 | 85.0% | 19.0% | 11.0% | 3.0% | 3.0% | 0.054 | 23.5% |
| defactify | app as shipped | original | avg | 250/250 | 0.957 | 86.8% | 8.0% | 18.4% | 0.4% | 3.2% | 0.064 | 9.6% |
| defactify | app as shipped | jpeg75 | avg | 250/250 | 0.957 | 87.0% | 8.0% | 18.0% | 0.4% | 3.2% | 0.057 | 9.8% |
| defactify | app as shipped | social | avg | 250/250 | 0.957 | 87.0% | 8.0% | 18.0% | 0.4% | 3.2% | 0.057 | 9.8% |
| defactify | commfor-224 (app onnx) | original | native | 250/250 | 0.981 | 93.6% | 3.6% | 9.2% | 0.4% | 4.8% | 0.031 | 51.4% |
| defactify | commfor-224 (app onnx) | jpeg75 | native | 250/250 | 0.980 | 93.8% | 3.2% | 9.2% | 0.4% | 4.8% | 0.028 | 50.6% |
| defactify | commfor-224 (app onnx) | social | native | 250/250 | 0.980 | 93.8% | 3.2% | 9.2% | 0.4% | 4.8% | 0.028 | 50.6% |
| df26 | app as shipped | video | video5 | 100/100 | 0.764 | 54.0% | 0.0% | 92.0% | 0.0% | 0.0% | 0.192 | 0.0% |
| df26 | commfor-224 (app onnx) | video | video5 | 100/100 | 0.818 | 73.0% | 31.0% | 23.0% | 6.0% | 14.0% | 0.157 | 25.0% |
| mj-dalle-sd-nbp | app as shipped | original | avg | 250/250 | 0.874 | 80.2% | 24.4% | 15.2% | 3.2% | 3.2% | 0.056 | 4.8% |
| mj-dalle-sd-nbp | app as shipped | jpeg75 | avg | 250/250 | 0.837 | 76.6% | 24.0% | 22.8% | 3.2% | 5.6% | 0.052 | 3.8% |
| mj-dalle-sd-nbp | app as shipped | social | avg | 250/250 | 0.855 | 76.2% | 29.6% | 18.0% | 4.0% | 2.4% | 0.060 | 5.6% |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | original | native | 250/250 | 0.813 | 71.6% | 12.8% | 44.0% | 4.4% | 28.4% | 0.180 | 31.6% |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | jpeg75 | native | 250/250 | 0.781 | 68.4% | 12.4% | 50.8% | 4.8% | 33.6% | 0.211 | 30.6% |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | social | native | 250/250 | 0.741 | 67.6% | 13.6% | 51.2% | 4.4% | 34.8% | 0.215 | 26.4% |

## Key metrics with 95% confidence intervals

Intervals by stratified bootstrap (1,000 resamples). AP = average precision. *Caught @1% / @5% FA* = share of AI images caught when at most 1% / 5% of real images are flagged. *"Likely AI" right* = share of HIGH answers that are AI, at this dataset's real/AI mix. *Answered* = share not UNCERTAIN. The last three use the app's bands and only mean something for calibrated rows (app as shipped, app ensemble).

| Dataset | Model | Condition | Preprocess | AUC | AP | Caught @1% FA | Caught @5% FA | Real shown HIGH | AI shown LOW | "Likely AI" right | "Likely not" right | Answered | Mean AP per generator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepaction | app as shipped | video | video5 | 0.731 [0.662–0.798] | 0.742 [0.677–0.810] | 19.0% [7.0%–29.0%] | 26.0% [14.0%–38.0%] | 0.0% [0.0%–0.0%] | 1.0% [0.0%–3.0%] | n/a | 90.9% | 5.5% [2.5%–9.0%] | 0.390 |
| deepaction | commfor-224 (app onnx) | video | video5 | 0.923 [0.883–0.957] | 0.930 [0.894–0.961] | 52.0% [26.0%–71.0%] | 67.0% [50.0%–84.0%] | 3.0% [0.0%–7.0%] | 3.0% [0.0%–6.0%] | 95.4% [90.1%–100.0%] | 94.4% | 59.5% [52.0%–66.0%] | 0.734 |
| defactify | app as shipped | original | avg | 0.957 [0.940–0.971] | 0.961 [0.946–0.974] | 65.2% [42.4%–77.6%] | 78.4% [72.4%–84.4%] | 0.4% [0.0%–1.2%] | 3.2% [1.2%–5.2%] | 99.2% [97.5%–100.0%] | 95.6% | 62.2% [58.2%–66.0%] | 0.876 |
| defactify | app as shipped | jpeg75 | avg | 0.957 [0.941–0.971] | 0.962 [0.946–0.974] | 64.0% [42.4%–78.4%] | 78.0% [72.4%–84.4%] | 0.4% [0.0%–1.2%] | 3.2% [1.2%–5.2%] | 99.2% [97.5%–100.0%] | 95.7% | 62.2% [58.2%–66.0%] | 0.876 |
| defactify | app as shipped | social | avg | 0.957 [0.941–0.971] | 0.962 [0.946–0.974] | 64.0% [42.4%–78.4%] | 78.0% [72.4%–84.4%] | 0.4% [0.0%–1.2%] | 3.2% [1.2%–5.2%] | 99.2% [97.5%–100.0%] | 95.7% | 62.2% [58.2%–66.0%] | 0.876 |
| defactify | commfor-224 (app onnx) | original | native | 0.981 [0.969–0.990] | 0.984 [0.976–0.992] | 88.8% [78.0%–92.8%] | 91.6% [87.2%–95.2%] | 0.4% [0.0%–1.2%] | 4.8% [2.0%–7.6%] | 99.5% [98.5%–100.0%] | 94.7% | 86.6% [83.2%–89.6%] | 0.952 |
| defactify | commfor-224 (app onnx) | jpeg75 | native | 0.980 [0.969–0.990] | 0.984 [0.976–0.991] | 88.8% [78.8%–92.8%] | 91.6% [87.2%–94.8%] | 0.4% [0.0%–1.2%] | 4.8% [2.0%–7.6%] | 99.5% [98.5%–100.0%] | 94.7% | 86.6% [83.4%–89.6%] | 0.952 |
| defactify | commfor-224 (app onnx) | social | native | 0.980 [0.969–0.990] | 0.984 [0.976–0.991] | 88.8% [78.8%–92.8%] | 91.6% [87.2%–94.8%] | 0.4% [0.0%–1.2%] | 4.8% [2.0%–7.6%] | 99.5% [98.5%–100.0%] | 94.7% | 86.6% [83.4%–89.6%] | 0.952 |
| df26 | app as shipped | video | video5 | 0.764 [0.700–0.827] | 0.746 [0.679–0.819] | 10.0% [5.0%–21.0%] | 20.0% [7.0%–43.0%] | 0.0% [0.0%–0.0%] | 0.0% [0.0%–0.0%] | n/a | n/a | 0.0% [0.0%–0.0%] | 0.310 |
| df26 | commfor-224 (app onnx) | video | video5 | 0.818 [0.760–0.869] | 0.859 [0.816–0.899] | 47.0% [38.0%–59.0%] | 55.0% [43.0%–65.0%] | 6.0% [2.0%–11.0%] | 14.0% [8.0%–21.0%] | 90.3% [82.9%–96.6%] | 76.3% | 60.5% [53.5%–67.0%] | 0.603 |
| mj-dalle-sd-nbp | app as shipped | original | avg | 0.874 [0.842–0.904] | 0.877 [0.842–0.907] | 19.6% [13.6%–41.6%] | 51.6% [38.8%–60.4%] | 3.2% [1.2%–5.6%] | 3.2% [1.2%–5.6%] | 93.1% [88.3%–97.3%] | 91.8% | 42.6% [38.6%–46.4%] | 0.877 |
| mj-dalle-sd-nbp | app as shipped | jpeg75 | avg | 0.837 [0.801–0.871] | 0.844 [0.803–0.878] | 15.6% [8.4%–36.0%] | 44.8% [32.0%–55.6%] | 3.2% [1.2%–5.6%] | 5.6% [2.8%–8.8%] | 91.8% [85.9%–96.9%] | 86.7% | 40.6% [36.2%–44.6%] | 0.844 |
| mj-dalle-sd-nbp | app as shipped | social | avg | 0.855 [0.821–0.888] | 0.858 [0.819–0.893] | 19.6% [13.6%–36.4%] | 47.2% [31.2%–60.0%] | 4.0% [1.6%–6.4%] | 2.4% [0.8%–4.8%] | 91.3% [86.1%–96.0%] | 93.5% | 41.4% [37.4%–45.2%] | 0.858 |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | original | native | 0.813 [0.772–0.850] | 0.824 [0.782–0.863] | 20.8% [4.8%–36.8%] | 39.2% [30.8%–53.6%] | 4.4% [2.0%–6.8%] | 28.4% [22.8%–34.0%] | 89.4% [83.3%–94.8%] | 72.2% | 71.8% [67.8%–75.4%] | 0.824 |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | jpeg75 | native | 0.781 [0.738–0.822] | 0.793 [0.749–0.837] | 12.0% [3.6%–32.8%] | 33.6% [27.2%–46.8%] | 4.8% [2.4%–7.6%] | 33.6% [28.0%–39.6%] | 87.4% [80.7%–93.5%] | 68.8% | 72.8% [68.8%–76.6%] | 0.793 |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | social | native | 0.741 [0.697–0.785] | 0.769 [0.726–0.815] | 13.2% [3.2%–33.2%] | 35.2% [28.0%–46.0%] | 4.4% [2.0%–7.2%] | 34.8% [28.8%–40.8%] | 88.5% [82.0%–94.4%] | 66.7% | 71.4% [67.2%–75.2%] | 0.769 |

## Per generator (bundled: squash; candidates: native; app ensemble: as shipped)

Share classified correctly at 0.5 (for `real`: share *not* flagged as AI).

### deepaction · app as shipped

| Generator | video |
|---|---|
| real | 100.0% (n=100) |
| BDAnimateDiffLightning | 23.5% (n=17) |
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
| Grok_Imagine | 40.0% (n=10) |
| HunyuanVideo_1.5_14b_i2v | 10.0% (n=10) |
| HunyuanVideo_1.5_14b_t2v | 10.0% (n=10) |
| Kling_3.0 | 10.0% (n=10) |
| LTX_2.3_distilled_i2v | 0.0% (n=10) |
| LTX_2.3_distilled_t2v | 0.0% (n=10) |
| Veo_3.1 | 0.0% (n=10) |
| Wan_2.2_14b_i2v | 0.0% (n=10) |
| Wan_2.2_14b_t2v | 0.0% (n=10) |
| Wan_2.6 | 10.0% (n=10) |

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
| 0.0-0.1 | 1 | 9.6% | 0.0% |
| 0.1-0.2 | 57 | 16.9% | 24.6% |
| 0.2-0.3 | 91 | 24.1% | 52.7% |
| 0.3-0.4 | 41 | 33.8% | 68.3% |
| 0.4-0.5 | 6 | 43.4% | 100.0% |
| 0.5-0.6 | 3 | 54.2% | 100.0% |
| 0.6-0.7 | 1 | 60.0% | 100.0% |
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
| 0.1-0.2 | 11 | 18.0% | 9.1% |
| 0.2-0.3 | 87 | 25.2% | 33.3% |
| 0.3-0.4 | 63 | 34.4% | 61.9% |
| 0.4-0.5 | 31 | 43.7% | 74.2% |
| 0.5-0.6 | 7 | 52.9% | 100.0% |
| 0.6-0.7 | 1 | 62.4% | 100.0% |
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

