## Model build parity

40 dataset images, app normalization. A logit-gap difference below ~0.05 is negligible after calibration (slopes are ~0.2).

| Check | Max \|gap diff\| | Mean | OK |
|---|---|---|---|
| commfor-224: PyTorch vs ONNX export, same input | 0.0000 | 0.0000 | yes |
| commfor-224: authors' preprocessing + PyTorch vs app preprocessing + ONNX | 0.0000 | 0.0000 | yes |
| bundled: fp32 vs fp16 weights | 0.0228 | 0.0062 | yes |
| commfor-224: fp32 vs fp16 weights | 0.0100 | 0.0033 | yes |
| ai-image-detector.onnx: loadable by the app's ONNX Runtime 1.19 (IR 8 ≤ 10, opset 17 ≤ 21) | – | – | yes |
| commfor-224.onnx: loadable by the app's ONNX Runtime 1.19 (IR 8 ≤ 10, opset 17 ≤ 21) | – | – | yes |

| File | fp32 MB | Shipped (fp16 weights) MB |
|---|---|---|
| ai-image-detector.onnx | 70.1 | 35.2 |
| commfor-224.onnx | 86.8 | 43.5 |
# App ensemble: bundled + Community Forensics 224

Scores come from the exact ONNX files the app bundles (fp16 weights). The ensemble score is the mean of both models' standardized logits; standardization is fit on the photo scores and shared with video: mean_d=0.2911, std_d=3.6831, mean_c=-1.4826, std_c=6.0167.

### Photos: each model alone vs the ensemble

| Score | AUC defactify | AUC mj-dalle-sd-nbp | AI caught @5% FA defactify | AI caught @5% FA mj-dalle-sd-nbp |
|---|---|---|---|---|
| Bundled (two views) | 0.956 | 0.838 | 78.1% | 43.7% |
| Community Forensics 224 | 0.986 | 0.794 | 94.4% | 36.3% |
| **Ensemble** | 0.996 | 0.863 | 98.0% | 51.1% |

## Preprocess: `ensemble (photos)`

| Dataset | n | AUC | ECE raw | ECE fit-on-other-dataset | ECE pooled fit | >99%/<1% raw | >99%/<1% calibrated |
|---|---|---|---|---|---|---|---|
| defactify | 1500 | 0.996 | 0.261 | 0.085 | 0.047 | 0.0% | 27.1% |
| mj-dalle-sd-nbp | 1500 | 0.863 | 0.154 | 0.109 | 0.055 | 0.0% | 8.1% |

Pooled fit: **slope = 3.8063, intercept = 0.2856**  (P(ai) = sigmoid(slope · (ai − human) + intercept))

Worst case over every dataset × condition, calibrated scores:

| Threshold | Real images ≥ threshold (would show HIGH) | AI images < threshold (would show LOW) |
|---|---|---|
| 0.05 | 79.6% | 2.8% |
| 0.10 | 68.0% | 6.0% |
| 0.15 | 56.8% | 8.0% |
| 0.20 | 48.8% | 12.0% |
| 0.25 | 41.6% | 14.8% |
| 0.30 | 37.2% | 16.8% |
| 0.35 | 31.6% | 18.4% |
| 0.40 | 27.2% | 20.0% |
| 0.45 | 22.4% | 22.4% |
| 0.50 | 19.2% | 26.0% |
| 0.55 | 16.4% | 29.6% |
| 0.60 | 15.2% | 33.2% |
| 0.65 | 13.6% | 38.0% |
| 0.70 | 11.6% | 41.6% |
| 0.75 | 9.6% | 44.8% |
| 0.80 | 6.8% | 48.4% |
| 0.85 | 4.0% | 53.6% |
| 0.90 | 2.4% | 60.4% |
| 0.95 | 2.0% | 70.4% |

Recommendation: **HIGH ≥ 0.85**, **LOW < 0.15** → worst case 4.0% of real images shown HIGH (target ≤5%), 8.0% of AI images shown LOW (target ≤10%).

At the app's bands (HIGH ≥ 0.90, LOW < 0.15), worst case: **2.4% of real shown HIGH**, 8.0% of AI shown LOW, and at least 39.6% of AI shown HIGH.

### Video: each model alone vs the ensemble

| Score | AUC deepaction | AUC df26 | AI caught @5% FA deepaction | AI caught @5% FA df26 |
|---|---|---|---|---|
| Bundled (two views) | 0.712 | 0.769 | 25.0% | 24.0% |
| Community Forensics 224 | 0.868 | 0.826 | 53.0% | 57.0% |
| **Ensemble** | 0.860 | 0.832 | 42.0% | 49.0% |

## Preprocess: `ensemble (video)`

| Dataset | n | AUC | ECE raw | ECE fit-on-other-dataset | ECE pooled fit | >99%/<1% raw | >99%/<1% calibrated |
|---|---|---|---|---|---|---|---|
| deepaction | 200 | 0.860 | 0.162 | 0.139 | 0.092 | 0.0% | 2.5% |
| df26 | 200 | 0.832 | 0.182 | 0.148 | 0.090 | 0.0% | 1.0% |

Pooled fit: **slope = 2.9166, intercept = -1.0337**  (P(ai) = sigmoid(slope · (ai − human) + intercept))

Worst case over every dataset × condition, calibrated scores:

| Threshold | Real images ≥ threshold (would show HIGH) | AI images < threshold (would show LOW) |
|---|---|---|
| 0.05 | 99.0% | 0.0% |
| 0.10 | 98.0% | 0.0% |
| 0.15 | 90.0% | 3.0% |
| 0.20 | 80.0% | 7.0% |
| 0.25 | 71.0% | 12.0% |
| 0.30 | 62.0% | 16.0% |
| 0.35 | 51.0% | 20.0% |
| 0.40 | 43.0% | 28.0% |
| 0.45 | 38.0% | 33.0% |
| 0.50 | 32.0% | 37.0% |
| 0.55 | 27.0% | 41.0% |
| 0.60 | 23.0% | 46.0% |
| 0.65 | 19.0% | 52.0% |
| 0.70 | 12.0% | 60.0% |
| 0.75 | 9.0% | 64.0% |
| 0.80 | 7.0% | 69.0% |
| 0.85 | 4.0% | 76.0% |
| 0.90 | 0.0% | 85.0% |
| 0.95 | 0.0% | 90.0% |

Recommendation: **HIGH ≥ 0.85**, **LOW < 0.20** → worst case 4.0% of real images shown HIGH (target ≤5%), 7.0% of AI images shown LOW (target ≤10%).

At the app's bands (HIGH ≥ 0.90, LOW < 0.15), worst case: **0.0% of real shown HIGH**, 3.0% of AI shown LOW, and at least 15.0% of AI shown HIGH.

# Genned detector accuracy benchmark

Model: bundled `Dafilab/ai-image-detector` ONNX export. `squash` = what the app does today; `social` = long edge ≤1080 + JPEG q75 (Instagram re-upload). Every condition then gets the app's own normalization (long edge ≤2048, JPEG q92), as on-device. Threshold 0.5 for accuracy/FPR/FNR; bands use the app's LOW <15% / HIGH ≥90% (meaningful for calibrated rows such as 'app as shipped').

> If the model was trained on one of these datasets, its numbers there are inflated. Treat a dataset that scores far better than the others with suspicion.

## Overall

| Dataset | Model | Condition | Preprocess | n (AI/real) | AUC | Accuracy | FPR (real→AI) | FNR (AI missed) | Real shown HIGH | AI shown LOW | ECE | Scores >99% or <1% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepaction | app as shipped | video | video5 | 100/100 | 0.712 | 52.5% | 0.0% | 95.0% | 0.0% | 0.0% | 0.239 | 0.0% |
| deepaction | commfor-224 (app onnx) | video | video5 | 100/100 | 0.868 | 77.0% | 12.0% | 34.0% | 1.0% | 20.0% | 0.135 | 31.5% |
| defactify | app as shipped | original | avg | 250/250 | 0.956 | 87.2% | 8.4% | 17.2% | 0.0% | 2.8% | 0.057 | 7.0% |
| defactify | app as shipped | jpeg75 | avg | 250/250 | 0.956 | 86.8% | 9.2% | 17.2% | 0.0% | 2.8% | 0.064 | 7.4% |
| defactify | app as shipped | social | avg | 250/250 | 0.956 | 86.8% | 9.2% | 17.2% | 0.0% | 2.8% | 0.064 | 7.4% |
| defactify | commfor-224 (app onnx) | original | native | 250/250 | 0.986 | 92.8% | 2.0% | 12.4% | 0.0% | 5.6% | 0.057 | 70.0% |
| defactify | commfor-224 (app onnx) | jpeg75 | native | 250/250 | 0.986 | 92.6% | 1.6% | 13.2% | 0.0% | 5.6% | 0.058 | 70.2% |
| defactify | commfor-224 (app onnx) | social | native | 250/250 | 0.986 | 92.6% | 1.6% | 13.2% | 0.0% | 5.6% | 0.058 | 70.2% |
| df26 | app as shipped | video | video5 | 100/100 | 0.769 | 56.0% | 0.0% | 88.0% | 0.0% | 0.0% | 0.187 | 0.0% |
| df26 | commfor-224 (app onnx) | video | video5 | 100/100 | 0.826 | 73.0% | 26.0% | 28.0% | 2.0% | 15.0% | 0.140 | 25.5% |
| mj-dalle-sd-nbp | app as shipped | original | avg | 250/250 | 0.860 | 76.6% | 23.2% | 23.6% | 2.4% | 4.0% | 0.058 | 3.2% |
| mj-dalle-sd-nbp | app as shipped | jpeg75 | avg | 250/250 | 0.817 | 75.2% | 22.0% | 27.6% | 2.8% | 6.0% | 0.058 | 2.0% |
| mj-dalle-sd-nbp | app as shipped | social | avg | 250/250 | 0.837 | 75.6% | 26.8% | 22.0% | 4.0% | 3.6% | 0.049 | 3.2% |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | original | native | 250/250 | 0.812 | 70.4% | 10.0% | 49.2% | 4.0% | 34.4% | 0.213 | 44.8% |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | jpeg75 | native | 250/250 | 0.794 | 68.2% | 10.0% | 53.6% | 4.4% | 38.0% | 0.246 | 45.2% |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | social | native | 250/250 | 0.775 | 66.6% | 12.0% | 54.8% | 4.0% | 38.8% | 0.244 | 43.6% |

## Key metrics with 95% confidence intervals

Intervals by stratified bootstrap (1,000 resamples). AP = average precision. *Caught @1% / @5% FA* = share of AI images caught when at most 1% / 5% of real images are flagged. *"Likely AI" right* = share of HIGH answers that are AI, at this dataset's real/AI mix. *Answered* = share not UNCERTAIN. The last three use the app's bands and only mean something for calibrated rows (app as shipped, app ensemble).

| Dataset | Model | Condition | Preprocess | AUC | AP | Caught @1% FA | Caught @5% FA | Real shown HIGH | AI shown LOW | "Likely AI" right | "Likely not" right | Answered | Mean AP per generator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepaction | app as shipped | video | video5 | 0.712 [0.641–0.783] | 0.723 [0.657–0.792] | 13.0% [5.0%–25.0%] | 25.0% [11.0%–40.0%] | 0.0% [0.0%–0.0%] | 0.0% [0.0%–0.0%] | n/a | 100.0% | 4.5% [2.0%–7.5%] | 0.361 |
| deepaction | commfor-224 (app onnx) | video | video5 | 0.868 [0.818–0.911] | 0.881 [0.839–0.919] | 47.0% [28.0%–59.0%] | 53.0% [41.0%–67.0%] | 1.0% [0.0%–3.0%] | 20.0% [12.0%–28.0%] | 97.8% [93.0%–100.0%] | 78.0% | 68.5% [62.5%–75.0%] | 0.635 |
| defactify | app as shipped | original | avg | 0.956 [0.938–0.971] | 0.961 [0.946–0.973] | 64.4% [48.4%–74.0%] | 78.8% [70.4%–84.8%] | 0.0% [0.0%–0.0%] | 2.8% [0.8%–5.2%] | 100.0% [100.0%–100.0%] | 95.9% | 55.8% [51.6%–60.0%] | 0.875 |
| defactify | app as shipped | jpeg75 | avg | 0.956 [0.939–0.971] | 0.960 [0.946–0.973] | 64.0% [47.6%–75.2%] | 78.0% [71.6%–83.6%] | 0.0% [0.0%–0.0%] | 2.8% [0.8%–5.2%] | 100.0% [100.0%–100.0%] | 95.9% | 55.0% [50.8%–59.4%] | 0.874 |
| defactify | app as shipped | social | avg | 0.956 [0.939–0.971] | 0.960 [0.946–0.973] | 64.0% [47.6%–75.2%] | 78.0% [71.6%–83.6%] | 0.0% [0.0%–0.0%] | 2.8% [0.8%–5.2%] | 100.0% [100.0%–100.0%] | 95.9% | 55.0% [50.8%–59.4%] | 0.874 |
| defactify | commfor-224 (app onnx) | original | native | 0.986 [0.978–0.993] | 0.988 [0.981–0.994] | 79.6% [74.0%–93.2%] | 94.4% [90.4%–97.2%] | 0.0% [0.0%–0.0%] | 5.6% [2.8%–8.8%] | 100.0% [100.0%–100.0%] | 94.5% | 88.2% [85.4%–91.0%] | 0.956 |
| defactify | commfor-224 (app onnx) | jpeg75 | native | 0.986 [0.978–0.993] | 0.988 [0.981–0.994] | 80.8% [73.6%–92.8%] | 94.4% [90.4%–97.2%] | 0.0% [0.0%–0.0%] | 5.6% [2.8%–8.8%] | 100.0% [100.0%–100.0%] | 94.5% | 88.4% [85.6%–91.2%] | 0.957 |
| defactify | commfor-224 (app onnx) | social | native | 0.986 [0.978–0.993] | 0.988 [0.981–0.994] | 80.8% [73.6%–92.8%] | 94.4% [90.4%–97.2%] | 0.0% [0.0%–0.0%] | 5.6% [2.8%–8.8%] | 100.0% [100.0%–100.0%] | 94.5% | 88.4% [85.6%–91.2%] | 0.957 |
| df26 | app as shipped | video | video5 | 0.769 [0.705–0.830] | 0.761 [0.699–0.824] | 14.0% [7.0%–30.0%] | 24.0% [11.0%–42.0%] | 0.0% [0.0%–0.0%] | 0.0% [0.0%–0.0%] | n/a | n/a | 0.0% [0.0%–0.0%] | 0.342 |
| df26 | commfor-224 (app onnx) | video | video5 | 0.826 [0.768–0.877] | 0.868 [0.827–0.907] | 51.0% [42.0%–62.0%] | 57.0% [45.0%–68.0%] | 2.0% [0.0%–5.0%] | 15.0% [9.0%–22.0%] | 96.2% [90.4%–100.0%] | 77.3% | 59.5% [52.0%–66.0%] | 0.630 |
| mj-dalle-sd-nbp | app as shipped | original | avg | 0.860 [0.826–0.891] | 0.865 [0.828–0.897] | 21.6% [12.4%–40.8%] | 50.0% [36.4%–59.2%] | 2.4% [0.8%–4.4%] | 4.0% [1.6%–6.8%] | 94.0% [88.8%–98.0%] | 90.1% | 40.2% [36.0%–44.6%] | 0.865 |
| mj-dalle-sd-nbp | app as shipped | jpeg75 | avg | 0.817 [0.776–0.853] | 0.826 [0.783–0.863] | 17.2% [7.6%–34.8%] | 40.0% [29.6%–51.6%] | 2.8% [0.8%–4.8%] | 6.0% [3.2%–9.6%] | 92.0% [85.7%–97.3%] | 85.3% | 37.8% [33.6%–41.8%] | 0.826 |
| mj-dalle-sd-nbp | app as shipped | social | avg | 0.837 [0.801–0.873] | 0.841 [0.802–0.877] | 17.6% [11.2%–34.4%] | 41.6% [30.0%–53.2%] | 4.0% [2.0%–6.4%] | 3.6% [1.6%–6.4%] | 90.2% [84.2%–95.1%] | 90.0% | 38.4% [34.2%–42.6%] | 0.841 |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | original | native | 0.812 [0.775–0.846] | 0.822 [0.783–0.860] | 17.6% [8.8%–36.0%] | 37.2% [29.2%–51.6%] | 4.0% [1.6%–6.8%] | 34.4% [28.8%–40.4%] | 89.2% [82.8%–95.1%] | 69.4% | 74.8% [71.0%–78.6%] | 0.822 |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | jpeg75 | native | 0.794 [0.755–0.832] | 0.801 [0.759–0.842] | 15.6% [6.8%–31.6%] | 36.0% [24.4%–47.2%] | 4.4% [2.0%–7.2%] | 38.0% [31.6%–44.0%] | 87.2% [80.0%–93.9%] | 67.1% | 75.0% [70.8%–78.4%] | 0.801 |
| mj-dalle-sd-nbp | commfor-224 (app onnx) | social | native | 0.775 [0.734–0.815] | 0.788 [0.747–0.830] | 13.2% [8.0%–31.2%] | 32.8% [25.6%–44.8%] | 4.0% [2.0%–6.8%] | 38.8% [32.8%–44.4%] | 88.1% [80.3%–94.2%] | 66.8% | 75.2% [71.4%–78.6%] | 0.788 |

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
| real | 88.0% (n=100) |
| BDAnimateDiffLightning | 100.0% (n=17) |
| CogVideoX5B | 41.2% (n=17) |
| RunwayML | 47.1% (n=17) |
| StableDiffusion | 93.8% (n=16) |
| Veo | 47.1% (n=17) |
| VideoPoet | 68.8% (n=16) |

### defactify · commfor-224 (app onnx)

| Generator | original | jpeg75 | social |
|---|---|---|---|
| real | 98.0% (n=250) | 98.4% (n=250) | 98.4% (n=250) |
| dalle3 | 92.0% (n=50) | 90.0% (n=50) | 90.0% (n=50) |
| midjourney6 | 58.0% (n=50) | 58.0% (n=50) | 58.0% (n=50) |
| sd21 | 98.0% (n=50) | 98.0% (n=50) | 98.0% (n=50) |
| sd3 | 94.0% (n=50) | 92.0% (n=50) | 92.0% (n=50) |
| sdxl | 96.0% (n=50) | 96.0% (n=50) | 96.0% (n=50) |

### df26 · app as shipped

| Generator | video |
|---|---|
| real | 100.0% (n=100) |
| Grok_Imagine | 50.0% (n=10) |
| HunyuanVideo_1.5_14b_i2v | 10.0% (n=10) |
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
| real | 74.0% (n=100) |
| Grok_Imagine | 100.0% (n=10) |
| HunyuanVideo_1.5_14b_i2v | 50.0% (n=10) |
| HunyuanVideo_1.5_14b_t2v | 50.0% (n=10) |
| Kling_3.0 | 100.0% (n=10) |
| LTX_2.3_distilled_i2v | 20.0% (n=10) |
| LTX_2.3_distilled_t2v | 70.0% (n=10) |
| Veo_3.1 | 100.0% (n=10) |
| Wan_2.2_14b_i2v | 40.0% (n=10) |
| Wan_2.2_14b_t2v | 90.0% (n=10) |
| Wan_2.6 | 100.0% (n=10) |

### mj-dalle-sd-nbp · commfor-224 (app onnx)

| Generator | original | jpeg75 | social |
|---|---|---|---|
| real | 90.0% (n=250) | 90.0% (n=250) | 88.0% (n=250) |
| ai | 50.8% (n=250) | 46.4% (n=250) | 45.2% (n=250) |

## Calibration (original, squash)

When the model says X%, how often is the image actually AI?

### deepaction · app as shipped

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 1 | 9.7% | 0.0% |
| 0.1-0.2 | 54 | 17.1% | 31.5% |
| 0.2-0.3 | 90 | 24.7% | 48.9% |
| 0.3-0.4 | 41 | 34.0% | 63.4% |
| 0.4-0.5 | 9 | 44.2% | 88.9% |
| 0.5-0.6 | 3 | 56.4% | 100.0% |
| 0.6-0.7 | 2 | 62.0% | 100.0% |
| 0.7-0.8 | 0 | n/a | n/a |
| 0.8-0.9 | 0 | n/a | n/a |
| 0.9-1.0 | 0 | n/a | n/a |

### deepaction · commfor-224 (app onnx)

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 83 | 2.7% | 19.3% |
| 0.1-0.2 | 12 | 14.1% | 66.7% |
| 0.2-0.3 | 11 | 23.1% | 27.3% |
| 0.3-0.4 | 9 | 33.7% | 55.6% |
| 0.4-0.5 | 7 | 44.9% | 28.6% |
| 0.5-0.6 | 3 | 54.3% | 66.7% |
| 0.6-0.7 | 8 | 64.8% | 62.5% |
| 0.7-0.8 | 9 | 73.6% | 66.7% |
| 0.8-0.9 | 12 | 84.3% | 66.7% |
| 0.9-1.0 | 46 | 98.1% | 97.8% |

### defactify · commfor-224 (app onnx)

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 250 | 0.7% | 5.6% |
| 0.1-0.2 | 6 | 14.4% | 33.3% |
| 0.2-0.3 | 6 | 23.6% | 66.7% |
| 0.3-0.4 | 10 | 35.1% | 70.0% |
| 0.4-0.5 | 4 | 43.9% | 100.0% |
| 0.5-0.6 | 7 | 54.9% | 85.7% |
| 0.6-0.7 | 5 | 64.1% | 80.0% |
| 0.7-0.8 | 12 | 74.9% | 91.7% |
| 0.8-0.9 | 12 | 84.2% | 83.3% |
| 0.9-1.0 | 188 | 99.1% | 100.0% |

### df26 · app as shipped

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 0 | n/a | n/a |
| 0.1-0.2 | 12 | 18.4% | 8.3% |
| 0.2-0.3 | 79 | 25.1% | 34.2% |
| 0.3-0.4 | 65 | 34.6% | 56.9% |
| 0.4-0.5 | 32 | 43.6% | 71.9% |
| 0.5-0.6 | 10 | 53.1% | 100.0% |
| 0.6-0.7 | 2 | 65.7% | 100.0% |
| 0.7-0.8 | 0 | n/a | n/a |
| 0.8-0.9 | 0 | n/a | n/a |
| 0.9-1.0 | 0 | n/a | n/a |

### df26 · commfor-224 (app onnx)

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 56 | 2.7% | 23.2% |
| 0.1-0.2 | 17 | 14.1% | 23.5% |
| 0.2-0.3 | 15 | 25.8% | 26.7% |
| 0.3-0.4 | 11 | 35.5% | 45.5% |
| 0.4-0.5 | 3 | 44.6% | 66.7% |
| 0.5-0.6 | 9 | 55.3% | 33.3% |
| 0.6-0.7 | 10 | 64.8% | 30.0% |
| 0.7-0.8 | 9 | 75.5% | 55.6% |
| 0.8-0.9 | 17 | 85.9% | 58.8% |
| 0.9-1.0 | 53 | 98.4% | 96.2% |

### mj-dalle-sd-nbp · commfor-224 (app onnx)

| Score bin | n | Mean score | Actually AI |
|---|---|---|---|
| 0.0-0.1 | 264 | 1.4% | 28.4% |
| 0.1-0.2 | 36 | 15.0% | 61.1% |
| 0.2-0.3 | 14 | 25.4% | 50.0% |
| 0.3-0.4 | 18 | 34.3% | 50.0% |
| 0.4-0.5 | 16 | 44.5% | 62.5% |
| 0.5-0.6 | 13 | 54.9% | 53.8% |
| 0.6-0.7 | 12 | 65.8% | 66.7% |
| 0.7-0.8 | 10 | 74.7% | 80.0% |
| 0.8-0.9 | 24 | 86.0% | 87.5% |
| 0.9-1.0 | 93 | 98.1% | 89.2% |

