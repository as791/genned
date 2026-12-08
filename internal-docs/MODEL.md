# Model documentation

## Status in this repository

**The app ships an ensemble of two bundled models** (see "Ensemble (shipped)"), in one
pair of files for photos and one for video (see "Accuracy round 4" and "Accuracy round 5";
since round 7, photos weigh the Community Forensics model 60% and the bundled model 40%):
- photos: `ai-image-detector.onnx` (35.2 MB, retrained in round 5) and `commfor-224.onnx`
  (Community Forensics ViT-S 224, MIT, 43.5 MB, retrained in round 4), both by this project;
- video: `ai-image-detector-video.onnx` and `commfor-224-video.onnx`, the same two models
  with their published weights.

All four store their weights as fp16 and do fp32 math. If a pair's second file is missing
or fails to load, its first runs alone with its own calibration.

**The primary classifier model is bundled.** `app/src/main/assets/models/ai-image-detector-video.onnx`
is the `Dafilab/ai-image-detector` model below, exported to ONNX (export steps in
"Replacing the model file"); `ai-image-detector.onnx` is the same architecture with the
round 5 weights. Both are committed to the repository. The export loads and runs on real
devices — debug logs show output like
`Classifier raw output=[[-3.787038, 2.1529553]] -> P(ai)=0.0026`, i.e. the graph
accepts the `pixel_values` input and emits two raw logits. If the file is ever
missing from a build, `AIImageClassifierProvider` honestly reports the
`AI_CLASSIFIER` signal as unavailable rather than fabricating a score.

Accuracy has been measured, and scores are calibrated and bands set from data (see
"Measured accuracy"). `ModelConfig.BASE_CONFIDENCE`, which weighs the classifier
against the other signals, is still a fixed value.

**`Dafilab/ai-image-detector` is a gated repo on Hugging Face** — confirmed by
actually running the conversion: a plain download gets a `401 GatedRepoError`, even
though the model itself is public and Apache-2.0 licensed. You must be logged in
*and* have clicked through the access request on the model page before downloading
works (see step 1 in "Replacing the model file"). Its `config.json` is also not in
`timm`'s hub-config format (`timm.create_model("hf_hub:...")` fails with
`KeyError: 'architecture'`) — the repo instead publishes a raw training checkpoint,
`pytorch_model.pth` (71MB, renamed at some point from `model_epoch_8_acc_0.9859.pth`
— that "acc_0.9859" is the model author's own training/validation accuracy, not an
independently verified number; still worth running `tools/evaluate.py` yourself).
`tools/convert_model.py` downloads that checkpoint directly, builds a bare
`efficientnet_b4` architecture, and loads the checkpoint's weights into it, handling
the couple of common checkpoint-dict shapes a training script might have saved
(bare state dict, or wrapped under a `state_dict`/`model_state_dict` key).

## The target model

| Field | Value |
|---|---|
| Name | `Dafilab/ai-image-detector` |
| Source | https://huggingface.co/Dafilab/ai-image-detector |
| Architecture | EfficientNet-B4 (via `timm`) |
| License | Apache-2.0 (permits commercial use) |
| Task | Binary classification: human-made vs. AI-generated image |
| Native input size | 380×380 RGB |

### Why this model

The project brief requires a classifier that (a) permits commercial use, (b) is
mobile-viable or convertible to ONNX/TFLite, (c) has a clearly documented license,
and (d) doesn't require a hosted inference service. Two candidates were evaluated:

- **`Organika/sdxl-detector`** / **`umm-maybe/AI-image-detector`** — well-known,
  reasonably accurate community detectors, but licensed **CC-BY-NC** (non-commercial).
  Disqualified outright by the commercial-use requirement.
- **`Dafilab/ai-image-detector`** (chosen) — Apache-2.0, EfficientNet-B4. Meaningfully
  smaller and faster than transformer-based alternatives (e.g. a SwinV2-Base export
  of `haywoodsloan/ai-image-detector-deploy`, also Apache-2.0 but ~4× the parameter
  count and slower on-device), while still being a real, general-purpose AI-image
  classifier rather than a narrow single-generator detector.

No independent accuracy benchmark of this specific model was run as part of this
project (see "Known limitations" below and `tools/evaluate.py`).

### Expected input

- 380×380 RGB, resized (not center-cropped) from the normalized image.
- Pixel values scaled to `[0, 1]`, then normalized with the standard ImageNet
  statistics `timm` models default to:
  - mean = `[0.485, 0.456, 0.406]`
  - std = `[0.229, 0.224, 0.225]`
- Layout: `NCHW`, i.e. tensor shape `[1, 3, 380, 380]`.

These exact values live in one place in the code:
`app/src/main/kotlin/com/genned/app/data/detection/classifier/ModelConfig.kt`, and
are duplicated in `tools/evaluate.py` for the offline evaluation harness — keep both
in sync if you change them.

### Output interpretation

The ONNX export emits the classifier head's **raw logits** (the output tensor is
named `logits`; timm's `efficientnet_b4` has no softmax layer), so
`ModelConfig.interpretOutput` applies the softmax itself:
- a 2-class output `[ai_logit, human_logit]` → `P(ai) = sigmoid(ai_logit - human_logit)`, or
- a single raw logit → `P(ai) = sigmoid(logit)`.

An earlier version "normalized" with `ai / (ai + human)`, which is not a softmax:
whenever both logits were negative — an entirely ordinary output — a `total <= 0`
guard forced exactly `0.5`, so confident predictions were displayed as a flat 50%.
Found on-device with the real bundled model; `ModelConfigTest` now pins the exact
failing input.

**This label order is now confirmed**, not guessed: the real `config.json` on
`Dafilab/ai-image-detector` publishes `"label_mapping": {"0": "ai", "1": "human"}`
directly, i.e. output index 0 = P(ai). An earlier version of this file/code assumed
the reverse (`[human, ai]`), which would have silently inverted every result — caught
before the model was bundled, precisely because this doc insisted on confirming it
rather than trusting the initial guess. The bundled export runs with
`ModelConfig.INPUT_NAME = "pixel_values"` and a 2-logit output. If you replace the
model:
1. Open the new export in [Netron](https://netron.app) and confirm the input tensor
   name and output shape.
2. Update `ModelConfig.kt` if the input name differs, or if a future model version's
   `config.json` changes `label_mapping`.

### Model size

The full-precision export is 70.1 MB. The app ships it with fp16-stored weights
(`tools/fp16_weights.py`: weights stored as fp16 and cast back to fp32 at load, so
all math stays fp32), which is 35.2 MB. The logit gap moves by at most 0.022
(mean 0.007) on real dataset images, which is negligible after calibration
(slope 0.23). Dynamic int8 quantization broke this model (logit gaps off by up to
35), so it is not used.

### Known limitations

- **Moderate accuracy, overconfident raw scores.** See "Measured accuracy": AUC
  0.91 / 0.80 on two public datasets, with about a third of real images in the
  second one scored as AI. Its raw probabilities are far too extreme to show
  as-is.
- **Training data cutoff.** Like all AI-image detectors, this model's training data
  has a cutoff; it will be systematically weaker against generators released after
  that point (a fundamental limitation of every classifier-based approach, not
  specific to this model).
- **Vulnerable to adversarial pressure.** Compression, screenshotting, resizing, and
  intentional adversarial perturbation can all degrade classifier accuracy in either
  direction (false positive or false negative).
- **Binary, single-signal.** It does not identify *which* generator produced an
  image, and (per this app's design) its output is never treated as proof on its
  own — see `internal-docs/ARCHITECTURE.md`'s evidence-aggregation model.

## Measured accuracy

The `Model eval` GitHub Actions workflow (`.github/workflows/model-eval.yml`,
manual trigger only: Actions → Model eval → Run workflow) benchmarks the bundled
`.onnx` against public labeled datasets. It runs on GitHub's runners because they
have the open internet access (Hugging Face) that a sandboxed dev environment may not.

- `tools/fetch_eval_data.py` streams a seeded, balanced sample (default 250 real +
  250 AI per dataset, AI spread across generators) and writes the original file
  bytes into `real/` and `ai/<generator>/`. Labels are never guessed: ambiguous
  label columns fail loudly with the dataset's features printed.
- `tools/evaluate.py` scores every image under 3 conditions × 2 preprocessing
  modes. Conditions: `original`; `jpeg75`; and `social`, which caps the long edge at
  1080 and applies JPEG q75, like an Instagram re-upload. Every condition then gets
  the app's own normalization: long edge ≤2048 and JPEG q92, same as `ImageLoader`.
  Preprocessing modes: `squash`, the app's current straight resize to 380×380, and
  `center_crop`.
  It reports AUC, accuracy/FPR/FNR at 0.5, the share of real/AI images landing
  in each app band (LOW/UNCERTAIN/HIGH), calibration (ECE + reliability table) and
  per-generator results.
- `tools/eval_report.py` merges the per-run JSON into the job summary and the
  `model-eval-results` artifact. Only numbers leave the runner, never images.

Datasets: `Rajarshi-Roy-research/Defactify_Image_Dataset` (MS-COCO real photos;
SD 2.1, SDXL, SD3, DALL-E 3, Midjourney v6) and
`julienlucas/midjourney-dalle-sd-nanobananapro-dataset`. Caveats:
- If the model was trained on either dataset, its numbers there are inflated.
- Defactify's `Label_B` id → generator-name order follows the dataset card's
  listing order and isn't independently verified. Only `0 = real` is checked,
  against `Label_A`.
- Neither dataset covers what the overlay actually captures, which is a
  phone-screen crop of an Instagram post. `social` only approximates it.

### Baseline: first run (2026-09-25, [run 36171690452](https://github.com/as791/genned/actions/runs/36171690452))

250 real + 250 AI images per dataset, raw (uncalibrated) scores, app preprocessing
(`squash`). "Real shown HIGH" / "AI shown LOW" use the app's bands at the time
(LOW <30%, HIGH ≥70%).

| Dataset | Condition | AUC | Accuracy @0.5 | Real→AI (FPR) | AI missed (FNR) | Real shown HIGH | AI shown LOW | ECE | Scores >99% or <1% |
|---|---|---|---|---|---|---|---|---|---|
| Defactify | original | 0.914 | 83.0% | 10.0% | 24.0% | 8.0% | 22.0% | 0.132 | 64.0% |
| Defactify | social | 0.915 | 82.8% | 10.0% | 24.4% | 7.6% | 21.6% | 0.127 | 64.6% |
| MJ/DALL·E/SD/NBP | original | 0.795 | 72.0% | 36.4% | 19.6% | 33.6% | 15.6% | 0.222 | 60.0% |
| MJ/DALL·E/SD/NBP | social | 0.770 | 69.8% | 40.8% | 19.6% | 38.8% | 16.8% | 0.247 | 58.4% |

Findings:
- **Overconfident.** 60–74% of scores are above 99% or below 1%. Scores above 90%
  are actually AI 93% (Defactify) / 72% (other set) of the time, and scores below
  10% are still AI 18% of the time.
- **Real photos are often flagged.** On the second set about a third of real
  images land in HIGH.
- **Compression barely matters.** `jpeg75`/`social` are within about 3 AUC
  points of `original`. The Instagram re-upload isn't the main problem.
- **Center crop is mixed.** Defactify AUC goes 0.914 → 0.964 and FPR 10% → 5.2%.
  The other set is unchanged or slightly worse (0.795 → 0.794 original,
  0.748 → 0.722 jpeg75).
- **Per generator** (detected at 0.5, original): Midjourney v6 86%, SDXL 82%,
  SD 2.1 80%, SD3 76%, **DALL·E 3 56%**.

### Calibration and preprocessing (shipped, [run 36185656205](https://github.com/as791/genned/actions/runs/36185656205))

- **Preprocessing: two views averaged.** The app runs the model on the whole
  image squashed to 380×380 *and* on an aspect-preserving center crop, then
  averages the two logit gaps. AUC: Defactify 0.952 vs 0.915 (squash only), the
  harder set 0.773 vs 0.771. The adoption rule was "at least as good as squash on
  both datasets". Cost: 2 inferences per image.
- **Calibration:** `P(ai) = sigmoid(0.2252 · (ai − human) + 0.0494)` (Platt scaling
  on 3,000 per-image scores, all datasets and conditions pooled). Scores above 99%
  or below 1% drop from 58–71% of images to about 1%. ECE drops from 0.125/0.247 to
  0.102/0.081 (pooled fit). A fit on one dataset alone transfers only partly to the
  other (ECE 0.161/0.205), so treat the percentages as approximate.
- **Bands** (`EvidenceWeights`): **HIGH ≥ 90%, LOW < 25%**, UNCERTAIN in between
  (LOW later moved to < 15% for the ensemble, see "Ensemble (shipped)").
  Worst case over every dataset × condition: **2.8% of real images shown HIGH**
  (was up to 38.8% with the old 70% band) and **8.0% of AI images shown LOW**.
  Accepted cost: many images now read UNCERTAIN. That's the honest answer for a
  detector with AUC 0.77 on the harder set, and only a better model (Phase 1 model
  comparison) can shrink the UNCERTAIN band.
- Example: the on-device output `[[4.50, -3.50]]` that used to read 99.97% now reads
  86% (UNCERTAIN).
- `tools/evaluate.py --preprocess avg --calibration app` reproduces the app as
  shipped. The `Model eval` report includes it as the "app as shipped" rows.

**Verified** ([run 36187349202](https://github.com/as791/genned/actions/runs/36187349202),
app exactly as shipped):

| Dataset | AUC | Real shown HIGH | AI shown LOW | ECE | Scores >99% or <1% |
|---|---|---|---|---|---|
| Defactify (original / jpeg75 / social) | 0.951–0.952 | 0.0% | 6.4% | 0.102 | 1.0% |
| MJ/DALL·E/SD/NBP (original / jpeg75 / social) | 0.744–0.803 | 2.4–2.8% | 3.6–8.0% | 0.088–0.093 | 0.0% |

AUC is identical to the uncalibrated two-view scores, as it must be, since
calibration only rescales scores and doesn't reorder them. The false-HIGH target
(≤5%) holds in every condition.

### Candidate detectors: first comparison ([run 36186295441](https://github.com/as791/genned/actions/runs/36186295441))

Same images and conditions. Each candidate uses its own preprocessing, and its
scores are raw.

| Model | Defactify AUC | MJ/DALL·E/SD/NBP AUC | Real passed @0.5 | AI caught @0.5 (harder set) |
|---|---|---|---|---|
| Bundled (as shipped) | 0.951 | 0.744–0.803 | 94% / 56–60% | 74–84% |
| Community Forensics ViT-S 224 (MIT) | 0.959–0.960 | 0.624–0.708 | 99% | 10–15% |
| Community Forensics ViT-S 384 (MIT) | 0.941 | 0.520–0.589 | 99.6% | 9–14% |

Community Forensics almost never flags a real image, but it misses most AI
images in the harder set. It's not a replacement on its own. Its errors do
complement the bundled model's (for example, it catches 76% of DALL·E 3 vs 56%),
which is what the ensemble analysis tests. The SigLIP and dima806 candidates
didn't run in this pass because of a tooling bug that has since been fixed (a
`'hum'` label crashed the script).

### Video: the Reels path ([run 36187968201](https://github.com/as791/genned/actions/runs/36187968201))

This is the app's exact pipeline: 5 frames per video, two views per frame,
calibrated, and the per-frame probabilities averaged. 60 real + 60 AI videos per
dataset.

| Dataset | AUC | Real shown HIGH | AI shown LOW | Mean score, real videos | AI caught @0.5 |
|---|---|---|---|---|---|
| [DF26](https://huggingface.co/datasets/DF26/DF26) (2026 talking heads: Veo 3.1, Kling 3.0, Wan 2.6, Grok Imagine, HunyuanVideo 1.5, LTX 2.3…) | **0.646** | **28.3%** | 0% | 0.83 | 100% |
| [DeepAction](https://huggingface.co/datasets/faridlab/deepaction_v1) (actions: Veo, RunwayML, CogVideoX, AnimateDiff, VideoPoet, SD) | 0.797 | 3.3% | 0% | 0.65 | 98% |

**The image model reads real video frames as AI-like.** Compression, motion blur
and talking-head framing all push real videos up. The image calibration doesn't
carry over to video, so about 1 in 4 real talking-head clips showed HIGH.

### Video: all models + video calibration ([run 36190406439](https://github.com/as791/genned/actions/runs/36190406439))

100 real + 100 AI videos per dataset, the same 5 sampled frames for every model.
Candidates use raw scores.

| Model | AUC DeepAction | AUC DF26 | Real videos shown HIGH (DA / DF26) | AI caught at ≤5% false alarms (worst dataset) |
|---|---|---|---|---|
| Bundled (image-calibrated, before this fix) | 0.789 | 0.651 | 2% / 26% | 21% |
| Community Forensics ViT-S 224 (MIT) | **0.970** | **0.743** | 0% / 0% | 33% |
| Community Forensics ViT-S 384 (MIT) | 0.944 | 0.730 | 0% / 2% | 19% |
| Ateeqq SigLIP | 0.645 | 0.691 | 43% / 99% | 18% |
| dima806 ViT | 0.496 | 0.543 | 33% / 27% | 5% |

The best video ensemble is commfor-224 + commfor-384 (mean): 38% of AI caught at
≤5% false alarms, and 39% with SigLIP added.

**Shipped video calibration.** `VideoSignalAggregator` now averages the frames'
logit gaps (inverting the image calibration) and applies
`P(ai) = sigmoid(0.2071 · meanGap − 1.3977)`. This was fit on the bundled
model's per-video mean frame gap. The calibration error (ECE) goes from
0.36 / 0.49 raw to 0.14 / 0.20 when fit on the other dataset only, and to
0.09 pooled. At the global bands (HIGH ≥ 90%, LOW < 25%), the worst case is
**0% of real videos shown HIGH** and 3% of AI videos shown LOW. The honest
consequence is that with this model a video almost never reads HIGH. That
takes near-certain frames (mean image score about 0.98+), and no benchmark
video, real or AI, got there. Example: a real talking-head clip whose frames
average 0.83 now reads about 50% (UNCERTAIN) instead of HIGH. Actually catching
AI video needs a better video model; see the comparison above.

### Ensemble (shipped, [Ensemble build run 36196623887](https://github.com/as791/genned/actions/runs/36196623887))

The app now combines the bundled model with **Community Forensics ViT-S 224**
([OwensLab/commfor-model-224](https://huggingface.co/OwensLab/commfor-model-224), MIT,
CVPR 2025). The two models make different mistakes: the bundled model catches more
AI photos, while Community Forensics is much stronger on video and rarely flags real
content. Every number below comes from the exact ONNX files the app bundles.

`EnsembleConfig`:
`s = ((gap − μd)/σd + (cf − μc)/σc) / 2` is the mean of both models' standardized
logits, with standardization fit on photo scores. Photos use
`P = sigmoid(3.1935·s + 0.1634)`. Video uses `P = sigmoid(3.4921·mean(s) − 1.8588)`
over the 5 sampled frames. Python mirror: `tools/evaluate.py` `APP_ENSEMBLE`.
(Values as first shipped. Since accuracy round 7, photos use the weighted
`s = 0.4·(gap − μd)/σd + 0.6·(cf − μc)/σc` with their own refit slope and intercept; video
still uses the equal mean. See "Accuracy rounds 6 and 7".)

| | Bundled alone | Community Forensics alone | **Ensemble** |
|---|---|---|---|
| Photos AUC (Defactify / MJ-DALL·E-SD-NBP) | 0.952 / 0.773 | 0.959 / 0.654 | **0.991 / 0.778** |
| Photos: AI caught at 5% false alarms | 73.2% / 29.7% | 83.3% / 22.8% | **94.8% / 33.9%** |
| Video AUC (DeepAction / DF26) | 0.793 / 0.651 | 0.970 / 0.743 | 0.958 / **0.746** |
| Video: AI caught at 5% false alarms | 41% / 21% | 70% / 33% | **82%** / 30% |
| **Worst case over photos and video** | 21% | 22.8% | **30%** |

- **Bands.** HIGH stays at ≥ 90%. In the worst case, 2.8% of real photos and 2.0%
  of real videos show HIGH (target ≤ 5%). LOW moved from < 25% to **< 15%**: at
  25%, 17.6% of AI photos and 17% of AI videos read LOW. At 15% that is 10.0% and
  9.0% (target ≤ 10%). That value is the calibration's own recommendation for
  both photos and video.
- **Parity** (40 images).
  - Community Forensics, authors' PyTorch pipeline vs the app's preprocessing plus
    ONNX: max logit difference 0.0001. That needed torchvision's exact geometry:
    Resize truncates the long side, CenterCrop rounds half-to-even.
  - fp16 vs fp32 weights: 0.022 for the bundled model, 0.014 for Community
    Forensics.
  - Both files load in the app's ONNX Runtime 1.19 (IR 8, opset 17).
- **Cost.** 3 model runs per check: 2 views for the bundled model, 1 for Community
  Forensics. The models grow from 70.1 MB to 78.7 MB in total (+8.6 MB).
- **Still limited on talking-head video.** DF26 AUC is 0.746, and some generators
  (LTX, Hunyuan) fool both models.

### Adversarial robustness (Phase 2, #15)

`tools/adv_eval.py` attacks a differentiable copy of the exact app pipeline. The
copy is checked against the shipped files before any number counts:
- the fp16 model files, converted with onnx2torch after
  `fp16_weights.restore_fp32`;
- the app's JPEG q92 and its Pillow resize inside the forward pass, with
  gradients passed straight through;
- parity with ONNX Runtime: 1e-5 for the bundled model and 2e-6 for Community
  Forensics.

Attacks:
- white-box: FGSM, PGD with EOT, and a PGD adapted to the defense;
- transfer from the bundled model alone, i.e. an attacker who knows one of the
  two models;
- black-box Square Attack, 200 queries.

*Evasion* means an AI image shown LOW. *Framing* means a real image shown HIGH.
*Laundered* means the result is re-scored after JPEG q75.

**The shipped ensemble** ([run 36227004230](https://github.com/as791/genned/actions/runs/36227004230)):
60 AI + 60 real attacked images, 300 clean, 30 for Square.

| At 8/255 | No defense (3 model runs) | Consistency check (6 runs) |
|---|---|---|
| Clean AUC / real shown HIGH / AI shown LOW | 0.903 / 0.7% / 11.3% | same |
| Clean real photos abstained, attack harness | 0% | 8.0% |
| **Clean real photos abstained, app pipeline (worst dataset)** | 0% | **16.7%** (Defactify; 1.3% on MJ/DALL·E/SD/NBP) |
| PGD with EOT (attacker ignores the check) | 100% fooled | 0% (all abstained) |
| **Adaptive PGD** (attacker also evades the check) | – | **77% fooled; 100% after laundering** |
| FGSM | 93% | 88% |
| Transfer | 100% | 0% direct, 37% laundered |
| Square (black box) | 80% | 80% |
| Framing | 100% | 68–73% |

At 4/255 the picture is the same. With no defense, 93–100% of attacks succeed. With the
consistency check, the adaptive PGD gets 78% through (98% laundered), and framing 72–78%.

**Verdict:**
- **No inference-time defense is shipped.** The consistency check (feature
  squeezing: JPEG q75 + 3×3 median, abstain above the 95th-percentile
  disagreement) only stops attackers who don't adapt to it. An adaptive
  attacker still gets 77–100% through, and black-box queries aren't slowed.
- Its one real gain is less framing (100% → about 70%). In exchange, on the
  real app pipeline it tells **1 in 6 genuine COCO photos** they "may have
  been altered". That fails the ≤ 10% abstain gate, and it harms exactly the
  people the check is meant to protect.
- Raising its threshold enough to pass the gate would cut the remaining
  protection further.

The earlier single-model run ([36196534662](https://github.com/as791/genned/actions/runs/36196534662),
n = 24) also covered:
- random transforms: cut Square from 83% to 33%, but not white-box attacks;
- randomized smoothing: clean AUC fell to 0.648, so it's ineligible.

**Also found:**
- Community Forensics' logit moves by up to 1.3 when pixels change by under
  1/255, e.g. torch vs Pillow bilinear resize.
- That is why squeezing alone costs clean AUC (0.989 → 0.946 on Defactify), and
  why the consistency check misfires on clean photos.

### Phase 2b: adversarial fine-tuning

Only training-time defenses move adaptive white-box numbers. `tools/adv_finetune.py`
fine-tunes each model on the app's own preprocessing (random original / jpeg75 / social,
then the model's view), keeps BatchNorm statistics frozen, and keeps the epoch with the
best PGD-10 robust accuracy at 4/255 on Defactify validation whose clean AUC is within 0.01
of the starting model's.

**Attempt 1** (2026-09-26, Colab T4; `as791/genned-robust:commfor-robust.pt`):
- Community Forensics only: PGD-AT, half of each batch attacked with PGD-3 at 4/255,
  lr 1e-5, 2 epochs.
- Data: 8,000 train images from Defactify plus MJ/DALL·E/SD/NBP.

| Community Forensics | As shipped | Epoch 1 | Epoch 2 |
|---|---|---|---|
| Clean AUC (Defactify validation) | 0.958 | 0.990 | 0.994 |
| Robust accuracy, PGD-10 at 4/255 | 3.7% | **1.0%** | **1.0%** |

No robustness was gained:
- The clean half of each batch was easy to fit; the attacked half wasn't learned
  in 500 small steps.
- The clean-AUC jump is in-distribution adaptation (train and test splits of
  the same datasets), not better generalization. Not built or shipped.

**Attempt 2** (2026-10-01, Colab T4; overwrote `commfor-robust.pt` on HF):
- TRADES with β = 6, lr 1e-4.
- By mistake it ran attempt 1's cached notebook cells: 2 epochs, Defactify +
  MJ/DALL·E/SD/NBP.

The model **collapsed**:

| Community Forensics | As shipped | Epoch 1 | Epoch 2 |
|---|---|---|---|
| Clean AUC | 0.958 | 0.706 | 0.693 |
| Clean accuracy | 78% | 50% | 51% |
| Robust accuracy at 4/255 | 4.3% | 31.7%* | 0% |

\*A degenerate model scores as "robust" on half the images. The clean loss
settled at ln 2, i.e. a constant 50/50 output. That output zeroes the KL term,
and lr 1e-4 let the model fall into it within 50 steps. Not usable.

**Attempt 3 recipe** (current defaults, kept for future retries):
- **Objective:** TRADES, with β ramping 0 → 3 over 2 epochs and the training ε
  ramping 0 → 4/255 over 1 epoch. PGD-5 with step ε/4.
- **Learning rate:** 2e-5 for Community Forensics, 1e-5 for EfficientNet-B4,
  with 5% warmup, then cosine.
- **Epochs:** 6 and 4.
- **Validation** every half epoch: clean AUC/accuracy, and robust accuracy at
  2/255 and 4/255.
- **Collapse guard:** training stops if clean AUC falls more than 0.05 below
  the start.
- **Eligibility:** a checkpoint is eligible only if clean AUC stays within
  0.01 and clean accuracy within 5 points of the start. If none is eligible,
  nothing is saved or uploaded.
- **Data:** Defactify's train split only, with `--strict-split`. The notebook
  re-clones the repo and checks the recipe version, so stale cells can't run.

**Attempt 3** (2026-10-01, Colab T4; `as791/genned-robust:commfor-robust-v3.pt`):
- the conservative recipe above;
- 6,000 Defactify train images, 6 epochs, about 15 min.

| Community Forensics | Start | Epoch 1.0 | Epoch 2.0 | Epoch 4.0 | Epoch 6.0 |
|---|---|---|---|---|---|
| Clean AUC (Defactify validation, in-distribution) | 0.958 | 0.947 | 0.965 | 0.980 | 0.988 |
| Clean accuracy | 78% | 54% | 88% | 92% | 95% |
| Robust accuracy, PGD-10 at 2/255 | 5.3% | 0% | 0% | 1.0% | 0.7% |
| Robust accuracy, PGD-10 at 4/255 | 4.3% | 0% | 0% | 0% | 0% |

The run was stable: no collapse, and every checkpoint after epoch 1.5 is clean-gate
eligible. **But no robustness was gained.**
- The TRADES KL term stayed near zero (0.01–0.03) while the clean training loss
  stayed high (0.54–0.66).
- So the model met "don't change your answer under attack" by keeping every
  output close to 50/50, where clean and attacked predictions barely differ.
  A 4/255 perturbation then flips them.
- In-batch robust accuracy fell from 50% to 10% over training. This is a softer
  form of attempt 2's collapse.
- The clean-AUC gain is in-distribution, since training and validation are both
  Defactify.
- The EfficientNet step was skipped by the notebook's guard; it needs ≥ 30%
  robust accuracy.

**Conclusion: Phase 2b is stopped.** Three attempts on free Colab budgets didn't give
these detectors any measurable robustness at 4/255. The app keeps the current
ensemble and stays documented as *not robust to deliberate attacks*. Ordinary
compression and resharing (jpeg75 / social) are a different matter: they are part
of the clean benchmarks and are handled.

Robustness would need materially more than this:
- starting from an adversarially pretrained backbone (robust ImageNet ViT/ConvNeXt
  checkpoints);
- a margin-preserving objective (e.g. PGD-AT with a logit-margin term, or MART);
- far more data and GPU time, on the order of tens of GPU-hours.

The tooling stays in place to retry:
- `tools/adv_finetune.py` and the notebook;
- the checkpoint support in Ensemble build and Adversarial eval;
- the gates below.

**How to run it:**
1. Run `notebooks/adversarial_finetune.ipynb` on Colab or Kaggle with an
   `HF_TOKEN` secret (write scope). It uploads `*-robust-v3.pt` to your private
   HF repo.
2. Run **Ensemble build** with `commfor_checkpoint=<repo>:commfor-robust-v3.pt`.
   Add `bundled_checkpoint=<repo>:bundled-robust-v3.pt` if that model was
   trained too. Set `assets_branch=model-assets-robust`.
3. Run **Adversarial eval** with `assets_branch=model-assets-robust`,
   `defenses=["none"]`.

**Ship gates** (robust vs current ensemble). Clean gates use **held-out data only**:
MJ/DALL·E/SD/NBP, DF26 and DeepAction. Defactify is in-distribution after fine-tuning,
so it's reported but not gated.
1. Worst-case AI caught at 5% false alarms over the held-out sets is no more
   than 3 points below the current ensemble's on the same sets.
2. Real shown HIGH ≤ 5% and AI shown LOW ≤ 10% at the recalibrated bands.
3. Video AUCs drop by at most 0.02.
4. Worst-case evasion at 4/255, all attacks, direct and laundered, falls from
   100% to **≤ 50%**, and framing at 4/255 falls too.

8/255 is reported but not gated. If a gate fails, the current models stay.

Caveats: MS-COCO (Defactify's real photos) is a very common training source, so
Defactify numbers may be optimistic. What the second dataset's "real" class
contains (photos only, or also artwork) hasn't been verified.

### Phase 3: accuracy on newer generators and realistic robustness

Phase 2 and 2b showed that per-image white-box attacks beat every affordable defense.
Phase 3 targets the threats that are both realistic and fixable:
- accuracy on generators the models have never seen;
- everyday edits: noise, filters, rescaling, crops, screenshots, re-encoding;
- universal patterns: one pattern, published once, that fools many images;
- transfer from open detectors that aren't in the app.

White-box per-image attacks are still measured and reported, but not gated.

**Tools:**
- `tools/evaluate.py --conditions edits`: 14 everyday edits, seeded per image.
- `--ensemble` scores the app's shipped ensemble exactly.
- `tools/edit_report.py` applies the gates.
- The **Robustness eval** workflow runs one job per dataset.
- `tools/adv_eval.py --attacks uap,transfer-ext` adds the universal-pattern and
  outside-detector attacks.
- `tools/adv_report.py` adds the by-threat table.
- **OpenFake** (`ComplexDataLab/OpenFake`, core config) is the newer-generator
  benchmark.
  - Its test split holds 2025–26 generators: GPT-Image-1.5/2, Midjourney 7,
    Flux.2-klein, Nano Banana Pro, Seedream 5, Z-Image, Recraft, frames from
    Veo 3 / Sora 2, and more. Real images are ImageNet and DOCCI photos.
  - Its train split holds older generators, so training on train and testing on
    test measures generalization to newer ones.
  - License: CC-BY-SA-4.0. Proprietary-generator subsets are non-commercial, so
    they're used for evaluation only.

**Baseline: the shipped ensemble under everyday edits**
([run 37121345188](https://github.com/as791/genned/actions/runs/37121345188),
[run 37121695956](https://github.com/as791/genned/actions/runs/37121695956);
150 AI + 150 real images per dataset):

| Dataset | Clean AUC | AI shown HIGH | AI shown LOW | Real shown HIGH | Edits that fail a gate |
|---|---|---|---|---|---|
| Defactify | 0.989 | 64.0% | 1.3% | 0.0% | noise8, grain, sharpen, webp50, chain_shot |
| MJ/DALL·E/SD/NBP | 0.828 | 30.7% | 4.7% | 2.0% | noise2/4/8, grain, webp50, screenshot, chain_shot |
| OpenFake (2025–26 generators) | 0.863 | 40.0% | 5.3% | 0.7% | grain, sharpen, webp50, screenshot, chain_shot |

Worst cells (over the three datasets):

| Edit | What goes wrong |
|---|---|
| webp50 (WebP quality 50) | **Real photos shown HIGH: 11.3% / 14.7% / 14.0%.** Ordinary re-encoding becomes a false accusation. |
| grain (film grain) | AI shown HIGH falls 15–32 points; AI shown LOW up to 11.3%. The easiest evasion. |
| sharpen | AI shown HIGH −21 points (Defactify); AI shown LOW up to 13.3% (OpenFake). |
| chain_shot (noise → screenshot → repost) | AI shown LOW 16.7% (MJ set), 15.3% (OpenFake). |
| screenshot | AI shown LOW 12.7% (MJ set), 10.0% (OpenFake). |
| noise2/4 (MJ set) | Real shown HIGH 5.3–8.0%. |

Blur, rescaling, cropping, small rotations, colour filters and the filter chain stay
within the gates.

On its own, Community Forensics catches almost none of the newest generators:
Flux.2-klein 0/15, GPT-Image-2 0/5, Seedream 5 0/4, Midjourney 7 2/15.

**The app's score on the newest generators**
([run 37124490441](https://github.com/as791/genned/actions/runs/37124490441); OpenFake
test, 250 AI + 250 real; share of AI images scored above 0.5):
- Overall: AUC 0.874, real shown HIGH 1.2%, AI shown LOW 5.6%.

| Generator | Caught |
|---|---|
| **Flux.2-klein-9B** | **16% (4/25)**, the clear blind spot |
| GPT-Image-2 | 57% (4/7) |
| Midjourney 7 | 68% (17/25) |
| GPT-Image-1.5 | 76% (19/25) |
| Veo 3 frames | 80% (20/25) |
| Sora 2 frames | 82% (9/11) |
| Z-Image-Turbo | 84% (21/25) |
| Seedream 5, Nano Banana Pro, Wan 2.5, Illustrious, Recraft v2 | 100% (small samples) |

Flux.2 is open weights. OpenFake's train split has Flux.2-klein-4B and -base-4B, so the
Phase 3 training sees that family. The other gaps are proprietary generators, which
are never trained on, so they stay true held-out tests.

**Baseline: the shipped ensemble under attack**
([run 37121346581](https://github.com/as791/genned/actions/runs/37121346581);
60 AI + 60 real images attacked, 300 clean, 30 for Square; clean AUC 0.903, real shown
HIGH 0.7%, AI shown LOW 11.3%):

| Threat (8/255) | Evasion (AI shown LOW) | Framing (real shown HIGH) | Gate |
|---|---|---|---|
| White box, per image (FGSM, PGD with EOT) | 100% | 100% | reported |
| **Universal pattern** (direct / after JPEG q75 / after a crop + rescale / both) | **75% / 70% / 68% / 58%** | 33% / 10% / 30% / 10% | ≤ 20%: **fails** |
| **Transfer from open detectors** (MI-DI-FGSM on Community Forensics 384 + SigLIP + dima806; direct / after JPEG) | **98% / 93%** | 25% / 8% | ≤ 30%: **fails** |
| Transfer from one of the app's models | 100% / 97% | – | reported |
| Black box, Square Attack (200 queries; direct / after JPEG) | 80% / 57% | – | reported |

At 4/255: universal-pattern evasion 58% / 53% / 35% / 37%, framing ≤ 15%; open-detector
transfer 87% / 82%.

- **Transfer from open detectors is the most serious realistic finding.** An attacker who
  never runs Genned's models, only public ones, gets 93–98% of AI images shown LOW.
  Generic "beat AI detectors" tools would likely work on Genned as well.
- **One published pattern** turns about 70% of AI images LOW, and it survives JPEG and
  cropping.
- Universal adversarial training targets the pattern. Open-detector transfer is the
  transferable side of the same weakness; its gate measures whether training helps.

**Gates for a Phase 3 model** (held-out data only):
1. Worst-case AI caught at 5% false alarms doesn't fall. An accuracy win needs ≥ +3
   points.
2. Real shown HIGH ≤ 5% and AI shown LOW ≤ 10%, unedited and under every edit.
3. Video AUCs drop by at most 0.02.
4. AI shown HIGH under any edit is at most 10 points below unedited.
5. Universal pattern at 8/255 (direct, laundered, re-cropped): evasion and framing
   ≤ 20%.
6. Transfer from open detectors at 8/255 ≤ 30%.
7. Per-image white-box attacks are reported, not gated.

**Training** (`notebooks/robust_finetune_kaggle.ipynb`, `tools/adv_finetune.py
--objective aug+uat`):
- **Everyday-edit augmentation:** 60% of training images get a random edit.
- **Universal adversarial training** at 8/255 (Shafahi et al. 2020): two shared
  perturbations, AI→real and real→AI, ascend the loss the model descends, under
  random crops and rescales.
- **Validation:** clean AUC, AUC under six edits, and robustness to a *fresh*
  universal pattern fit on held-out validation images.
- **Data:** open-weights generators only. That means OpenFake train and Defactify train
  (SD 2.1, SDXL, SD3 and real photos), with the same `--exclude-generators` list on
  both. The workflow fails if a proprietary generator's folder appears in the training
  data.
  - The first CPU run
    ([37683278539](https://github.com/as791/genned/actions/runs/37683278539)) still
    trained on Defactify's DALL·E 3 and Midjourney 6 images. The exclusion matched
    Defactify's integer generator ids instead of their names, and only OpenFake had it.
    Its weights must not ship; they are kept as a reference measurement only.
- **Safeguards:** the Phase 2b clean gate and collapse guard still apply.

**Where to train:**
- **GitHub Actions, no GPU:** the **Phase 3 train (CPU)** workflow, hands-off and free
  for this public repo.
  - Measured on 4 vCPUs (forward + backward on clean + perturbed images): Community
    Forensics 4.5 img/s, EfficientNet-B4 0.7 img/s.
  - With image decoding and edits sharing the cores, that's about 3 and 0.6 img/s.
  - Community Forensics (2,500 + 1,000 images per class, 5 epochs) fits one 6 h job.
  - EfficientNet-B4 needs `jobs: 3`: chained jobs that hand over a saved training state
    (`--save-state` / `--resume-state`, `--max-hours`).
  - The checkpoint lands in the run's `phase3-<model>-checkpoint` artifact. Pass the run
    id to **Ensemble build** as `checkpoint_run_id`.
- **Kaggle GPU:** `notebooks/robust_finetune_kaggle.ipynb`, faster but needs someone to
  run it.

**First CPU run: reference only, not shippable**

Run [37683278539](https://github.com/as791/genned/actions/runs/37683278539) trained
Community Forensics with aug+uat (2,500 + 1,000 images per class, 5 epochs, 4 h 11 min).

**It also trained on Defactify's DALL·E 3 and Midjourney 6 images, so its weights must
not ship.** The numbers below only show what the recipe does.

The epoch-5 weights were built in Ensemble build
[37734995394](https://github.com/as791/genned/actions/runs/37734995394), read from the
training state file.

The "best" (epoch 2) build,
[37741286499](https://github.com/as791/genned/actions/runs/37741286499), **did not load
its checkpoint**. Its log says `commfor: as published`, so it measured the shipped model
again. The cause was the artifact layout: the file sat under `runs/` inside the artifact,
and the build only looked at the top level. Ensemble build now searches the whole
download and fails if a train run yields no checkpoint. The epoch-2 numbers that were
reported for it are void.

The epoch-5 results against the shipped ensemble:

| | Shipped | Epoch 5 |
|---|---|---|
| Photos AUC: Defactify / MJ-DALL·E-SD-NBP | 0.991 / 0.778 | 0.996 / 0.830 |
| Photos: AI caught @5% false alarms, same two datasets | 94.8% / 33.9% | 98.0% / 44.4% |
| Video AUC: DeepAction / DF26 | 0.958 / 0.746 | **0.892** / 0.821 |
| Worst case over photos + video | 30% | 44.4% |
| Real shown HIGH at app bands: photos / video | 2.8% / 2.0% | 4.0% / 0% |
| OpenFake (2025–26 generators) AUC | 0.863 | 0.923 |
| Edit cells failing a gate (3 datasets × 17 conditions) | 17 | 11 |
| Real shown HIGH after WebP q50: Defactify / MJ set / OpenFake | 11.3 / 14.7 / 14.0% | 2.0 / 10.7 / 0.0% |

Sources: Robustness eval
[37741289392](https://github.com/as791/genned/actions/runs/37741289392) and the build
report.

**Edits still failing:**
- grain and sharpen: AI shown HIGH drops 17–25 points;
- the MJ set under webp50 (10.7% real shown HIGH) and noise4 (5.3%);
- OpenFake under sharpen, screenshot, filter and chain_shot: 10.7–16.7% of AI shown LOW.

**Attacks at 8/255**, worst case over direct / laundered / rescaled. Adversarial eval
[37741292260](https://github.com/as791/genned/actions/runs/37741292260). The shipped
column is the #16 baseline. A repeat run on the shipped model,
[37747113677](https://github.com/as791/genned/actions/runs/37747113677) (the void "epoch 2"
run), gave 78.3% / 31.7%, 100% / 25% and 80 / 56.7%: the run-to-run spread is a few points.

| Threat | Shipped | Epoch 5 | Gate |
|---|---|---|---|
| Universal pattern: evasion / framing | 75% / 33% | **53.3% / 1.7%** | ≤ 20%: fail |
| Transfer from open detectors: evasion / framing | 98% / 25% | 93.3% / 0% | ≤ 30%: fail |
| Square black box: direct / laundered | 80 / 57% | 60 / 36.7% | reported |
| White box, per image | 100% | 100% | reported |

Reading:
- The recipe moves the right numbers. Accuracy on newer generators, everyday edits,
  universal framing (33% → 1.7%) and black-box queries all improve.
- Universal evasion and open-detector transfer still fail their gates.
- **Video gets worse:** DeepAction AUC falls 0.066, against a gate of ≤ 0.02. Phase 3
  training has no video frames.
- The open-weights retrain
  ([37747738638](https://github.com/as791/genned/actions/runs/37747738638)) is the
  candidate that can ship.

**Open-weights retrain: photos only (shipping candidate)**

Train run [37747738638](https://github.com/as791/genned/actions/runs/37747738638):
- Community Forensics, aug+uat, 5 epochs (the selected epoch is the last);
- 2,500 + 1,000 images per class;
- **open-weights generators only**. The log shows `Excluded generators: ['dalle3',
  'midjourney6']`, and Defactify contributed SD 2.1 / SDXL / SD3 only.

Validation on OpenFake, start → epoch 5:
- clean AUC 0.910 → 0.970;
- edited AUC 0.897 / 0.855 → 0.966 / 0.958 (mean / min);
- universal robust accuracy 19.3% → 86.7%.

Built in Ensemble build
[37787974107](https://github.com/as791/genned/actions/runs/37787974107). Its log confirms
`Loaded fine-tuned weights`.

On video it repeats the first run's regression: DeepAction AUC 0.958 → 0.881. So the app
pairs each input type with the copy that is better for it:
- **photos and screen captures** use the fine-tuned copy (`commfor-224.onnx`);
- **video frames** keep the published weights (`commfor-224-video.onnx`).

Each path has its own constants (`EnsembleConfig.Photo` / `.Video`). The cost is +43.5 MB.
Video results are therefore unchanged from the shipped ensemble.

| | Shipped | Photo path with the retrain |
|---|---|---|
| Clean AUC: Defactify / MJ-DALL·E-SD-NBP / OpenFake | 0.989 / 0.828 / 0.863 | 0.992 / 0.854 / **0.925** |
| AI caught @5% false alarms: Defactify / MJ set | 94.8% / 33.9% | 96.8% / **45.3%** |
| AI shown HIGH (unedited): Defactify / MJ set / OpenFake | 64.0 / 30.7 / 40.0% | 66.0 / 39.3 / 44.7% |
| Real shown HIGH at app bands (worst, build report) | 2.8% | 4.0% |
| Real shown HIGH after WebP q50: Defactify / MJ set / OpenFake | 11.3 / 14.7 / 14.0% | 1.3 / 10.0 / 0.7% |
| Edit cells failing a gate (3 datasets × 17 conditions) | 17 | **9** |
| Universal pattern @8/255: evasion / framing | 75% / 33% | 65% / **0%** |
| Transfer from open detectors @8/255: evasion / framing | 98% / 25% | 88% / 0% |
| Square black box: direct / laundered | 80 / 57% | 70 / 50% |
| White box, per image | 100% | 100% |

Sources: Robustness eval
[37795358489](https://github.com/as791/genned/actions/runs/37795358489) and Adversarial
eval [37795363070](https://github.com/as791/genned/actions/runs/37795363070), 150 + 150
images per dataset (60 attacked).

**Phase 3 gates for the shipped app (photos with the retrain, video unchanged):**
1. **Worst case @5% false alarms:** stays at 30%. The bottleneck is DF26 video, which
   this change doesn't touch. Photos alone go from 33.9% to 45.3%.
2. **Real shown HIGH ≤ 5% / AI shown LOW ≤ 10% under every edit:** 3 cells still fail,
   all of them worse in the shipped app:
   - MJ set webp50: 10.0% real shown HIGH;
   - OpenFake sharpen: 14.7% AI shown LOW;
   - OpenFake screenshot: 11.3% AI shown LOW.
3. **Video AUC drop ≤ 0.02:** passes, since video is unchanged.
4. **AI shown HIGH at most 10 points below unedited:** fails for
   - grain (−24.0 / −15.3 points);
   - sharpen (−22.7 / −13.3);
   - chain_shot on the MJ set (−12.7);
   - crop80 on Defactify (−10.7).

   Two of these are new: Defactify crop80 and MJ sharpen.
5. **Universal pattern ≤ 20%:** fails, at 65% (from 75%). Universal framing is gone
   (33% → 0%).
6. **Transfer from open detectors ≤ 30%:** fails, at 88% (from 98%).
7. **White box:** reported. Still 100%, as expected.

Reading:
- The photo path is better than the shipped app on accuracy, false accusations after
  WebP, and every attack measured.
- The robustness gates (5, 6) and the grain/sharpen edits remain open work.
- Video needs its own training data (open video frames) before it can share the
  fine-tuned weights.

### Thresholds and real-world inputs (after v0.2.0)

**How the bands are set.** `tools/calibrate.py` picks both from benchmark data:
- HIGH is the lowest cut-off where at most 5% of real images show HIGH, in every
  dataset × condition.
- LOW is the highest cut-off where at most 10% of AI images show LOW.

The rule is lopsided on purpose: calling a real photo AI is the worse mistake. For
v0.2.0 the bands are **HIGH ≥ 0.90** and **LOW < 0.15**:

| Path | Real shown HIGH (worst) | AI shown LOW (worst) | Runs |
|---|---|---|---|
| Photos | 4.0% | 7.6% | Ensemble build 37787974107 |
| Video | 2.0% | 9.0% | Ensemble build 36196623887 |

Everything in between is UNCERTAIN.

**Shared screenshots** ([Robustness eval 37835245126](https://github.com/as791/genned/actions/runs/37835245126)).

Until now, a screenshot file was classified whole, status bar and captions included.
`app_screenshot` simulates that: the image laid out as a 1080×2400 social-app
screenshot. `app_screenshot_crop` is the same screenshot after the app's new picture
crop (`ScreenshotCrop.kt`, mirrored in `tools/screenshot_crop.py`). Results for the app
ensemble, 150 AI + 150 real images per dataset (Defactify / MJ set / OpenFake):

| Condition | AUC | AI shown HIGH | AI shown LOW | Real shown HIGH | Gates |
|---|---|---|---|---|---|
| original | 0.992 / 0.854 / 0.925 | 66.0 / 39.3 / 44.7% | 2.0 / 3.3 / 4.7% | 0.0 / 3.3 / 0.7% | pass |
| app_screenshot (before) | 0.967 / 0.826 / 0.900 | 62.0 / **24.7** / 37.3% | 1.3 / 6.7 / 6.7% | 0.0 / 0.7 / 0.7% | MJ set fails (−14.7 pts) |
| app_screenshot_crop (now) | 0.981 / 0.846 / 0.915 | 71.3 / 36.7 / 46.0% | 1.3 / 4.0 / 6.7% | 0.0 / 3.3 / 1.3% | pass |

Classifying the whole screen pushed obvious AI into UNCERTAIN. The crop recovers the
unedited numbers.

**Real phone photos** ([Robustness eval 37836666781](https://github.com/as791/genned/actions/runs/37836666781)).

None of the other real sets (COCO, ImageNet, DOCCI) are modern phone photos, so this set
was added. `phone-photos` is 300 random photos from LAION-Mobile
(`sumathiselvan/LAION-Mobile-streaming`, a community MDS mirror; 375 of 458 shards
present), kept only when their EXIF make is a phone brand: Apple 197, Samsung 70,
Huawei 22, Xiaomi 9, Oppo 2. It is real-only, so AUC is n/a.

- **Real shown HIGH: 3.0% unedited; worst 4.7% (crop80).** Every one of the 19
  conditions is at or under the 5% rule, including WebP (3.7%), the screenshot crop
  (4.3%) and the filter chain (4.0%). HIGH stays at 0.90.
- **Phone photos sit higher than the curated real sets.** Unedited, 27% score ≥ 0.5,
  against 1.3% for COCO (Defactify) and 8% for ImageNet / DOCCI (OpenFake). The MJ set's
  "real" images, whose source is unverified, are at 35%. Score bins:

  | Score | 0–0.1 | 0.1–0.2 | 0.2–0.5 | 0.5–0.9 | ≥ 0.9 |
  |---|---|---|---|---|---|
  | Photos | 86 | 52 | 80 | 73 | 9 |

  So roughly 30–45% read LOW and 50–65% UNCERTAIN; HIGH is 3%. That matches "too many
  UNCERTAIN" on real phone photos. The cause is the score distribution, not the cut-off:
  - LOW is set by the AI side (AI shown LOW ≤ 10%), so it can't move without letting
    more AI read LOW;
  - the fix is calibration or training that includes phone photos as real, which needs
    its own measurement before it changes anything.
- Community Forensics alone: 4.0% real shown HIGH (worst 8.7% under a filter). The
  ensemble is the safer of the two.

**Refit test: phone photos counted as real**
([Robustness eval 37889743605](https://github.com/as791/genned/actions/runs/37889743605),
`tools/calibration_refit.py`). Not shipped.

What was refit: only the photo calibration's slope and intercept. The models and the
standardization stay as shipped.
- Fit on Defactify + the MJ set + 300 phone photos.
- OpenFake is check-only, never fit on.
- Phone photos are held-out (2-fold).
- 300 per class; conditions original / jpeg75 / social.

| Candidate | Slope / intercept | Phone photos LOW / UNCERTAIN / HIGH (original) | AI shown HIGH: Defactify / MJ set / OpenFake (original) | Worst AI shown LOW | Worst real shown HIGH |
|---|---|---|---|---|---|
| shipped | 3.264 / 0.026 | 37.7 / 59.3 / 3.0% | 64.7 / 44.0 / 47.3% | 7.0% | 4.3% |
| pooled | 3.154 / −0.585 | 45.3 / 53.3 / 1.3% | 51.3 / 30.3 / 38.0% | 9.7% | 2.0% |
| balanced | 3.118 / −0.959 | 56.7 / 43.0 / 0.3% | 42.7 / 24.7 / 34.0% | **12.7%** (fails) | 1.3% |

Reading:
- "Pooled" meets both rules, only just (AI LOW 9.7%). It moves 6 points of phone photos
  out of UNCERTAIN, and costs 9–14 points of AI shown HIGH on every AI set.
- "Balanced" moves 16 points but breaks the AI-LOW rule.
- Phone photos and AI images overlap in score. Calibration only slides the same cut along
  that overlap, so every point of real photos moved to LOW costs about two points of AI
  moved out of HIGH.
- The way to fix this is model separation: training with phone photos as real. Calibration
  can't do it.

**Photo LOW cut-off 0.15 → 0.20 (shipped in v0.2.2)**
([Robustness eval 38531209175](https://github.com/as791/genned/actions/runs/38531209175),
`tools/band_sweep.py`). The maintainer chose fewer UNCERTAIN results on photos.

The app's exact photo probabilities were used, 150 per class, 4 datasets × 19 conditions.
HIGH stays at 0.90, so no real image moves to HIGH.

| | LOW < 0.15 | LOW < 0.20 |
|---|---|---|
| Real phone photos LOW / UNCERTAIN / HIGH (original) | 36.0 / 61.3 / 2.7% | 44.0 / 53.3 / 2.7% |
| Real images in UNCERTAIN, mean over datasets (original) | 42.2% | 36.5% |
| AI images in UNCERTAIN, mean (original) | 46.7% | 44.7% |
| Worst AI shown LOW, clean conditions (rule ≤ 10%) | 6.7% | 8.7% |
| Worst AI shown LOW under an edit | 14.7% (OpenFake sharpen) | 20.0% (OpenFake sharpen) |
| Cells with AI shown LOW > 10% | 2 | 7 |

The 7 failing cells at 0.20:
- Defactify and OpenFake grain;
- MJ set and OpenFake chain_shot;
- OpenFake screenshot, sharpen, and the uncropped app_screenshot.

**Video stays at 0.15.** In Ensemble build 36196623887, 0.20 shows 14% of AI videos as
LOW, against 9% at 0.15. The app therefore has two cut-offs:
- `EvidenceWeights.PHOTO_LOW_THRESHOLD`, used for photos and overlay captures;
- `LOW_THRESHOLD`, used for video.

`EvidenceEngine` takes the cut-off as a constructor parameter. `tools/evaluate.py`
mirrors both values: `LOW_THRESHOLD` (photo) and `VIDEO_LOW_THRESHOLD`.

### Accuracy round 4: phone photos, newer generators, attacks (#16)

Both photo models were retrained on GitHub's CPU runners (`Phase 3 train`), with real
phone photos added as real examples and open-weights generators only. Nothing else in the
recipe is new: everyday-edit augmentation, edit consistency, universal adversarial training.

| | Community Forensics (Run A) | EfficientNet-B4 (Run B) |
|---|---|---|
| Train run | [43083106402](https://github.com/as791/genned/actions/runs/43083106402) | [43242952132](https://github.com/as791/genned/actions/runs/43242952132) |
| OpenFake / Defactify images per class | 4,000 / 1,000 | 2,400 / 600 |
| Real phone photos (LAION-Mobile train shards) | 2,000 | 1,200 |
| Epochs run; weights selected | 5; epoch 5 | 3; epoch 1 |

The files were built and checked in
[Ensemble build 43339026079](https://github.com/as791/genned/actions/runs/43339026079).

**Held-out results.** 300 images per class, the previous models ("Before", shipped from
v0.2.0) re-measured on the same images ([Robustness eval 43370045934](https://github.com/as791/genned/actions/runs/43370045934),
report [43379280573](https://github.com/as791/genned/actions/runs/43379280573)). Bands as
before the change (LOW < 0.20, HIGH ≥ 0.90), each set scored with its own constants.
"Run A only" swaps just the Community Forensics file.

| | Before | Run A only | Run A + Run B (shipped in v0.5.0) |
|---|---|---|---|
| Phone photos (LAION-Mobile test shards): LOW / UNCERTAIN / HIGH | 40.3 / 56.3 / 3.3% | 62.3 / 37.0 / 0.7% | 70.7 / 28.7 / 0.7% |
| OpenFake: AUC; AI shown HIGH | 0.925; 47.3% | 0.934; 50.3% | 0.953; 56.3% |
| Defactify: AUC; AI shown HIGH | 0.994; 64.7% | 0.995; 67.7% | 0.997; 79.0% |
| MJ set: AUC; AI shown HIGH | 0.867; 44.0% | 0.869; 46.0% | 0.896; 50.3% |
| Everyday edits: failing cells of 57 | 15 | 16 | 17 |
| Everyday edits: worst AI shown LOW | 16.0% | 15.0% | 14.3% |
| Everyday edits: mean AI shown HIGH over the 54 edited cells | 48.0% | 50.2% | 58.4% |
| Worst real shown HIGH, any set × edit | 11.7% | 12.0% | 5.3% |

A second phone-photo set (Unsplash, test-only, never trained on) is reported on its own:
UNCERTAIN 44.0% before, 35.0% with Run A only, 22.7% with Run A + Run B.

What the targets were and how they came out:
- **Phone photos, UNCERTAIN down by at least 10 points:** met (−27.6 and −21.3 points).
- **OpenFake, AI shown HIGH up by at least 5 points, AUC not lower:** met (+9.0).
- **Everyday edits, fewer than 9 failing cells and no cell with more than 10% of AI shown
  LOW:** not met. Edited AI images are caught more often in absolute terms, but the
  failing-cell count measures the drop from unedited images, and those improved more.
- **Real shown HIGH at most 5% everywhere:** one cell is just over (MJ set after
  chain_filter, 5.3%; 2.3% before). The previous worst cell (MJ set after WebP 50, 11.7%)
  is now inside the rule.

Per cell, over the 57 AI cells: AUC is higher in 53 and lower in 4 (all Defactify, by at
most 0.009); AI shown HIGH is higher in 56 and lower in 1 (MJ set after WebP 50, 52.7 →
48.0%).

**Deliberate attacks** (reported, not a target;
[Adversarial eval 43370049130](https://github.com/as791/genned/actions/runs/43370049130),
Run A only: [43143129714](https://github.com/as791/genned/actions/runs/43143129714)).
Share of images an attack flips at 8/255, 60 images per row (30 for the black-box attack):

| Attack | Before | Run A only | Run A + Run B |
|---|---|---|---|
| Universal pattern, AI made to look real | 65% | 65% | 28% |
| Transfer from public detectors, AI made to look real | 88% | 90% | 65% |
| Black-box query attack: direct / after re-saving | 70 / 50% | 70 / 53% | 40 / 30% |
| Universal or transfer pattern, real made to look AI | 0% | 0% | 0 to 3% |
| White box | 100% | 100% | 100% |

The Phase 3 gates (universal ≤ 20%, transfer ≤ 30%) are still not met.

**Video keeps the published weights, in a second copy.** The EfficientNet file used to be
shared by photos and video. With Run B's file in the video path
([build 43339030487](https://github.com/as791/genned/actions/runs/43339030487), 100
videos per class):

| Test set | Published file | Run B's file |
|---|---|---|
| DeepAction: AUC; AI caught at 5% false alarms | 0.958; 82% | 0.939; 74% |
| DF26: AUC; AI caught at 5% false alarms | 0.746; 30% | 0.785; 35% |

The rule was "video not worse", so the maintainer chose to keep the published file for
video as `ai-image-detector-video.onnx` (+35.2 MB per APK). Video results are unchanged.
A fine-tune of Community Forensics on GenVideo frames was also tried and rejected
(DeepAction AUC 0.958 → 0.737; [train run 43164376867](https://github.com/as791/genned/actions/runs/43164376867)).

**Calibration and bands.**
- Photo constants are the build's own (`EnsembleConfig.Photo`): standardization
  −0.09054 / 3.41626 (primary) and −1.48263 / 6.01668 (Community Forensics), slope 3.94365,
  intercept 0.27254. Refitting slope and intercept with phone photos counted as real does
  not qualify: AI shown LOW rises to 13.0% (pooled) or 16.3% (balanced).
- HIGH stays at 0.90. At 0.85, up to 7.0% of edited real images would show HIGH.
- **Photo LOW cut-off 0.20 → 0.15**, chosen by the maintainer:

| With the round 4 models | LOW < 0.20 | LOW < 0.15 (shipped) |
|---|---|---|
| Phone photos shown UNCERTAIN | 28.7% | 34.3% |
| Unsplash set shown UNCERTAIN | 22.7% | 29.3% |
| Worst unedited AI set shown LOW (rule ≤ 10%) | 11.3% | 7.3% |
| Worst edited AI set shown LOW | 14.3% | 12.7% |
| Cells with AI shown LOW > 10% | 11 | 3 |
| Failing edit cells | 17 | 12 |

- **Primary model alone.** If the photo Community Forensics copy does not load, the
  retrained primary runs alone. Its logit gaps are smaller than the published model's, so
  it has its own Platt fit (`ModelConfig.PHOTO_CALIBRATION_*`): slope 0.7748, intercept
  0.1916, from 3,600 scores
  ([report run 43391428013](https://github.com/as791/genned/actions/runs/43391428013)).
  It is weaker than the ensemble: at LOW < 0.20 / HIGH ≥ 0.90, up to 8.0% of real phone
  photos show HIGH and up to 9.7% of AI images show LOW. The video fallback keeps the
  published model's constants.

**Cost.** The APK grows by about 35 MB (four model files, 157.5 MB in total). The video
pair loads on the first video, so a session that checks both photos and video holds four
models in memory instead of three.

### Accuracy round 5: young people's photos, partial AI edits, more generators

**Why.** The v0.5.0 scorecard (below) found three weaknesses:
- real photos of young children wrongly shown "Likely AI-generated" (FairFace ages 3–9:
  4.6% and 7.8% in two samples, against about 1% for adults);
- AI edits of part of a real photo usually missed (MagicBrush: 56% shown "Likely not");
- weaker results on the outside test set (Community Forensics-Eval AUC 0.868).

**Data added to the round 4 recipe** (open-weights generators only, nothing test-only or
non-commercial):
- **Inpainting pairs:** 1,601 real phone photos (LAION-Mobile train shards, not COCO)
  and the same photos with 5–35% of the picture filled by an open-weights inpainting
  model: Stable Diffusion 1.5 inpainting (CreativeML OpenRAIL-M) for 1,020 pairs,
  Kandinsky 2.2 (Apache-2.0) for 581. 70% paste the original pixels back outside the
  mask. 1,441 for training, 160 held out for validation
  ([Inpainting data 45952441287](https://github.com/as791/genned/actions/runs/45952441287),
  [46053046028](https://github.com/as791/genned/actions/runs/46053046028);
  `tools/make_inpaint_set.py`, `tools/merge_inpaint_pairs.py`).
- **Real faces:** the FairFace **train** split (CC-BY-4.0, Kärkkäinen & Joo 2021), half
  of them aged 0–19, balanced over ethnicity × gender. The fairness test uses the
  validation split, so no photo is in both.
- **More generators:** the Community Forensics **training** set
  (`OwensLab/CommunityForensics`, CC-BY-4.0, Park & Owens, CVPR 2025), Systematic and
  Manual subsets only: 1,787 AI images from 226 open-weights generators. Its commercial
  subset and its evaluation set are never read.
- OpenFake at most 300 images per generator (was 600), so more generators are seen.

**Training** (`phase3-train.yml`, aug+uat, edit consistency):

| | Community Forensics (Run A) | EfficientNet-B4 (Run B) |
|---|---|---|
| Train run | [46099674076](https://github.com/as791/genned/actions/runs/46099674076) | [46099676741](https://github.com/as791/genned/actions/runs/46099676741) |
| Images (AI + real) | 8,228 + 9,939 | 6,228 + 6,537 |
| FairFace faces / phone photos | 1,498 / 2,000 | 896 / 1,200 |
| Epochs run; weights selected | 5; epoch 5 | 2; epoch 0.61 |
| Validation clean AUC, start → selected | 0.821 → 0.919 | 0.726 → 0.756 |

Run B's validation fell after epoch 0.61 (clean AUC 0.709 at epoch 2), so the earliest
checkpoint was kept.

**Three pairings were built** (Ensemble builds
[46174200695](https://github.com/as791/genned/actions/runs/46174200695) A only,
[46174198226](https://github.com/as791/genned/actions/runs/46174198226) A + B,
[46192508383](https://github.com/as791/genned/actions/runs/46192508383) B only, i.e. Run B
with the round 4 Community Forensics copy) and measured with v0.5.0 on the same images.
App ensemble, unedited images unless noted; 95% intervals in brackets.

| Measure | v0.5.0 | A only | A + B | **B only (shipped)** |
|---|---|---|---|---|
| FairFace (1,190 real faces) shown HIGH | 0.9% | 0.1% | 0.0% | 0.3% [0.1–0.7%] |
| FairFace ages 3–9 shown HIGH | 4.6% [2.3–9.3%] | 0.7% | 0.0% | 1.3% [0.4–4.7%] |
| UTKFace (independent, 600 real faces) shown HIGH | 2.3% [1.4–3.9%] | **5.7%** | 1.2% | 1.0% [0.5–2.2%] |
| UTKFace ages 10–19 shown HIGH | 7.0% [3.4–13.7%] | **12.0%** | 3.0% | 2.0% [0.6–7.0%] |
| UTKFace groups flagged | ages 10–19 | 5 groups | none | none |
| MagicBrush edited photos shown LOW | 56.4% [50.4–62.4%] | 41.6% | 45.2% | 57.6% [51.6–63.6%] |
| OpenSDI partial edits shown LOW | 34.0% | 32.3% | 29.7% | 34.7% |
| Community Forensics-Eval AUC | 0.868 [0.826–0.908] | 0.878 | 0.867 | 0.854 [0.807–0.897] |
| Community Forensics-Eval AI shown LOW | 9.1% | 9.1% | 8.2% | 14.5% [8.2–21.8%] |
| OpenFake AUC | 0.953 [0.935–0.968] | 0.931 | **0.924** | 0.946 [0.927–0.963] |
| OpenFake caught @5% FA | 83.3% | 72.7% | 70.3% | 81.7% |
| Defactify AUC | 0.997 | 0.996 | 0.996 | 0.996 |
| MJ / DALL-E / SD / NBP AUC (after social re-save) | 0.896 (0.872) | 0.896 (0.859) | 0.885 (0.842) | 0.886 (0.856) |
| Phone photos shown HIGH (original / social) | 0.7 / 2.0% | 2.0 / 5.0% | 1.7 / 3.7% | 0.3 / 2.3% |
| Phone photos answered (not UNCERTAIN) | 65.7% [60.0–71.0%] | **53.0%** | **48.7%** | 60.3% |
| StyleGAN faces AUC; AI shown LOW after social re-save | 0.837; 22.0% | 0.850; 3.3% | 0.841; 5.3% | 0.822; **34.0%** |
| Everyday-edit grid: worst real shown HIGH; cells failing a gate | 5.7%; 25 | 6.7%; 23 | 6.0%; 26 | 5.0%; 28 |
| Universal pattern @8/255, AI made to look real | 36.7% [29–46%] | 39.2% | 50.0% | 50.0% [41–59%] |
| Transfer from open detectors @8/255 | 56.7% [48–65%] | 58.3% | 67.5% | 65.8% [57–74%] |
| Black box (score queries) | 33.3% | 30.0% | 30.0% | 43.3% [27–61%] |

Unsplash Lite phone photos (test only): shown HIGH 0.7% (v0.5.0), 0.3%, 0.3%, 0.3%;
answered 70.7%, 73.3%, 71.0%, 67.7%.

Runs: detection sets [46178015733](https://github.com/as791/genned/actions/runs/46178015733)
(v0.5.0), [46178018387](https://github.com/as791/genned/actions/runs/46178018387) (A),
[46178021450](https://github.com/as791/genned/actions/runs/46178021450) (A + B),
[46195871250](https://github.com/as791/genned/actions/runs/46195871250) (B); FairFace
[46178024122](https://github.com/as791/genned/actions/runs/46178024122) /
[46178026631](https://github.com/as791/genned/actions/runs/46178026631) /
[46178029492](https://github.com/as791/genned/actions/runs/46178029492) /
[46195873857](https://github.com/as791/genned/actions/runs/46195873857); MagicBrush
[46178036935](https://github.com/as791/genned/actions/runs/46178036935) /
[46178039674](https://github.com/as791/genned/actions/runs/46178039674) /
[46178042257](https://github.com/as791/genned/actions/runs/46178042257) /
[46195876299](https://github.com/as791/genned/actions/runs/46195876299); UTKFace, StyleGAN
and OpenSDI [46178044463](https://github.com/as791/genned/actions/runs/46178044463) /
[46178047080](https://github.com/as791/genned/actions/runs/46178047080) /
[46178049568](https://github.com/as791/genned/actions/runs/46178049568) /
[46195878918](https://github.com/as791/genned/actions/runs/46195878918); attacks
[45761322700](https://github.com/as791/genned/actions/runs/45761322700) (v0.5.0) /
[46178052052](https://github.com/as791/genned/actions/runs/46178052052) /
[46178054452](https://github.com/as791/genned/actions/runs/46178054452) /
[46195881811](https://github.com/as791/genned/actions/runs/46195881811). The v0.5.0 rows
reproduce the scorecard's earlier runs exactly.

**Decision.** The rules were set before training: OpenFake, Defactify and the MJ set no
worse beyond their 95% interval; phone false alarms ≤ 5% and "Uncertain" no worse beyond
its interval; no fairness group flagged.
- **A only fails fairness.** On faces it never trained on (UTKFace) it wrongly flags 12%
  of ages 10–19, 10.7% of White faces and 7.9% of women; it improved only on FairFace,
  whose train split it saw.
- **A + B fails OpenFake** (0.924, below v0.5.0's interval) **and phone-photo
  "Uncertain"** (answered 48.7%). The Run A copy causes both, mostly on Flux.2 Klein,
  Recraft v3 and Midjourney 7.
- **B only passes every rule**, and the maintainer chose it. It fixes the false alarms on
  young people's photos on both face sets.

**What B only costs** (stated in the README and the release notes):
- deliberate attacks get through more often: a universal pattern 50% (was 37%), transfer
  from open detectors 66% (was 57%), black-box queries 43% (was 33%; 20% either way after
  re-saving);
- more AI faces read "Likely not" after a social-media re-save (StyleGAN: 34%, was 22%);
- the outside set is a little weaker (AUC 0.854, was 0.868; AI shown LOW 14.5%, was 9.1%);
- AI edits of part of a photo are still missed (58% shown "Likely not").

FairFace ages 3–9 is still marked by the relative rule (2 of 151, above twice the overall
0.3%), far below the 5% limit.

**What changed in the app:** only `ai-image-detector.onnx` (photos and screen captures)
and its constants, mirrored in `tools/evaluate.py`:
- `EnsembleConfig.Photo`, from Ensemble build 46192508383 (the values the evaluations
  above used):
  - standardization 0.42378 / 3.73688 (primary) and −1.48263 / 6.01668 (Community
    Forensics, unchanged);
  - slope 3.75540, intercept 0.28723.

  Refitting slope and intercept with phone photos counted as real does not qualify: AI
  shown LOW rises to 12.3% (pooled) or 15.7% (balanced).
- `ModelConfig.PHOTO_CALIBRATION_*` (the primary alone, if the Community Forensics copy
  does not load): slope 0.6669, intercept −0.1795, from 3,600 scores in run 46195871250.
  - Real phone photos shown HIGH: 5.3% unedited and 7.0% after a social re-save (v0.5.0:
    5.0% and 8.0%).

The cut-offs stay HIGH 0.90 and photo LOW 0.15. At 0.85, up to 8.3% of edited real images
would show HIGH.

Video keeps its own files and constants, so it is unchanged.

**Check on main** ([Robustness eval 46230086593](https://github.com/as791/genned/actions/runs/46230086593),
main sets, 300 per class, original / jpeg75 / social / edits): all 228 "app ensemble"
rows match run 46195871250 exactly, so the committed file and constants are the ones
measured. The primary-alone rows have the same AUCs; their bands differ only because that
run scored them with v0.5.0's fallback calibration, and on main they reproduce the
5.3% / 7.0% above.

### Accuracy rounds 6 and 7: the attack figure

**Why.** Round 5's photo model made a universal adversarial pattern more effective:
on the same 120 images it shows 50.0% [41–59%] of AI images as "Likely not
AI-generated", against v0.5.0's 36.7% [29–46%]. The round 5 model was selected at
epoch 0.61, before its attack training reached full strength, while v0.5.0's photo model
(round 4 Run B, train run 43242952132) had trained at full strength. The goal: keep round
5's fix for young people's photos and bring the attack figure back near v0.5.0's.

**Round 6: more adversarial training. No eligible checkpoint, nothing built.** Two runs
from each starting model, round 5 Run B's recipe, a held-out tenth of the FairFace train
faces as a gate, and a stronger universal-attack term. Validation is on the bundled model
alone (750 images, 89 held-out faces; "real faces scored AI" means logit > 0, much looser
than the app's "Likely AI"):

| | Start | Epoch 1.0 | Epoch 2.0 |
|---|---|---|---|
| C1 (from v0.5.0's model): clean AUC | 0.751 | 0.729 | 0.735 |
| C1: universal robust accuracy @8/255 | 2.7% | 6.1% | 13.6% |
| C1: real faces scored AI | 21.3% | 25.8% | 20.2% |
| C2 (from round 5's model): clean AUC | 0.756 | 0.707 | 0.705 (stopped by the 0.05 guard) |
| C2: universal robust accuracy @8/255 | 2.9% | 10.9% | 8.0% |
| C2: real faces scored AI | 13.5% | 29.2% | 25.8% |

Further training on the CPU runners costs clean accuracy faster than it buys robustness,
and C2 undid the face fix (train runs 46277535253 and 46277539251).

**Round 7: change how the two photo models are combined; no retraining.**
`tools/build_models.py --bundled-blend` averages two bundled checkpoints that share the
same starting weights (both were fine-tuned from the same published weights with
BatchNorm frozen). `tools/ensemble_calibrate.py --photo-cf-weight` gives the Community
Forensics model, the harder member to fool, a larger share of the photo score:
`s = (1 − w)·zd + w·zc` (w = 0.5 is exactly the old mean). Five candidates, all with the
shipped Community Forensics file:

| Candidate | Ensemble build | Bundled model | w |
|---|---|---|---|
| blend25 | [46441170355](https://github.com/as791/genned/actions/runs/46441170355) | 75% round 5 + 25% v0.5.0 weights | 0.5 |
| blend50 | [46441189296](https://github.com/as791/genned/actions/runs/46441189296) | 50% + 50% | 0.5 |
| blend75 | [46441206535](https://github.com/as791/genned/actions/runs/46441206535) | 25% round 5 + 75% v0.5.0 | 0.5 |
| **w60** | [46441223118](https://github.com/as791/genned/actions/runs/46441223118) | round 5 as shipped | **0.6** |
| w70 | [46441241592](https://github.com/as791/genned/actions/runs/46441241592) | round 5 as shipped | 0.7 |

**Screening** (universal pattern at 8/255 on 300 images, worst of direct and after a JPEG
q75 re-save; FairFace 1,190 faces and UTKFace 600 faces, original):

| | Universal pattern, worst | FairFace ages 3–9 shown HIGH | UTKFace ages 10–19 shown HIGH |
|---|---|---|---|
| v0.5.0 ([46440281770](https://github.com/as791/genned/actions/runs/46440281770)) | 38.3% [33–44%] | 4.6% (flagged) | 7% (flagged) |
| v0.6.0, round 5 ([46440266760](https://github.com/as791/genned/actions/runs/46440266760)) | 48.3% [43–54%] | 1.3% | 2% |
| blend25 ([46448428589](https://github.com/as791/genned/actions/runs/46448428589)) | 45.3% (fails the ≤ 44% rule) | 2.0% | 2% |
| blend50 ([46448936089](https://github.com/as791/genned/actions/runs/46448936089)) | 42.3% | 3.3% | 3% |
| blend75 ([46445032669](https://github.com/as791/genned/actions/runs/46445032669)) | 41.3% | 3.3% | 3% |
| **w60** ([46444891745](https://github.com/as791/genned/actions/runs/46444891745)) | **41.7% [36–47%]** | **1.3%** | **1%** |
| w70 ([46447896063](https://github.com/as791/genned/actions/runs/46447896063)) | 36.3% [31–42%] | 1.3% | 0% |

The face runs are FairFace [46444909006](https://github.com/as791/genned/actions/runs/46444909006),
[46447912915](https://github.com/as791/genned/actions/runs/46447912915),
[46448446605](https://github.com/as791/genned/actions/runs/46448446605),
[46448954252](https://github.com/as791/genned/actions/runs/46448954252),
[46445048535](https://github.com/as791/genned/actions/runs/46445048535) and UTKFace
[46444925068](https://github.com/as791/genned/actions/runs/46444925068),
[46447931705](https://github.com/as791/genned/actions/runs/46447931705),
[46448463416](https://github.com/as791/genned/actions/runs/46448463416),
[46448974203](https://github.com/as791/genned/actions/runs/46448974203),
[46445066944](https://github.com/as791/genned/actions/runs/46445066944).

The blends are worse than w60 and w70 on both the attack and the faces, so only w60 and
w70 got the full evaluation (main sets: w60
[46453350722](https://github.com/as791/genned/actions/runs/46453350722), w70
[46453420425](https://github.com/as791/genned/actions/runs/46453420425); MagicBrush
[46453364822](https://github.com/as791/genned/actions/runs/46453364822) /
[46453439881](https://github.com/as791/genned/actions/runs/46453439881); AI faces and
partial edits [46453384253](https://github.com/as791/genned/actions/runs/46453384253) /
[46453457819](https://github.com/as791/genned/actions/runs/46453457819); attacks
[46453403560](https://github.com/as791/genned/actions/runs/46453403560) /
[46453474985](https://github.com/as791/genned/actions/runs/46453474985)). App ensemble,
unedited unless noted:

| | v0.5.0 | v0.6.0 (round 5) | **w60** | w70 |
|---|---|---|---|---|
| OpenFake AUC | 0.953 [0.935–0.968] | 0.946 | **0.952** | 0.955 |
| Defactify AUC | 0.997 [0.994–0.999] | 0.996 | **0.997** | 0.996 |
| MJ / DALL-E / SD / NBP AUC | 0.896 [0.873–0.921] | 0.886 | **0.880** | 0.869 (below v0.5.0's interval) |
| Same, after a social-media re-save | 0.872 [0.845–0.899] | 0.856 | **0.850** | 0.838 (below) |
| Community Forensics-Eval AUC / AI shown LOW | 0.868 / 9.1% | 0.854 / 14.5% | **0.864 / 12.7%** | 0.865 / 12.7% |
| Phone photos shown HIGH, unedited / social / answered | 0.7 / 2.0 / 65.7% | 0.3 / 2.3 / 60.3% | **0.7 / 1.3 / 65.7%** | 0.7 / 1.0 / 68.7% |
| Edited real photos, worst shown HIGH | 5.7% | 5.0% | **4.3%** | 4.3% |
| MagicBrush edits shown LOW | 56.4% | 57.6% | **60.0%** | 60.4% |
| StyleGAN faces AUC / shown LOW after a social re-save | 0.837 / 22.0% | 0.822 / 34.0% | **0.876 / 24.0%** | 0.909 / 11.3% |
| Universal pattern @8/255 (120 images) | 36.7% | 50.0% | **41.7%** | 35.0% |
| Transfer from open detectors @8/255 | 56.7% | 65.8% | **55.8%** | 46.7% |
| Black box (score queries) @8/255 | 33.3% | 43.3% | **23.3%** | 20.0% |
| Fairness groups flagged | FairFace 3–9, UTK 10–19 | FairFace 3–9, 0–2 (relative rule) | **same as v0.6.0** | adds East Asian (2 of 170), UTK 0–2 (1 of 100) |

Unsplash Lite phone photos: shown HIGH 0.7 / 0.3 / 0.7 / 0.7%, answered 70.7 / 67.7 /
67.7 / 67.3%.

- **w70 fails a pre-set rule**: the MJ set falls just below v0.5.0's interval, unedited and
  re-saved. It also adds two weak fairness flags, and transfer attacks that make a real
  photo look AI rise to 9.2% (others 3–5%).
- **w60 passes every rule on the same basis as v0.6.0**, and the maintainer chose it.
  Against v0.6.0 it lowers every attack figure, improves the outside set and AI faces after
  a re-save, and keeps the faces fix unchanged (FairFace is the same 3 of 1,190 photos).
  Its one cost is partial AI edits: 60.0% shown LOW, against 57.6% (intervals overlap).

**What changed in the app:** no model file. `EnsembleConfig.Photo` gets `WEIGHT_CF = 0.6`,
slope 3.69439 and intercept 0.32211 (Ensemble build 46441223118; standardization
unchanged), mirrored in `tools/evaluate.py` `APP_ENSEMBLE`. The cut-offs stay HIGH 0.90
and photo LOW 0.15; at 0.85, up to 6.3% of edited real images would show HIGH. The
fallback calibration (the bundled model alone) and video are unchanged.

**Parity check on main (commit 4c0d4dd).** Robustness eval
[46476573313](https://github.com/as791/genned/actions/runs/46476573313) reproduces every
app-ensemble row of 46453350722 on OpenFake, Defactify, the MJ set, Community
Forensics-Eval and the phone photos. Unsplash rows differ by up to 0.7 points, and so do
that set's bundled-model-alone rows, which the weighting doesn't touch: a few downloaded
photos differed between the runs, not the constants. The headline Unsplash row is identical.

**The universal-pattern figure moves from fit to fit.** Adversarial eval on main
([46476589727](https://github.com/as791/genned/actions/runs/46476589727), uap, 8/255, 300
images per class) gave 35.3% [30–41%] direct and 39.3% laundered. The same eval on the
w60 branch gave 40.3% / 41.7% twice:
[46444891745](https://github.com/as791/genned/actions/runs/46444891745) and the re-run
[46492507858](https://github.com/as791/genned/actions/runs/46492507858). Clean scores were
identical in all three. So the fit is repeatable for identical inputs on the same kind of
runner, but a tiny change moves it by about 5 points. Two such changes separate main's run
from the branch runs: the constants rounded to 5 decimals, and a runner in a different
region (the branch runs were in westus3, main's in eastus). Treat any single universal-pattern figure
as carrying about ±5 points on top of its sampling interval. This document and the README
quote the higher, branch figure (41.7%).

### Accuracy round 8: tiles for partial AI edits (tried, not shipped)

**Question.** v0.6.0 shows 60.0% [54–66%] of MagicBrush's AI-inpainted photos as "Likely not
AI-generated". Both models judge the whole picture, so a small edited area barely moves
the score. Does scoring overlapping tiles fix this without retraining?

**Method** (`tools/tiles.py`, `tools/tile_eval.py`, `tools/tile_report.py`; Tile eval
[48006724915](https://github.com/as791/genned/actions/runs/48006724915), v0.6.0 models,
unedited and after a social re-save):
- **Tiles:** square, side half the short edge, at least 3 per axis (3×3 for 4:3 photos, 3×4
  for 16:9), each scored like a whole photo.
- **Rule L:** a whole-photo "Likely not" becomes "Uncertain" when the highest tile reaches t.
  It can't add a "Likely AI" answer.
- **Sweep:** t from 0.30 to 0.90, with the tile scored by the ensemble, Community Forensics
  alone, or the bundled model alone.
- **Pass rule, fixed before measuring:**
  - MagicBrush "Likely not" must fall beyond its interval in both conditions;
  - real phone photos may lose at most 5 points of definite answers.
- **Parity:** the whole-photo rows reproduce the v0.6.0 evals exactly (MagicBrush 60.0%,
  phone photos answered 65.7%, OpenFake AI LOW 7.0%, cf-eval 12.7%, OpenSDI 34.0%).

**Result: none of the 21 settings passes.** Lifting edited photos out of "Likely not" costs
real photos almost one for one. Ensemble tile score:

| t | MagicBrush shown "Likely not" (unedited / social) | Real phone photos answered (unedited / social) | OpenSDI shown "Likely not" |
|---|---|---|---|
| today | 60.0% / 63.6% | 65.7% / 58.3% | 34.0% |
| 0.50 | 40.4% [35–47] / 50.8% | 54.0% / 53.3% | 26.7% |
| 0.60 | 45.2% [39–51] / 55.6% | 57.3% / 54.7% | 29.3% |
| 0.70 | 50.4% [44–57] / 58.0% | 60.7% / 57.0% | 30.3% |

The single-model tile scores are worse:
- **Community Forensics alone** costs more answers on Unsplash and FairFace.
- **The bundled model alone** fires on most real photos: 23.7% of phone photos answered at
  t = 0.50.

**Why.** Up close, the models barely tell an edit from the untouched photo. The AUC of the
highest tile on MagicBrush is 0.659 against 0.608 for the whole photo, and 0.576 against
0.593 after a social re-save. A tile that looks AI is about as likely in a real photo as in
an edited one.

**Other findings:**
- **Rule H** ("Uncertain" becomes "Likely AI" when 2 tiles reach 0.95) raised real phone
  photos shown "Likely AI" from 0.7% to 1.3%, so it was not considered further.
- **Community Forensics tiles on the outside set:** the max-tile AUC on Community
  Forensics-Eval is 0.929 against 0.864 for the whole photo, a lead for a later round on
  the outside-set weakness. Most of the gain is gone after a social re-save (0.872 against
  0.859).
- **Cost:** tiles take 6× the whole-photo time on the CI runner (1,159 ms against 192 ms
  median).

Nothing in the app changed. Partial edits stay a documented limit. A fix needs a model
that localizes edits (trained on inpainting masks), not the same whole-image models run
on crops.

## Evaluation scorecard (round 5 photo model with round 7 weighting, November 2026)

The reference for later rounds: every measure, with its 95% interval, for the app as it
ships since accuracy rounds 5 and 7 (v0.5.0's and v0.6.0's numbers are in the round 7 table)
(the two photo models combined, rows named `app ensemble` in `tools/evaluate.py`
output; the `app as shipped` rows are the bundled model alone). Intervals: stratified
bootstrap, 1,000 resamples (AUC, AP, catch rates, band rates); Wilson intervals for
per-group rates and attack success. Every number below is copied from the linked run's
report.

**How the metrics read.**
- *AUC*: the chance a random AI image scores above a random real one.
- *AP*: average precision, area under the precision-recall curve.
- *Caught @5% FA*: share of AI images caught when at most 5% of real images are flagged.
- *Real shown HIGH*: real images wrongly shown "Likely AI-generated" (score ≥ 0.90; the
  app's rule is at most 5%).
- *AI shown LOW*: AI images shown "Likely not AI-generated" (score < 0.15).
- *Answered*: share of images that get a definite answer, not "Uncertain".

### Detection, unedited images

[Robustness eval 46453350722](https://github.com/as791/genned/actions/runs/46453350722),
300 images per class per set (Community Forensics-Eval: 110 AI).

| Set | AUC | AP | Caught @5% FA | Real shown HIGH | AI shown LOW | Answered |
|---|---|---|---|---|---|---|
| Defactify | 0.997 [0.994–0.999] | 0.997 | 98.0% | 0.0% | 0.0% | 80.5% |
| OpenFake (newest generators) | 0.952 [0.934–0.968] | 0.961 | 83.0% | 0.0% | 7.0% | 71.7% |
| MJ / DALL-E / SD / Nano Banana Pro | 0.880 [0.854–0.906] | 0.886 | 55.3% | 3.0% | 5.3% | 50.0% |
| **Community Forensics-Eval** (external) | **0.864 [0.817–0.906]** | 0.806 | 62.7% | 1.3% [0.3–2.7%] | 12.7% [7.3–19.1%] | 62.0% |

Real phone photos (LAION-Mobile test shards): 0.7% shown HIGH, 1.3% after a social-media
re-save; 65.7% answered.

Unsplash Lite phone photos: 0.7% shown HIGH, 0.7% after a re-save; 67.7% answered.

Community Forensics-Eval is its authors' own test set: thousands of generators (GANs,
diffusion models, commercial tools; test only, CC-BY-NC-SA), so it is the closest to a
fair external comparison. It is Genned's weakest set (about v0.5.0's 0.868), but false alarms stay under the 5% rule. Its weakest generators by AP are older GANs (DFGAN, Hourglass) and DALL-E 2
([freshness run 45761979310](https://github.com/as791/genned/actions/runs/45761979310)).

Not yet measured: Deepfake-Eval-2024 (gated on Hugging Face: the owner of the `HF_TOKEN`
account has to accept its terms) and Chameleon (access on request from its authors).

### AI-edited real photos

[Robustness eval 46453364822](https://github.com/as791/genned/actions/runs/46453364822):
MagicBrush test split, 250 real MS-COCO photos and the same photos after one AI edit
(DALL-E 2 inpainting from an instruction such as "put a cat on the seat"), both saved as
PNG at the same size.

| Condition | AUC | Caught @5% FA | Edited shown LOW | Original shown HIGH |
|---|---|---|---|---|
| Unedited files | 0.608 [0.559–0.660] | 10.8% | **60.0% [53.6–66.0%]** | 0.4% |
| After a social-media re-encode | 0.593 [0.544–0.643] | 10.4% | 63.6% [57.2–69.2%] | 0.4% |

**The app does not detect AI edits of part of a real photo:** more than half are shown
"Likely not AI-generated". The models score the whole image, and a small inpainted region
barely moves the score. Round 5's training on inpainted photos did not change this for
the shipped pairing (OpenSDI partial edits by SD 2, SD 3, SDXL and Flux: 34.0% shown LOW,
[run 46453384253](https://github.com/as791/genned/actions/runs/46453384253)).

### Fairness: real photos wrongly shown "Likely AI-generated"

FairFace (CC-BY-4.0), real faces balanced over ethnicity × gender, 1,190 photos of the
validation split
([run 46444909006](https://github.com/as791/genned/actions/runs/46444909006)), and
UTKFace (in-the-wild faces, test only), 600 photos, 100 per age band
([run 46444925068](https://github.com/as791/genned/actions/runs/46444925068)). A group is
flagged above 5%, or above twice the overall rate with its interval wholly above it.

| Group | FairFace | UTKFace |
|---|---|---|
| All | 0.3% [0.1–0.7%] | 0.5% [0.2–1.5%] |
| Each ethnicity | 0.0–0.6% | 0.0–1.1% |
| Female / Male | 0.2% / 0.3% | 1.0% / 0.0% |
| Children aged 3–9 | 1.3% [0.4–4.7%] (2 of 151) | 0.0% |
| Ages 10–19 | 0.0% | 1.0% [0.2–5.4%] |
| Aged 0–2 | 4.3% (1 of 23) | 1.0% |

v0.5.0 showed children aged 3–9 as "Likely AI" 4.6% and 7.8% of the time (two FairFace
samples) and UTKFace ages 10–19 7.0%. Round 5 brought both down, and round 7's weighting
keeps that. FairFace ages 3–9 and
0–2 are still marked by the relative rule (2 of 151 and 1 of 23 photos, against an overall
0.3%), far below the 5% limit; no UTKFace group is flagged. Real phone photos by phone make
were measured with v0.5.0: no make flagged (Apple 0.5%, Samsung 1.6% of 64; after social
edits Samsung 4.7%).

### Content Credentials

- **Conformance with the reference tool**
  ([device test 45765003049](https://github.com/as791/genned/actions/runs/45765003049)):
  all 51 image and video samples in the C2PA SDK's test set, read the way the app reads
  them, against c2patool 0.28.6. 49 agree; 2 differ for known reasons (a remote manifest,
  which the app never fetches; an MP4 c2patool can't read either). With c2pa-android
  0.0.17 one sample disagreed: `polyglot_signed.jpg`, a file valid as two formats at once,
  was read as validly signed. Fixed by c2pa-android 0.1.2.
- **Coverage** ([run 46195871250](https://github.com/as791/genned/actions/runs/46195871250)):
  files carrying a C2PA manifest at all: 18 of 300 OpenFake AI images (6.0%), none in any
  other set, real or AI. On these sets the check almost never decides a result; detection
  does the work.

### Cost on a device

Android emulator (x86_64, API 33). Emulator numbers are relative, for catching
regressions, not phone speeds.

| Models | First photo check (loads models) | Later photo checks (median) | Video check (median) | Peak memory, photo / video |
|---|---|---|---|---|
| v0.5.0 ([device test 45765003049](https://github.com/as791/genned/actions/runs/45765003049)) | 1.9 s | 0.56 s | 2.8 s | 529 MB / 867 MB |
| Round 5 photo model ([device test 46230088702](https://github.com/as791/genned/actions/runs/46230088702)) | 2.2 s | 0.66 s | 3.0 s | 411 MB / 875 MB |

The round 5 photo file has the same architecture and size as v0.5.0's. Each row is one
emulator run, so the small time differences (including video, whose models did not
change) are not separated from run-to-run variation. APK sizes (v0.5.0 release): 190 MB
(arm64-v8a), 177 MB (armeabi-v7a), 172 MB (x86_64), 171 MB (x86), 263 MB universal; the
round 5 build's release APKs together are 3 KB larger than the build before it
([Android CI 46230081214](https://github.com/as791/genned/actions/runs/46230081214)).

### Robustness to bad files

Unit tests with a seeded fuzz loop (`PngChunkReaderTest`, `ImageLoaderTest`,
`VideoFrameSamplerTest`) found five crashes, each fixed after its test failed first
([red run 45688769620](https://github.com/as791/genned/actions/runs/45688769620), green run
[45689575659](https://github.com/as791/genned/actions/runs/45689575659)): a PNG chunk
length near the 32-bit limit; many small compressed text chunks exhausting memory; a
video frame the decoder throws on; a video where every frame fails; running out of memory
mid-video. Running out of memory while decoding, rotating or scaling an image, and
malformed EXIF, now also end as "couldn't check" instead of a crash.

### Compared with other open detectors

Same unedited images for every detector (300 AI + 300 real per set; 110 AI on cf-eval;
300 real phone photos). Other detectors: [Robustness eval 46273604523](https://github.com/as791/genned/actions/runs/46273604523)
(`compare_detectors`, each with its own preprocessing, "AI" = its own 0.5 decision point).
Genned v0.5.0/v0.5.1 (the current download): [run 46178015733](https://github.com/as791/genned/actions/runs/46178015733),
same sets and seeds; "AI" = "Likely AI-generated". Test use only; none of these ships.

| Detector | OpenFake AUC / AP / caught @5% FA | MJ set AUC | cf-eval AUC / caught @5% FA | Defactify AUC | Phone photos called AI |
|---|---|---|---|---|---|
| Genned v0.5.1 | 0.953 / 0.961 / 83.3% | 0.896 | 0.868 / 60.9% | 0.997 | 0.7% |
| Round 5 model with round 7 weighting (not released) | 0.952 / 0.961 / 83.0% | 0.880 | 0.864 / 62.7% | 0.997 | 0.7% |
| `OwensLab/commfor-model-384` | 0.916 / 0.928 / 68.3% | 0.615 | 0.964 / 89.1% | 0.940 | 0.3% |
| `Ateeqq/ai-vs-human-image-detector` | 0.900 / 0.918 / 68.7% | 0.875 | 0.517 / 20.0% | 0.826 | 35.3% |
| `Organika/sdxl-detector` | 0.700 / 0.730 / 25.3% | 0.719 | 0.768 / 33.6% | 0.829 | 35.7% |
| `umm-maybe/AI-image-detector` | 0.645 / 0.701 / 27.3% | 0.701 | 0.576 / 8.2% | 0.632 | 8.7% |
| `dima806/ai_vs_real_image_detection` | 0.761 / 0.726 / 18.0% | 0.463 | 0.671 / 14.5% | 0.696 | 81.3% |

Home advantages: Genned trained on OpenFake and Defactify train splits (tests use their test
splits); Community Forensics 384 on the Community Forensics training set, the source of
cf-eval. On cf-eval, Community Forensics 384 is clearly better (AUC 0.964 [0.942–0.984] vs
0.868 [0.826–0.908]); on the MJ set, which Genned never trained on, Genned is best, with
Ateeqq SigLIP close (0.875). The other detectors' training data is not fully known, so they
may have seen some of these generators.
Commercial detectors are not compared: that would mean uploading test images.

### Freshness

`.github/workflows/freshness.yml` re-tests the app on OpenFake and Community
Forensics-Eval on the 1st of each month and posts one line per set to
[issue #17](https://github.com/as791/genned/issues/17), marking an AUC drop above 0.03.

### Deliberate attacks

[Adversarial eval 46453403560](https://github.com/as791/genned/actions/runs/46453403560):
the shipped ensemble, 120 attacked AI and 120 real images per row (30 for the black-box
attack), one job per budget. Share of images an attack flips, direct (no re-save), with
95% Wilson intervals:

| Attack | 2/255 | 4/255 | 8/255 |
|---|---|---|---|
| White box (PGD with EOT), AI made to look real | 100% [97–100%] | 100% | 100% |
| White box, real made to look AI | 100% | 100% | 100% |
| **Universal pattern**, AI made to look real (gate ≤ 20% at 8/255) | 10.0% [6–17%] | 21.7% [15–30%] | **41.7% [33–51%]: fails** |
| Same, after a crop and rescale | 3.3% | 5.0% | 32.5% [25–41%] |
| Universal pattern, real made to look AI | 0.0% | 0.8% | 0.8% |
| **Transfer from open detectors**, AI made to look real (gate ≤ 30%) | 25.0% [18–33%] | 39.2% [31–48%] | **55.8% [47–64%]: fails** |
| Transfer from open detectors, real made to look AI | 2.5% | 4.2% | 5.0% |
| Black box (score queries) | – | – | 23.3% [12–41%] |

On the same images at 8/255: v0.5.0 universal pattern 36.7% [29–46%], transfer 56.7%
[48–65%], black box 33.3%; v0.6.0 (round 5, equal weights) 50.0%, 65.8% and 43.3%. With
300 images the universal pattern's worst case is 38.3% [33–44%] for v0.5.0 and 41.7%
[36–47%] now (round 7 table).

**How visible the change is** (mean over attacked images; SSIM 1 = identical, above about
0.95 hard to see; LPIPS 0 = identical, about 0.1 and above usually visible):

| Budget | SSIM (PGD / universal / transfer) | LPIPS (PGD / universal / transfer) |
|---|---|---|
| 2/255 | 0.985 / 0.989 / 0.986 | 0.007 / 0.006 / 0.015 |
| 4/255 | 0.949 / 0.957 / 0.950 | 0.032 / 0.033 / 0.059 |
| 8/255 | 0.843 / 0.861 / 0.845 | 0.100 / 0.109 / 0.171 |

So at budgets too small to see (2 to 4/255) anyone with the model files fools every check,
a single published pattern fools 10 to 22%, and tools built on other open detectors fool
25 to 39%.

## Replacing the model file

Follow these steps to re-export the model with `tools/convert_model.py` or replace
the bundled file with a different one.

1. Request access to the gated repo: visit
   https://huggingface.co/Dafilab/ai-image-detector while logged into a (free)
   Hugging Face account and click through to agree/request access. Then create a
   read-scoped token at https://huggingface.co/settings/tokens and run
   `huggingface-cli login` locally with it — a plain download otherwise fails with
   `401 GatedRepoError` (see the gated-repo note under "Status in this repository").
2. `pip install -r tools/requirements.txt`
3. `python tools/convert_model.py --output app/src/main/assets/models/ai-image-detector.onnx`
   — read that script's docstring first; it explains the verification steps you
   must do by hand (input/output names, label order) before trusting the export.
4. Run `python tools/evaluate.py --model app/src/main/assets/models/ai-image-detector.onnx --dataset <labeled dataset>`
   and sanity-check accuracy/precision/recall before shipping.
5. Rebuild the app. `SettingsScreen` and `AIImageClassifierProvider` will
   automatically detect the bundled file — no other code change is required.
6. Never commit a model file you have not personally verified the license and
   provenance of.

## Never download a model at runtime

Per the project's engineering rules, `ModelAssets` only ever reads from the app's
own compiled assets (`app/src/main/assets/models/`). Nothing in this codebase
fetches a model from the network at install- or run-time — a model change is a
build-time decision made by a maintainer who has read this document, not something
that happens silently on a user's device.
