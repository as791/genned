<p align="center">
  <img src="site/assets/brand/icon-rounded-192.png" width="96" alt="Genned logo">
</p>

<h1 align="center">Genned</h1>

<p align="center">
  <b>Is it real? Check before you share.</b><br>
  A free, open-source Android app that tells you whether a photo or video is likely
  AI-generated, in plain words, entirely on your phone.
</p>

<p align="center">
  <a href="https://github.com/as791/genned/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/as791/genned?label=release"></a>
  <a href="https://github.com/as791/genned/actions/workflows/android-ci.yml"><img alt="Android CI" src="https://github.com/as791/genned/actions/workflows/android-ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Android 8.0+" src="https://img.shields.io/badge/Android-8.0%2B-3DDC84">
  <img alt="No internet permission" src="https://img.shields.io/badge/internet%20permission-none-success">
</p>

<p align="center">
  <a href="https://as791.github.io/genned/">Website</a> ·
  <a href="https://github.com/as791/genned/releases/latest">Download</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#accuracy">Accuracy</a> ·
  <a href="#responsible-ai">Responsible AI</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="PRIVACY.md">Privacy</a>
</p>

<p align="center">
  <img src="store-listing/raw/03_result_likely_ai.jpg" width="200" alt="Result: Likely AI-generated">
  <img src="store-listing/raw/03b_result_uncertain_high_score.jpg" width="200" alt="Result: Uncertain, with the reason">
  <img src="store-listing/raw/06_result_verified.jpg" width="200" alt="Result: verified Content Credentials">
  <img src="store-listing/raw/10_overlay_setup.jpg" width="200" alt="Instagram and WhatsApp bubble setup">
</p>

> **Genned gives an estimate, not proof.** AI-content detection makes mistakes in both
> directions. Genned says "Uncertain" when it can't tell, and the
> [accuracy section](#accuracy) lists what it still gets wrong.

## Why

AI images and videos now look real enough to fool almost anyone: forwarded "news" photos
in family groups, flawless faces on Instagram and dating apps that belong to no one, viral
Reels of things that never happened. Genned gives you a second opinion before you believe,
forward or reply, without sending your photos anywhere.

## Features

- **Plain answers.** *Likely AI-generated*, *Uncertain* (with the reason), or
  *Likely not AI-generated*, plus every check behind it. Never "real" or "fake".
- **Works from any app.** Share a photo, screenshot or video (Reels, Shorts, up to
  3 minutes) from WhatsApp, Instagram, your gallery or any app with a Share button.
- **Instagram and WhatsApp bubble.** An optional floating bubble: tap it while you
  scroll to check what's on screen, without leaving the app.
- **Verified Content Credentials.** Signed C2PA records from cameras, editors and AI tools
  such as ChatGPT are verified on the phone against the official trust lists.
- **Private by design.** Every check runs on the device. The app has **no internet
  permission**, no account, no ads and no analytics.
- **Open and measured.** Every model change is benchmarked on held-out data in CI, and the
  numbers are published.

## Download

Genned isn't on Google Play yet. Get it from
[GitHub Releases](https://github.com/as791/genned/releases/latest) (Android 8.0 or newer):

1. On your phone, download `genned-<version>-arm64-v8a.apk` (nearly every phone from the
   last several years), or `genned-<version>.apk`, which is larger but works on every phone.
2. Open it, allow installs from your browser or Files app when Android asks, and tap
   Install.

Every release is signed with the same key and lists each APK's SHA-256. The app can't
check for updates (no internet), so watch the repository's releases and install a newer
APK over the old one; your history is kept.

## How it works

You share a photo or video into Genned, and several independent checks run on the phone.
Each one reports a score, or says honestly that it couldn't run; nothing is ever faked.

| Check | What it looks at |
|---|---|
| **AI detectors** | Two image models, EfficientNet-B4 and Community Forensics ViT-S, run with ONNX Runtime and combined into one calibrated score. Videos are checked on sampled frames. |
| **Content Credentials (C2PA)** | Signed records of how the file was made. A trusted "made with generative AI" or "captured with a camera" record decides the result outright. |
| **Generator metadata** | Tags that AI tools leave in EXIF or PNG chunks (Stable Diffusion parameters, Midjourney or DALL·E software strings). A match counts as evidence; no match proves nothing. |
| **Camera metadata** | Make, model and exposure fields: weak evidence for a real photo, because sharing apps strip them. |

The answer bands are set from benchmark data: *Likely AI-generated* at 90% or more,
*Likely not AI-generated* below 15%, and *Uncertain* in between, because that's where
detectors are wrong too often. Details are in
[`internal-docs/ARCHITECTURE.md`](internal-docs/ARCHITECTURE.md) and
[`internal-docs/MODEL.md`](internal-docs/MODEL.md).

## Accuracy

Measured on held-out test images the models never trained on (300 per class), with the
previous models re-run on the same images. Full results:
[evaluation scorecard](internal-docs/MODEL.md#evaluation-scorecard-round-5-photo-model-with-round-7-weighting-november-2026),
[accuracy round 5](internal-docs/MODEL.md#accuracy-round-5-young-peoples-photos-partial-ai-edits-more-generators)
and [rounds 6 and 7](internal-docs/MODEL.md#accuracy-rounds-6-and-7-the-attack-figure).

**What changed in rounds 5 and 7** (round 5 retrained the photo model; round 7 gives the
harder-to-fool of the two photo models a 60% share of the score; video is unchanged; 95%
intervals in brackets). Both shipped in v0.6.0.

| Test | v0.5.0 and v0.5.1 | v0.6.0 |
|---|---|---|
| Real photos of children aged 3–9 (FairFace) wrongly shown "Likely AI-generated" | 4.6% [2.3–9.3%] | 1.3% [0.4–4.7%] |
| Real photos of ages 10–19 (UTKFace, an independent set) wrongly shown "Likely AI-generated" | 7.0% [3.4–13.7%] | 1.0% [0.2–5.4%] |
| All real faces (FairFace) wrongly shown "Likely AI-generated" | 0.9% | 0.3% |
| AI faces (StyleGAN) shown "Likely not AI-generated" after a social-media re-save | 22% | 24% |
| AI images disguised as real by a universal adversarial pattern (300 images) | 38% [33–44%] | 42% [36–47%] |

**Main tests, v0.6.0:**

| Test | Result |
|---|---|
| Newer AI generators (OpenFake): AUC | 0.952 [0.934–0.968] (v0.5.0: 0.953) |
| Newer AI generators: AI caught at 5% false alarms | 83% |
| Real phone photos wrongly shown "Likely AI-generated" | 0.7% (1.3% after a social-media re-save) |
| Real phone photos shown "Uncertain" | 34% |
| Community Forensics-Eval, an outside test set with thousands of generators: AUC | 0.864 [0.817–0.906] (v0.5.0: 0.868) |
| Same set: real images wrongly shown "Likely AI-generated" | 1.3% [0.3–2.7%] |
| Real faces, by ethnicity and gender: wrongly shown "Likely AI-generated" | 0–1.1% in every group |
| Real photos with part of the picture edited by AI: shown "Likely not AI-generated" | 60% [54–66%] |
| Content Credentials: agreement with the C2PA reference tool on its 51 test files | 49 agree, 2 differ for known reasons |

A second set of real phone photos (Unsplash Lite): 0.7% wrongly shown "Likely
AI-generated", 32% "Uncertain".

**Known limitations**

- **AI edits of part of a real photo are usually missed.** More than half of real photos
  with an AI-inpainted object come out "Likely not AI-generated". The models judge the
  whole picture, and a small edited area barely changes it. Training on inpainted photos
  in round 5 did not fix this.
- **Photos of young children** were wrongly called AI more often than photos of adults
  (about 5–8% in v0.5.0). Round 5 brought this down to about 1%, still a little above
  adults (0.3%). No ethnicity or gender group is affected this way.
- **AI faces re-saved by a social-media app** are often missed: 24% of StyleGAN faces come
  out "Likely not AI-generated" (22% in v0.5.0).
- Pictures from the newest closed AI tools are the hardest case, and often come out
  "Uncertain". On an outside test set with thousands of generators the app is clearly
  weaker than on its own test sets (AUC 0.864 against 0.88–1.00).
- Everyday edits (grain, sharpening, screenshots of screenshots) can hide AI: up to 10% of
  edited AI images from our own test sets still come out "Likely not AI-generated", and
  up to 18% on the outside set.
- Video is checked frame by frame, with no motion or audio analysis. On two video
  benchmarks the app catches 82% and 30% of AI videos at a 5% false-alarm rate; modern
  talking-head fakes remain hard.
- It is not robust to deliberate attacks: a universal adversarial pattern still disguises
  about 4 in 10 AI images (see below). Someone with the model files can make it say anything (see
  [Responsible AI](#responsible-ai)).

## Responsible AI

A tool that judges what's real has to earn trust itself.

**Governance**

- **Provenance standards:** Content Credentials (C2PA) are verified on the phone against
  the official C2PA and Content Authenticity Initiative trust lists. Unknown or broken
  signatures are shown but never counted.
- **Every model change is measured:** new models ship only after held-out benchmarks, and
  the results, model card and decision history are published in
  [`internal-docs/MODEL.md`](internal-docs/MODEL.md).
- **Clean training data:** the retrained models use images from open-weights generators
  only, and the licence of every model and dataset is checked.
- **Honest outputs:** calibrated scores, "Uncertain" instead of false confidence, never
  "real" or "fake", and a check that can't run says so instead of guessing.
- **Private by design:** no internet permission, no data collected, open source.

**Adversarial testing**

Every model release is attacked in CI (the `Adversarial eval` workflow): universal
adversarial patterns, transfer attacks from public detectors, black-box query attacks and
white-box attacks, each also re-saved to hide the traces. The v0.5.0 models were trained
against universal patterns and everyday edits.

| Attack (share of AI images disguised as real; lower is better) | Before | v0.5.0 | v0.6.0 |
|---|---|---|---|
| Universal adversarial pattern | 65% | 37% [29–46%] | 42% [33–51%] |
| Transfer from public detectors | 88% | 57% [48–65%] | 56% [47–64%] |
| Black-box queries | 70% | 33% [19–51%] | 23% [12–41%] |
| White box (attacker has the models) | 100% | 100% | 100% |

All at the same strength (8/255). "Before" used 60 images per attack. v0.5.0 and v0.6.0 used
120 images on the same images, with 95% intervals; a single universal-pattern fit can also
move by about 5 points from run to run
([parity note](internal-docs/MODEL.md#accuracy-rounds-6-and-7-the-attack-figure)). Round 5's retrained photo
model alone made the universal pattern more effective (50%); round 7 gave the
harder-to-fool model more weight, which brought it back near v0.5.0's level (with 300
images: 42% [36–47%] against 38% [33–44%]). At strengths too small to see (2 to 4/255),
the universal pattern fools 10 to 22%, as detailed in the
[scorecard](internal-docs/MODEL.md#deliberate-attacks). Defences that didn't hold up
against adaptive attackers, such as an input-consistency check, were not shipped.
Genned is not robust to someone who has the model files and sets out to fool it.

## Building from source

Requirements: JDK 17 and the Android SDK with platform 36 (Android Studio installs both).

```bash
git clone https://github.com/as791/genned.git
cd genned
./gradlew assembleDebug                    # build a debug APK
./gradlew installDebug                     # install it on a connected phone or emulator
./gradlew testDebugUnitTest :domain:test   # unit and screenshot tests
```

The models ship in the repository (`app/src/main/assets/models/`, about 157 MB) and are
bundled at build time; the app never downloads anything. The Python tooling for
benchmarks and training is in `tools/` (`pip install -r tools/requirements.txt`).

## Project layout

| Path | What's there |
|---|---|
| `app/` | The Android app (Kotlin, Jetpack Compose): screens, detectors, the share target and the bubble |
| `domain/` | Pure-Kotlin core: evidence model and the engine that combines signals into a result |
| `tools/` | Python: benchmarks, calibration, model export and training (`tools/tests/` has its tests) |
| `notebooks/` | Training notebooks for GPU runs |
| `.github/workflows/` | CI: build and test, benchmarks, training, releases, the website |
| `site/` | The website at [as791.github.io/genned](https://as791.github.io/genned/) |
| `internal-docs/` | Architecture, model card and benchmark history, privacy design, roadmap, releasing |
| `release-notes/` | User-facing notes for each release |
| `store-listing/` | Screenshots, featured images and text for app stores |

## Contributing

Contributions are very welcome, especially from people working on Android, computer
vision or content provenance. Start with [CONTRIBUTING.md](CONTRIBUTING.md), then pick an
issue labelled
[`good first issue`](https://github.com/as791/genned/labels/good%20first%20issue) or
[`help wanted`](https://github.com/as791/genned/labels/help%20wanted).

Areas where help matters most:

- **Detection accuracy:** better on-device models, especially for the newest generators
  and edited images ([#16](https://github.com/as791/genned/issues/16)).
- **Video:** motion-aware or video-trained detectors small enough for a phone.
- **Android:** accessibility, translations (all text is in string resources), testing on
  more devices.
- **Store release:** the checklist in [#1](https://github.com/as791/genned/issues/1).

Three rules matter for every change: images never leave the device, results are never
faked, and changes to detection come with benchmark numbers, not anecdotes.

## Community

- **Questions and ideas:** [open an issue](https://github.com/as791/genned/issues/new/choose).
- **Wrong result?** Use the "Wrong result" issue template.
- **Security problems:** report them privately; see [SECURITY.md](SECURITY.md).
- Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## License and credits

Genned is licensed under the [Apache License 2.0](LICENSE).

- Models: [`Dafilab/ai-image-detector`](https://huggingface.co/Dafilab/ai-image-detector)
  (Apache-2.0) and Community Forensics ViT-S 224
  ([`OwensLab/commfor-model-224`](https://huggingface.co/OwensLab/commfor-model-224), MIT;
  Park & Owens, CVPR 2025), each bundled as published (for video) and as a copy retrained
  by this project for photos.
- Training data for the retrained copies: OpenFake (`ComplexDataLab/OpenFake`,
  CC-BY-SA-4.0, open-weights generators only), the Defactify dataset, and real phone photos
  from LAION-Mobile (`sumathiselvan/LAION-Mobile-streaming`). The round 5 photo model also
  learned from:
  - the Community Forensics training set (`OwensLab/CommunityForensics`, CC-BY-4.0; Park
    & Owens, CVPR 2025);
  - FairFace real faces, train split (`HuggingFaceM4/FairFace`, CC-BY-4.0; Kärkkäinen &
    Joo, 2021);
  - phone photos partly repainted by Stable Diffusion 1.5 inpainting and Kandinsky 2.2,
    which this project generated itself.
- Libraries: ONNX Runtime Mobile (MIT); `contentauth/c2pa-android` with the C2PA Rust SDK
  (MIT/Apache-2.0); Kotlin, Jetpack Compose and AndroidX (Apache-2.0); JNA and OkHttp
  (Apache-2.0).
- Trust lists: the C2PA Trust List (CC-BY-4.0) and the Content Authenticity Initiative
  interim trust list.

The full list, with licence texts, is in the app under Settings → Open-source licenses.
