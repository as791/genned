# iOS feasibility

_Research only: nothing here is built. Written 9 December 2026; every Apple, GitHub or
library fact was checked on that date against the source cited (list at the end). Effort
figures are **estimates**, and they are labelled as estimates._

## Summary

An iOS version of Genned is feasible and can keep the three project rules: checks run on
the phone, models are bundled at build time, and results are never faked. Photos, video,
history, the result card and Content Credentials all have direct iOS equivalents. The two
real differences are:

- **The bubble can't be ported.** iOS doesn't let an app draw over other apps. The
  closest honest replacement is a "Check with Genned" Shortcuts action that the user binds
  to Back Tap or the Action button, plus the normal screenshot → Share flow.
- **The privacy guarantee changes shape.** iOS has no internet permission to leave out, so
  "it cannot send anything" becomes "it contains no networking code", checked in CI
  against the built binary. Users can check it themselves with iOS's App Privacy Report.

The models convert to Core ML: all four (the photo pair and the video pair) converted on
Linux in this research, 157.5 MB in total in fp16. Running and comparing them against `tools/evaluate.py` needs a
Mac, so that is the first step of M1. The main technical risk is memory. A Share
Extension is reported to be limited to about 120 MB, and Android peaks at about 411 MB for
a photo check (emulator). So plan for the extension to hand the file to the main app, and
treat checking inside the extension as an experiment to measure.

Recommended approach: a native Swift/SwiftUI app with **Kotlin Multiplatform for
`domain/` only**. Estimated effort: about **15–24 person-weeks** for one developer who
knows iOS, across five milestones. The owner needs a Mac, a $99/year Apple Developer
account and at least two test iPhones.

## Feature parity

| Android feature | iOS approach | What changes for the user |
|---|---|---|
| Share sheet target (`ACTION_SEND` / `SEND_MULTIPLE`, image or video) | Share Extension that saves the file to an App Group container. The main app runs the check. | One more tap: the extension says "Saved, open Genned to see the result" (see "Running the models", hand-off). |
| Photo picker (no storage permission) | `PHPickerViewController` / SwiftUI `PhotosPicker`. Runs out of process, needs no photo-library permission [S23]. | None. |
| Bubble over Instagram / WhatsApp (MediaProjection, one frame per tap) | **Not possible as is.** Replacement: an App Intent "Check with Genned" that takes an image, plus a ready-made Shortcut (Take Screenshot → Check with Genned) that the user can bind to Back Tap or the Action button [S25–S27]. | No floating bubble. The user double-taps the back of the phone (or presses the Action button) to check the screen. Genned opens with the result instead of showing it over the other app. |
| Video (Reels, Shorts; 5 evenly spaced frames; up to 3 min) | `AVAssetImageGenerator` with zero time tolerance for exact frames [S24], the same 5 fractions. | None. Possibly slower frame extraction (see video). |
| Two-model ensemble, ONNX Runtime | Core ML (converted models) or ONNX Runtime with the Core ML execution provider. See "Running the models". | None if parity holds. |
| Content Credentials (c2pa-android) | `contentauth/c2pa-swift` (formerly c2pa-ios) [S7] with the same bundled trust lists. | None if conformance holds. |
| EXIF and generator metadata | ImageIO (`CGImageSourceCopyPropertiesAtIndex`) for EXIF; port `PngChunkReader` for PNG text chunks. | None. |
| Screenshot detection and crop (`ScreenshotCrop`) | Same logic, with the screen size from `UIScreen`. Check on iOS which file name, if any, the share sheet and picker provide; the size check works without it. | Possibly a little less accurate if no file name is available. |
| History (Room, ≤256 px thumbnails, no backup) | SwiftData or SQLite in the app container. Exclude it from iCloud backup (`isExcludedFromBackup`). | None. |
| "Share result" card (score and reasons, never the image) | Render the card with SwiftUI `ImageRenderer` and share it with `ShareLink` / `UIActivityViewController`. | None. |
| Text, translations | String catalogs. The texts in `EvidenceTexts` and the Android `strings.xml` carry over. | None. |

### The bubble: alternatives compared

| Option | How it works | Verdict |
|---|---|---|
| ReplayKit broadcast upload extension | The user starts a system-wide screen broadcast (via `RPSystemBroadcastPickerView` or Control Center) [S31]. An extension then receives **every** frame until the user stops it. | **Reject.** It streams the whole screen continuously, which breaks Genned's "one frame, only when you tap" rule. The extension is reported to be capped at about 50 MB [S2], far below what the models need, and there is no tap target over the other app. |
| App Intent + Shortcut + Back Tap / Action button | An App Intent with an `IntentFile` image parameter [S25]; a shared Shortcut "Take Screenshot → Check with Genned". Back Tap runs a shortcut on a double or triple tap (iPhone 8 or later) [S26]; the Action button can run one (iPhone 15 Pro or later) [S27]. | **Recommended.** One gesture, one frame, user-initiated, no permissions. Developers report that wiring an image from a previous Shortcuts step needs care (`supportedTypeIdentifiers`, connect to the previous result) [S25], so it must be tested early. |
| Screenshot, then Share to Genned | The user takes a screenshot, taps the thumbnail and shares it to the Share Extension. | **Ship as well.** Needs nothing new, and it's the fallback when Shortcuts isn't set up. |
| Photo picker | The user saves or screenshots the post, then picks it in Genned. | Already covered. |

## Running the models on iOS

### ONNX Runtime with the Core ML provider, or Core ML directly

| | ONNX Runtime (iOS package, Core ML execution provider) | Core ML (convert with coremltools) |
|---|---|---|
| Models | Ship the same `.onnx` files. | Ship `.mlpackage` files, converted at build time. |
| Hardware | The Core ML provider can target CPU, GPU and Neural Engine (`MLComputeUnits`: `CPUOnly`, `CPUAndGPU`, `CPUAndNeuralEngine`, `ALL`). The default model type is NeuralNetwork; MLProgram is an option. Operators it can't handle run on ORT's CPU kernels [S12]. | Core ML picks CPU, GPU or Neural Engine per layer. Xcode's performance report shows where each layer runs, on a connected device [S14]. |
| App size | Adds the runtime: about 48 MB static library for the full package and 22 MB for the mobile package in ORT 1.11 (old figures) [S12]. A custom build cuts it down but needs the ORT model format. | No extra runtime: Core ML is part of iOS. |
| Parity with Android | Same files and runtime family as Android and `tools/evaluate.py`, so parity is easier. | A new conversion, so parity must be proven per model and per precision. |
| Conversion risk | None. | Low, measured: see the spike below. coremltools no longer imports ONNX directly (deprecated since coremltools 6 [S13]), so the path is ONNX → PyTorch (onnx2torch) → Core ML. |

**Recommendation: Core ML, converted in CI from the same `.onnx` files.** It avoids a
40–50 MB runtime on top of about 160 MB of models, uses the Neural Engine natively, and
the spike shows the conversion works. Keep ONNX Runtime with the Core ML provider as the
fallback if fp16 parity fails and fp32 Core ML is too slow.

### Spike: conversion on Linux (measured)

Done in this research on a Linux container with coremltools 9.0, onnx2torch 1.5.15,
torch 2.15.0 and onnxruntime 1.32.0. Steps:

1. The shipped files store weights as fp16 and cast them to fp32 at load, which onnx2torch
   can't read. Folding each `fp16 initializer → Cast(float)` pair into an fp32 initializer
   (what ONNX Runtime does at load) fixes that: 74 casts in each Community Forensics file, 180 in
   each EfficientNet-B4 file.
2. onnx2torch converted the folded graphs. On 8 synthetic inputs (noise, a gradient, a
   checkerboard, clipped Gaussian; 6 distinct, since two patterns repeat), the PyTorch
   outputs matched onnxruntime on the **original shipped file** to a maximum logit
   difference of **2.1e-5** (`commfor-224`), **3.6e-6** (`ai-image-detector`), **2.0e-5**
   (`commfor-224-video`) and **2.3e-5** (`ai-image-detector-video`).
3. `coremltools.convert(..., convert_to="mlprogram", minimum_deployment_target=iOS16)`
   saved both models in fp32 and fp16 in 2–4 s each.

| Model | Shipped `.onnx` (fp16 weights) | Core ML fp32 `.mlpackage` | Core ML fp16 `.mlpackage` |
|---|---|---|---|
| `commfor-224.onnx` | 43,539,685 B | 86,780,898 B | 43,462,516 B |
| `ai-image-detector.onnx` | 35,210,033 B | 70,246,675 B | 35,288,720 B |
| `commfor-224-video.onnx` | 43,539,685 B | 86,780,898 B | 43,462,516 B |
| `ai-image-detector-video.onnx` | 35,210,033 B | 70,246,675 B | 35,288,720 B |
| **All four** | 157,499,436 B | 314,055,146 B | 157,502,472 B |

Not measured, because Core ML prediction needs macOS ("Model prediction is only supported
on macOS", from coremltools; also documented [S13]): Core ML's own outputs, fp16 against
fp32 accuracy, speed and memory. coremltools also warned that torch 2.15 is newer than the
last version it was tested with (2.7); pin torch 2.7 in the real pipeline. Each video file
converts to the same size as its photo counterpart, as expected for the same
architecture with different weights. **First step of M0:** repeat this on a Mac, run `predict()`, and
compare with onnxruntime.

### Size: fp32 or fp16

- **fp16** keeps the download about where Android is: the four Core ML models measure 157.5 MB,
  the same as the APK assets. fp32 would double it to 314.1 MB (measured above).
- Android stores fp16 but **computes in fp32**. Core ML in fp16 also computes in fp16,
  which the Neural Engine needs. That can move logits, so fp16 has to pass the parity test
  below. If it fails, the options are fp32 weights (larger download, GPU/CPU only) or
  mixed precision (fp32 for sensitive layers; coremltools supports a per-op precision
  choice).
- The App Store flags builds whose download for any device is over 200 MB [S4]. Users with
  the default setting are asked before downloading an app over 200 MB on cellular [S4].
  The fp16 build should come in under that, but only just: measure the real download
  size in App Store Connect from the first TestFlight build. The installed-size limit is
  4 GB [S5], which isn't a concern.
- **Don't** use On-Demand Resources or Background Assets / Apple-hosted asset packs to
  shrink the download [S6]. They download content after install, which breaks the "never
  download a model at runtime" rule (MODEL.md "Never download a model at runtime"), even
  though Apple hosts the files.

### Memory: can the Share Extension run the models?

- Share Extensions are commonly reported to be limited to about **120 MB**, enforced from
  iOS 17 [S1]. Apple doesn't publish the number. Each extension point sets its own limit,
  and the "Increased Memory Limit" entitlement doesn't raise it [S1, S29].
- The photo pair alone holds ≈ 157 MB of weights in fp32, or ≈ 79 MB in fp16 (from the
  sizes above). Android peaks at 411 MB for a photo check and 875 MB for a video check
  (emulator; MODEL.md "Cost on a device").
- **So video can't run in the extension, and photos probably can't either.** Whether an
  fp16 Core ML photo check fits under 120 MB with a safe margin is unknown; Core ML may
  keep some memory outside the process. Measure it on the oldest supported iPhone in M1.

**Hand-off design (the plan of record):**
1. The extension copies the shared file's original bytes into the App Group container
   (keeping EXIF and C2PA intact) and shows "Saved for checking. Open Genned to see the
   result."
2. The main app picks up pending files when it comes to the foreground, runs the check and
   deletes the copy, exactly like `AnalyzingViewModel.cleanUp` on Android.
3. Apple's extension guide lets only a Today widget ask the system to open its containing
   app [S3]. Calling the app's URL scheme from a Share Extension through the responder
   chain is a known workaround, but Apple doesn't support it [S3], and it could fail
   review or break in an iOS update. **Don't rely on it.**
4. If the M1 measurement shows an fp16 photo check fits comfortably, run photo checks
   inside the extension and show the result there; keep video on the hand-off.

The main app can also declare the Increased Memory Limit entitlement for video [S29], but
it must still work without it, as Apple advises.

### Proving score parity with `tools/evaluate.py`

1. **Constants:** copy `APP_ENSEMBLE`, `APP_VIDEO_ENSEMBLE`, the fallback calibrations and
   `EvidenceWeights` exactly. With KMP (below), `EvidenceWeights` and the engine are
   shared. Add a test that reads `tools/evaluate.py` and fails if a Swift or Kotlin
   constant differs, like the existing mirror between `EnsembleConfig` and the Python.
2. **Preprocessing:** the squash view, the 380 centre crop and the Community Forensics
   256 → 224 crop with round-half-to-even offsets must match pixel for pixel. Android's
   `Bitmap.createScaledBitmap` (bilinear) and iOS's Core Graphics / vImage resampling
   differ. Export the exact preprocessed tensors from Python for a set of golden images
   and compare iOS's tensors with them first, before comparing model outputs.
3. **Golden images:** 50–100 public images, AI and real, from the existing evaluation sets
   whose licences allow redistribution in a test fixture (not UTKFace or other
   non-commercial sets in the repository). For each, `tools/evaluate.py` writes the
   primary logit gap, the Community Forensics logit and the final P(ai).
4. **Tolerance (proposed, to confirm with data):** final P(ai) within 0.01 absolute on
   every golden image, and **the same band** (Likely AI / Uncertain / Likely not) on all of
   them except images within 0.01 of a cut-off. Measure the fp16 drift first; if it is
   larger than that, use fp32 or mixed precision.
5. **Benchmarks:** run the existing benchmark on the iOS pipeline once (on a Mac, through
   Core ML on macOS, which runs the same `.mlpackage`) and check that the headline numbers
   in MODEL.md "Evaluation scorecard" don't move outside their intervals.

### Speed on recent iPhones

**Unknown.** No published benchmark covers these two models on an iPhone. The nearest
published figure is a different model: EfficientNetV2-S at 105 ms on an iPhone 17 Pro and
149 ms on an iPhone SE 3 through Core ML (third-party benchmark; compute units not stated)
[S15]. Measure Genned's models with Xcode's Core ML performance report on a device [S14]
in M1, and publish the numbers in MODEL.md like the Android ones.

## Content Credentials on iOS

- **Library:** `contentauth/c2pa-swift` ("C2PA SDK for Swift (iOS/macOS)"); the old
  `contentauth/c2pa-ios` URL now leads to it [S7]. It wraps the C2PA Rust SDK (c2pa-rs)
  through its C API, the same core as c2pa-android.
- **Maturity:** pre-1.0. Latest release v0.1.0 (12 November), with roughly monthly 0.0.x
  releases before it. Not marked experimental. Needs iOS 16 or later; development needs
  Xcode 26.4+ and Swift 6.3+ [S7].
- **Licence:** MIT and Apache-2.0, dual [S7]. Compatible with Genned's Apache-2.0.
- **Size:** not published; the release assets wouldn't load during this research. It
  ships as a prebuilt `C2PAC.xcframework` through Swift Package Manager [S7]. Measure the
  app-size increase in M3. On Android its native libraries are about 25 MB per CPU type
  (ARCHITECTURE.md), so expect something similar.
- **Trust lists and offline verification:** c2pa-rs takes settings with
  `verify.verify_trust`, `trust.trust_anchors` (PEM) and `verify.remote_manifest_fetch`
  [S8]. A Ruby binding's docs say remote fetching is **on by default** [S8], so Genned must
  turn it off explicitly. On Android, the missing internet permission would block a fetch
  anyway; on iOS nothing would. The c2pa-swift README doesn't show how to pass settings,
  so the first M3 task is to confirm that its API accepts them. Bundle the same three files
  from `app/src/main/assets/c2pa/` with the same SHA256SUMS.
- **Matching Android's verdicts:**
  1. Port `C2paManifestInterpreter` (pure Kotlin, 126 lines) into the shared KMP module,
     so both apps map a manifest report to a signal with the same code and tests.
  2. Run the same conformance set: `tools/c2pa_expected.py` output (`expected.json`, the
     51 C2PA SDK sample files) as an XCTest. Android gets 49 of 51 matching c2patool, with
     2 known differences (MODEL.md "Content Credentials"); iOS must match at least that, and
     the same 2 differences.
  3. Port the signed-fixture device test (`c2pa-device-test.yml`, throwaway test CA) to
     the iOS simulator.

## Code sharing

| | Kotlin Multiplatform for `domain/` | Full rewrite in Swift |
|---|---|---|
| What's shared | `EvidenceEngine`, `EvidenceWeights`, `EvidenceTexts`, the models in `domain/model`, and (moved in) `EnsembleConfig`'s math, `VideoSignalAggregator`, `C2paManifestInterpreter`, the band logic. About 400 lines today plus those. | Nothing; every constant and rule is maintained twice. |
| Risk of divergence | Low: one source, one test suite. | High: a cut-off changed on Android but not iOS silently gives different answers. Needs a cross-language test against `tools/evaluate.py`. |
| Tooling cost | Gradle builds an XCFramework on a Mac. Kotlin/Native adds roughly a few MB of binary (to measure). Swift sees Objective-C-style headers; the newer Swift export is still Alpha in the official docs, with stability targeted for 2026 [S30]. KMP itself has been stable since November 2023 [S30]. | None. |
| Contributors | iOS contributors must touch Kotlin for engine changes. | Swift only. |

**Recommendation: KMP for `domain/` plus the pure-Kotlin pieces above; everything else
native Swift/SwiftUI.** The engine and its numbers are the part that must never differ
between platforms, and the code is small, pure and already Android-free by design
(ARCHITECTURE.md "Modules"). UI, image decoding, Core ML, C2PA, storage and the extension
are platform code either way. Don't use Compose Multiplatform for the UI: the share
extension, App Intents and accessibility are easier in SwiftUI, and the Android UI stays
untouched.

**Carries over unchanged:** the model files (converted at build time; never retrained for
iOS), every constant, `tools/` (benchmarks, calibration, `c2pa_expected.py`), the
benchmark workflows and MODEL.md history, the trust lists, the website (add an App Store
link once live), the store-listing text (shortened for Apple's fields) and the brand
assets. **Needs new versions:** screenshots (iPhone sizes), the privacy policy section on
permissions, and the release notes' install instructions.

## Privacy

iOS has no permission for internet access that an app can leave out, so the Android
guarantee ("no INTERNET permission, CI checks the APK") has to be rebuilt from other
evidence:

1. **No networking code or SDKs.** No analytics, crash reporting, ads or remote config.
   The only third-party code is c2pa-swift (and ONNX Runtime only if it's used). Set
   c2pa's `remote_manifest_fetch` to false.
2. **A CI check on the built binary.** After the Release build, scan the app and extension
   executables and every embedded framework (`nm -u`, `otool -L`) and fail on imports of
   networking APIs: `NSURLSession` / `URLSession`, `Network.framework` (`nw_*`),
   `CFNetwork` request APIs, `WKWebView`, and the BSD calls `socket`, `connect`,
   `getaddrinfo`. Foundation itself links CFNetwork, so the check has to look at the
   symbols Genned's own code and bundled libraries import, not just the linked
   frameworks. Start from a list of what c2pa-swift imports today; if its Rust core links
   an HTTP client for remote manifests, either build it without that feature or record
   the exception and prove it's unreachable with fetching off.
3. **The App Privacy label: "Data Not Collected".** Apple defines "collect" as
   transmitting data off the device so the developer or partners can access it beyond
   serving the request in real time; data processed only on the device isn't collected
   [S18]. That matches Genned.
4. **No tracking, so no App Tracking Transparency prompt.** ATT is for tracking users
   across other companies' apps and websites [S20]; Genned does none.
5. **Privacy manifest (`PrivacyInfo.xcprivacy`)** for the app and the extension:
   `NSPrivacyTracking` false, no tracking domains, no collected data types, and the
   required-reason APIs actually used. Likely: UserDefaults (`CA92.1`, the app's own
   settings) and file timestamps (`C617.1`, for the sweep of working copies older than
   15 minutes) [S19]. Apple's own reference page returned 404 during this research, so
   check the codes in Xcode's privacy report before submitting.
6. **What users can check themselves:** iOS's App Privacy Report lists the domains each
   app contacted in the last 7 days [S28]. Genned should never appear with any domain.
   The website can tell people how to check.

**Changes to `PRIVACY.md`** (keep `internal-docs/PRIVACY.md` in sync):
- Scope: the Android app and the iOS app, each where it is distributed.
- "In short": Android keeps "no internet permission"; iOS says "contains no networking
  code; checked on every build" and points to App Privacy Report.
- "What happens to an image": the iOS share and picker flow, and the App Group hand-off
  copy, which is deleted after the check.
- "What stays on your phone": history excluded from iCloud backup.
- "Screen overlay": Android only. Add a section on the Shortcuts action: it runs only when
  the user triggers it, and checks one screenshot that is deleted afterwards.
- "Permissions": the iOS app asks for none. (The photo picker needs no permission; App
  Intents and Shortcuts need none.)
- "Changes": replace "would need the internet permission" with a platform-neutral promise:
  any version that sends data off the phone would be announced in this policy and the
  release notes first, and its App Privacy label would change.

## App Store

- **Apple Developer Program:** 99 USD per membership year (local prices vary). An
  individual needs an Apple Account with two-factor authentication and must be of legal
  age; the legal name is shown as the seller. An organization needs a D-U-N-S number
  [S16]. Xcode can install the app on the owner's own devices without membership, but
  TestFlight and the App Store need it [S16].
- **Review guidelines** (page last updated 16 October 2026 [S17]):
  - **2.3 / 2.3.1, accurate metadata:** the listing must match the app; misleading
    marketing is grounds for removal, and Apple names "virus and malware scanners" as an
    example. An AI detector is in a similar position. Keep the README's wording: "an
    estimate, not proof", the published accuracy, never "real" or "fake". There is no
    rule specific to AI detection [S17].
  - **1.1.6:** "False information and features" [S17]. The "Uncertain" band and the
    published benchmarks are the answer to it.
  - **2.5.2:** apps must be self-contained and must not download code that changes
    their features [S17]. Bundled models comply.
  - **4.2, minimum functionality:** a real app with its own checks, history and guide is
    well beyond this [S17].
  - **4.4, extensions:** they should include some functionality (help, settings) where
    possible, and no marketing, ads or in-app purchases [S17]. The Share Extension saves
    and explains; it does no marketing.
  - **5.1.1:** a privacy-policy link in App Store Connect and inside the app [S17]. The
    existing `privacy.html` serves.
  - **5.1.2:** no personal data used or shared without permission [S17]. Nothing is.
  - **Privacy manifest** with required-reason APIs: see Privacy [S19].
- **Size:** see "Size: fp32 or fp16". Stay under 200 MB download; don't use On-Demand
  Resources or Background Assets for models.
- **Age rating:** Apple's ratings are now 4+, 9+, 13+, 16+ and 18+, with new questions
  on in-app controls, capabilities, medical topics and violence [S22]. Genned has no
  user-generated content, no web browsing and no chat, so expect the lowest rating. The
  Android listing excludes under-13s from its target audience; on iOS, the rating is
  about content, not who the app is for. Answer the questionnaire honestly and decide
  whether to set a higher minimum age by choice.
- **TestFlight:** up to 10,000 external testers per app. The first build of a version
  added to an external group goes through TestFlight App Review; later builds may not
  need a full review [S21]. A beta description and review notes are required [S21].
  Unlike Play, there is no 12-tester, 14-day rule (not mentioned in Apple's TestFlight
  docs).
- **Review notes:** explain that analysis is on-device, that there's no account, and how
  to test the Share Extension and the Shortcuts action, with sample images.

## Build and CI

- **Runners:** GitHub's standard hosted runners, including macOS, are free and unlimited
  for public repositories; larger runners are always charged [S9]. A free account can run
  up to 5 macOS jobs at once [S9]. For private repositories, macOS minutes count 10× against
  the included minutes [S9]; one secondary source gives 0.062 USD per macOS minute against
  0.006 USD for Linux as of September 2026 [S9] (GitHub's own pricing page couldn't be
  fetched from this environment). Genned is public, so standard macOS runners cost
  nothing.
- **Xcode:** the `macos-26` image is generally available (February 2026). Its default is
  Xcode 26.6 since July 2026, with Xcode 27 in public preview [S10]. Pin the Xcode version
  in the workflow.
- **Signing in CI:** store the distribution certificate (`.p12`, base64) and its password
  and the provisioning profiles (app and extension) as repository secrets, import them into
  a temporary keychain during the job, as GitHub's guide shows [S11]. Use an App Store
  Connect API key (also a secret) to upload builds to TestFlight. Like the Android upload
  key, never commit any of them. Runs from forks get no secrets, so they build unsigned.
- **Tests on simulators:** unit tests (Swift and KMP), the parity test against
  `tools/evaluate.py` outputs, the C2PA conformance test and snapshot (screenshot) tests
  of the result screens, matching the Android screenshot tests. Simulator timings
  don't represent an iPhone's Neural Engine, so use them for parity, not speed.
- **On-device benchmark:** GitHub's hosted runners have no iPhones. Options: the owner
  runs a small benchmark target from Xcode on a real iPhone before each release and pastes
  the numbers into MODEL.md, or the project pays for a device cloud. Images used are the
  public benchmark images, and only timings and memory figures leave the device, so the
  rule "only numbers and weights leave the runners" holds.
- **Model conversion in CI:** a Linux job can convert ONNX → Core ML (shown in the
  spike); a macOS job then runs the parity test against the Python outputs. Only weights
  and numbers move between jobs.
- **What the owner must have:** a Mac able to run the current Xcode (Apple silicon
  recommended) for development, debugging and memory profiling; CI alone can't replace
  it. At least two iPhones: one old enough to be the slowest supported device (for the
  120 MB extension test and speed) and one recent (Neural Engine speed). An iPad is
  optional unless iPad is supported.

## Effort and plan

All numbers below are **estimates** for one developer experienced with iOS, working
full time, with the Android app as the reference. They are not measured.

| Milestone | Scope | Estimate (person-weeks) |
|---|---|---|
| M0. Setup | Developer account, Xcode project, KMP framework for `domain/`, CI on `macos-26`, signing secrets. **Conversion on a Mac: run the converted models with `predict()` against onnxruntime (the step the spike couldn't do), and decide fp16 or fp32.** | 1.5–2.5 |
| M1. Photos | Main app (home, analyzing, result, history, guide, settings, licences), photo picker, Share Extension with App Group hand-off, Core ML photo ensemble, EXIF and generator metadata, screenshot crop, result card, parity test and golden images, the extension memory measurement, privacy manifest, binary network check. | 6–9 |
| M2. Video | `AVAssetImageGenerator` sampling, the video model pair, video calibration, limits and error states, memory on old devices. | 2–3 |
| M3. Content Credentials | c2pa-swift with offline settings and bundled trust lists, interpreter in KMP, conformance test, signed-fixture test, size check. | 2.5–4 |
| M4. Screen checks | App Intent "Check with Genned", the shared Shortcut, Back Tap / Action button guide in the app, tests. | 1–2 |
| M5. Store | Screenshots, listing text, privacy label, age rating, TestFlight with external testers, review responses, on-device benchmark in MODEL.md. | 2–3.5 |
| **Total** | | **15–24** |

The ranges assume the hand-off design. If Core ML fp16 fails parity and ONNX Runtime has
to be used, add about 1–2 weeks (estimate) for the runtime, its size and a custom build.

### Risks

| Risk | Effect | Mitigation |
|---|---|---|
| fp16 Core ML moves scores across a band edge | Different answers on iOS than Android | Parity test with a band check (M0); fall back to fp32 or mixed precision, or ONNX Runtime. |
| Resampling differences (bilinear on Android vs iOS) | Small logit shifts, especially for the ViT (`AIImageClassifierProvider` notes that off-by-one pixels move its logit noticeably) | Compare preprocessed tensors with Python before model outputs; implement the resize explicitly (vImage or a small custom kernel) rather than relying on system defaults. |
| Share Extension memory (~120 MB, unpublished, may change) | Crashes when sharing | Hand-off design; never load models in the extension unless measured with margin on the oldest device. |
| Hand-off adds a tap; no supported way to open the app from the extension | Worse first impression than Android | Clear wording in the extension; the photo picker and the Shortcuts action as direct paths. |
| Download over 200 MB | Cellular prompt for users with the default setting | Ship fp16; measure the real download size from the first TestFlight build. Never move models to runtime downloads. |
| c2pa-swift is pre-1.0; settings API not documented in its README; its Rust core may contain HTTP code | Delays M3; the binary network check flags it | Confirm settings in the first M3 task; build without remote fetching if possible; document any exception. |
| Shortcuts image hand-off is fiddly (forum reports) | M4 slips or needs a different flow | Prototype the App Intent during M1; keep screenshot → Share as the default path. |
| App Review on detection claims (2.3.1, 1.1.6) | Rejection or delay | Conservative listing text, the published accuracy, "estimate, not proof" in the app and the listing. |
| Two apps to maintain on a single-maintainer project | Every model change and release costs twice | KMP for the engine; one model pipeline; the parity test in CI fails if a constant drifts. |

### What the owner must buy or provide

- Apple Developer Program: 99 USD per year [S16].
- A Mac that runs current Xcode (Apple silicon recommended).
- At least two iPhones (an older supported model and a recent one).
- Signing certificate, profiles and an App Store Connect API key, kept out of the
  repository like the Android upload key.
- Optional: a paid device cloud for on-device benchmarks in CI.
- Time from an iOS developer: the estimate above.

## Recommendation

Go ahead, but only after the Android Play release is done, as ROADMAP.md says ("iOS.
Only after the Android app ships"), and start with M0's Mac conversion check before
committing to the rest. Build a native SwiftUI app with Kotlin Multiplatform for
`domain/`, Core ML models converted at build time in fp16 (if they pass parity), a Share
Extension that hands files to the main app, and a Shortcuts action in place of the
bubble. Keep the privacy promise by having no networking code and checking the binary in
CI.

### Decisions for the owner

1. **Timing:** start iOS now, or after the Play release and Phase 1–2 work, as the
   roadmap says?
2. **Who builds it:** the owner, a contributor, or paid help? It's about 15–24
   person-weeks (estimate).
3. **Hardware and account:** buy or borrow a Mac and two test iPhones; enrol as an
   individual (name shown as seller) or as an organization (needs a D-U-N-S number).
4. **Code sharing:** KMP for `domain/` (recommended) or a full Swift rewrite.
5. **Runtime:** Core ML (recommended) or ONNX Runtime with the Core ML provider, decided
   by the M0 parity result.
6. **Precision:** accept fp16 if it passes the parity tolerance, or require fp32 at
   twice the download size.
7. **The bubble replacement:** accept the Shortcuts + Back Tap / Action button design and
   drop the bubble on iOS.
8. **Minimum iOS version:** iOS 16 or later is required by c2pa-swift [S7]; a higher
   minimum (e.g. iOS 17) simplifies SwiftUI and memory testing.
9. **iPad:** support it or iPhone only.
10. **Privacy wording:** approve the platform-neutral rewrite of PRIVACY.md's "Changes"
    section.
11. **Distribution:** App Store only, or also TestFlight public links for early users.

## Sources

All checked 9 December 2026. Forum posts and third-party pages are marked as such; they
report behaviour Apple doesn't document.

- **[S1]** Share Extension memory limit (~120 MB; reported, not official):
  React Native docs, [App extensions](https://reactnative.dev/docs/0.78/app-extensions);
  Apple Developer Forums, [Action Extension memory limit crashes](https://developer.apple.com/forums/thread/115259);
  Apple Developer Forums, [Increased Memory Limit for QL Preview Generator](https://developer.apple.com/forums/thread/779756) (each extension point sets its own limit);
  T. Johnsen, [Reduce share extension crashes](https://medium.com/@timonus/reduce-share-extension-crashes-from-your-app-with-this-one-weird-trick-6b86211bb175) (third party).
- **[S2]** Broadcast extension ~50 MB (reported): Apple Developer Forums,
  [Broadcast extension limit vs large frames on iPad](https://developer.apple.com/forums/thread/651367);
  Twilio, [ReplayKit example](https://github.com/twilio/video-quickstart-ios/blob/master/ReplayKitExample) ("limited to 50 MB (as of iOS 12.2)").
- **[S3]** Only a Today widget may open its containing app: Apple,
  [App Extension Programming Guide](https://developer.apple.com/library/archive/documentation/General/Conceptual/ExtensibilityPG/ExtensionOverview.html) (archived) and
  [`NSExtensionContext.open(_:completionHandler:)`](https://developer.apple.com/documentation/foundation/nsextensioncontext/open(_:completionhandler:));
  Apple Developer Forums, [responder chain from a Share Extension](https://developer.apple.com/forums/thread/848791).
- **[S4]** 200 MB download warning and cellular prompt: Apple,
  [View builds and metadata](https://developer.apple.com/help/app-store-connect/manage-builds/view-builds-and-metadata) (warning icon over 200 MB);
  Apple Developer Forums, [BackgroundAsset total size](https://developer.apple.com/forums/thread/815344) (alert threshold 200 MB);
  MacRumors, [Download large apps over cellular](https://www.macrumors.com/how-to/download-large-apps-over-cellular-iphone-ipad/) ("Ask If Over 200 MB" default).
- **[S5]** Apple, [Maximum build file sizes](https://developer.apple.com/help/app-store-connect/reference/maximum-build-file-sizes/) (4 GB uncompressed, iOS).
- **[S6]** Apple, [Overview of Apple-hosted asset packs](https://developer.apple.com/help/app-store-connect/manage-asset-packs/overview-of-apple-hosted-asset-packs);
  WWDC25, [Discover Apple-Hosted Background Assets](https://developer.apple.com/videos/play/wwdc2025/325).
- **[S7]** [contentauth/c2pa-swift](https://github.com/contentauth/c2pa-swift) (README and
  [releases](https://github.com/contentauth/c2pa-swift/releases); `github.com/contentauth/c2pa-ios` redirects there).
- **[S8]** c2pa-rs settings: docs.rs, [c2pa settings module](https://docs.rs/c2pa/latest/src/c2pa/settings/mod.rs.html);
  CAI, [settings schema](https://opensource.contentauthenticity.org/docs/manifest/json-ref/settings-schema);
  [ruby-c2pa `C2PA::Config`](https://www.rubydoc.info/gems/ruby-c2pa/C2PA/Config) (remote fetch defaults to true; third party).
- **[S9]** GitHub, [How use of GitHub Actions is measured](https://docs.github.com/en/billing/concepts/product-billing/github-actions);
  GitHub, [Actions runner pricing](https://docs.github.com/en/billing/reference/actions-runner-pricing) (couldn't be fetched here; figures via search);
  dev.to, [GitHub Actions macOS runner cost](https://dev.to/kalemi/github-actions-macos-runner-cost-4b8i) (third party, September 2026).
- **[S10]** GitHub changelog, [macOS 26 generally available](https://github.blog/changelog/2026-02-26-macos-26-is-now-generally-available-for-github-hosted-runners/);
  [Xcode 27 image in public preview](https://github.blog/changelog/2026-07-16-xcode-27-runner-image-now-in-public-preview);
  runner image release notes, [macos-26/20260729.0423](https://newreleases.io/project/github/actions/runner-images/release/macos-26%2F20260729.0423) (default Xcode 26.6).
- **[S11]** GitHub, [Sign Xcode applications](https://docs.github.com/en/actions/how-tos/deploy/deploy-to-third-party-platforms/sign-xcode-applications).
- **[S12]** ONNX Runtime, [CoreML execution provider](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html);
  [ORTCoreMLExecutionProviderOptions](https://onnxruntime.ai/docs/api/objectivec/Classes/ORTCoreMLExecutionProviderOptions.html);
  [Mobile tutorial](https://onnxruntime.ai/docs/tutorials/mobile) (package sizes, ORT 1.11);
  [Custom build](https://onnxruntime.ai/docs/build/custom.html).
- **[S13]** coremltools, [Model prediction](https://coremltools.readme.io/v6.3/docs/model-prediction) (macOS required);
  [Migration workflow](https://coremltools.readme.io/v6.3/docs/migrating-to-core-ml-tools-4-and-newer) (ONNX converter deprecated);
  [New features](https://apple.github.io/coremltools/docs-guides/source/new-features.html) (ML programs default to fp16).
- **[S14]** WWDC22, [Optimize your Core ML usage](https://developer.apple.com/videos/play/wwdc2022-10027) (Xcode performance report).
- **[S15]** Software Mansion, [React Native ExecuTorch inference time](https://docs.swmansion.com/react-native-executorch/docs/0.5.x/benchmarks/inference-time) (third party).
- **[S16]** Apple, [Program enrollment](https://developer.apple.com/help/account/membership/program-enrollment/);
  [Enroll](https://developer.apple.com/programs/enroll/);
  [Choosing a membership](https://developer.apple.com/support/compare-memberships).
- **[S17]** Apple, [App Review Guidelines](https://developer.apple.com/app-store/review/guidelines/) (last updated 16 October 2026).
- **[S18]** Apple, [App privacy details on the App Store](https://developer.apple.com/support/app-privacy-on-the-app-store/).
- **[S19]** Required-reason APIs: Unity, [Apple privacy manifest policy](https://docs.unity3d.com/Manual/apple-privacy-manifest-policy.html);
  Expo, [Apple privacy](https://docs.expo.dev/guides/apple-privacy/) (third party; Apple's own page returned 404).
- **[S20]** Apple, [User privacy and data use](https://developer.apple.com/app-store/user-privacy-and-data-use/).
- **[S21]** Apple, [Invite external testers](https://developer.apple.com/help/app-store-connect/test-a-beta-version/invite-external-testers);
  [TestFlight overview](https://developer.apple.com/help/app-store-connect/test-a-beta-version/overview-of-testflight/);
  [TestFlight](https://developer.apple.com/testflight/).
- **[S22]** Apple, [Updated age ratings in App Store Connect](https://developer.apple.com/news/?id=ks775ehf);
  [Age ratings reference](https://developer.apple.com/help/app-store-connect/reference/age-ratings);
  MacRumors, [Apple overhauls App Store age ratings](https://www.macrumors.com/2025/07/25/apple-overhauls-app-store-age-ratings/).
- **[S23]** Apple, [Selecting photos and videos in iOS](https://developer.apple.com/documentation/photokit/selecting-photos-and-videos-in-ios);
  WWDC20, [Meet the new Photos picker](https://developer.apple.com/videos/play/wwdc2020/10652).
- **[S24]** Apple, [Creating images from a video asset](https://developer.apple.com/documentation/avfoundation/creating-images-from-a-video-asset);
  WWDC22, [Create a more responsive media app](https://developer.apple.com/wwdc22/110379).
- **[S25]** Apple, [`IntentFile`](https://developer.apple.com/documentation/appintents/intentfile);
  Apple Developer Forums: [AppIntent with input from a previous step](https://developer.apple.com/forums/thread/713223),
  [Receiving an on-screen image via App Intents](https://developer.apple.com/forums/thread/836167),
  ["Share with App" in Shortcuts](https://developer.apple.com/forums/thread/809924).
- **[S26]** Apple, [Run shortcuts by tapping the back of your iPhone](https://support.apple.com/guide/shortcuts/apd897693606/ios);
  [Use Back Tap on your iPhone](https://support.apple.com/111772).
- **[S27]** Apple, [Run shortcuts with the Action button](https://support.apple.com/guide/shortcuts/apdfea15680b/ios).
- **[S28]** Apple, [About App Privacy Report](https://support.apple.com/102188).
- **[S29]** Apple, [Increased Memory Limit entitlement](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit);
  Apple Developer Forums, [entitlement and extensions](https://developer.apple.com/forums/thread/779756).
- **[S30]** Kotlin, [Swift export](https://kotlinlang.org/docs/native-swift-export.html) (Alpha);
  JetBrains, [KMP roadmap, August 2025](https://blog.jetbrains.com/kotlin/2025/08/kmp-roadmap-aug-2025/);
  JetBrains, [Kotlin Multiplatform is stable](https://blog.jetbrains.com/kotlin/2023/11/kotlin-multiplatform-stable/).
- **[S31]** Apple, [`RPSystemBroadcastPickerView`](https://developer.apple.com/documentation/replaykit/rpsystembroadcastpickerview).

Repository sources: README.md; internal-docs/ARCHITECTURE.md, MODEL.md ("Cost on a
device", "Content Credentials", "Never download a model at runtime"), PRIVACY.md,
PLAY_SUBMISSION.md, RELEASING.md, ROADMAP.md; `EnsembleConfig.kt`, `ModelConfig.kt`,
`AIImageClassifierProvider.kt`, `EvidenceWeights.kt`, `VideoFrameSampler.kt`,
`tools/evaluate.py`, `tools/c2pa_expected.py`.
