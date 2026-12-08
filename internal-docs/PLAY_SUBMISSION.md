# Publishing Genned on Google Play

A step-by-step guide, with every Play Console answer written out. Work through the parts in
order. Only the account owner can do these steps; nothing here is automated until the first
upload is done (see part 8).

**Timeline for a new personal account:** about 3–4 weeks.
- account verification: a few days;
- the closed test: at least 14 days with 12 testers (part 6);
- the production review: usually a few days.

Keep this file accurate to the code. If the app's permissions, data handling or overlay
change, re-check parts 4 and 5 before the next upload.

## 1. Developer account

1. Go to [play.google.com/console/signup](https://play.google.com/console/signup) and create
   a **personal** account (one-time fee of $25, plus an identity check with a government ID).
2. The contact email and address you enter stay in the Console. Don't commit them here.
3. Personal accounts created after 13 November 2023 must run a closed test before going
   public (part 6). Organization accounts don't, but need a D-U-N-S number.

## 2. Create the app

All apps → Create app:

| Field | Answer |
|---|---|
| App name | Genned |
| Default language | English (United States) – en-US |
| App or game | App |
| Free or paid | Free (this can't be changed to paid later) |
| Declarations | Tick both (Developer Program Policies, US export laws) |

The package name comes from the first upload and is final: `com.genned.app`.

## 3. App signing: use the existing key

Genned is already installed from GitHub and Uptodown, signed with the upload key described
in [RELEASING.md](RELEASING.md). If Play signs with that **same key**, copies from Play,
GitHub and Uptodown can all update each other. If Play generates its own key instead, a
Play copy and a GitHub copy can never update one another.

The first time you open Test and release → App integrity → App signing (or the first
upload):
1. Choose **"Use a different key"**, then **"Export and upload a key from Java keystore"**.
2. Download `pepk.jar` and the encryption public key the Console offers.
3. On the computer that holds `genned-upload.jks`, run the command the Console shows. It
   looks like this:
   ```bash
   java -jar pepk.jar --keystore=genned-upload.jks --alias=genned-upload \
     --output=genned-signing-key.zip --include-cert --rsa-aes-encryption \
     --encryption-key-path=encryption_public_key.pem
   ```
4. Upload `genned-signing-key.zip`. Skip "create an upload key": the same key keeps signing
   the AAB that CI builds, so nothing in CI changes.
5. Keep `genned-upload.jks` and its passwords backed up as before. Never commit them, and
   don't keep the zip around after uploading.

## 4. App content (Policy → App content)

| Section | Answer |
|---|---|
| Privacy policy | `https://as791.github.io/genned/privacy.html` |
| App access | All functionality is available without special access (no login). |
| Ads | No, the app has no ads. |
| Content rating | See below. |
| Target audience | 13–15, 16–17 and 18+. **Not** under 13. "Could the app unintentionally appeal to children?" No. (Under-13 audiences bring in the Families policy, which the app isn't designed for.) |
| News app | No |
| Health apps | No health features |
| Financial features | None |
| Government app | No |
| Data safety | See below. |
| Foreground service permissions | See part 5. |

**Content rating questionnaire (IARC).**
- **Category:** "All other app types" (a utility).
- **Violence, sexual content, language, controlled substances, gambling, horror:** No.
- **Do users interact or exchange content with each other?** No. ("Share result" hands a
  result card, with the score and reasons but never the image, to another app only when
  the user asks.)
- **Does the app share the user's location?** No.
- **Can users buy digital goods?** No.
- **Is it a web browser or search engine?** No.
- **Does it contain or show AI-generated content?** Only what the user chooses to check.
  Genned generates nothing.

Expect "Everyone" / PEGI 3.

**Data safety.** Answer from [PRIVACY.md](../PRIVACY.md): no data leaves the device, and the
app has no internet permission.

| Question | Answer |
|---|---|
| Does your app collect or share any of the required user data types? | **No** |
| Is all of the user data collected by your app encrypted in transit? | (not asked when nothing is collected) |
| Do you provide a way for users to request that their data is deleted? | (not asked; there's no account) |

Why "No" is accurate:
- Play counts data as *collected* only when it's sent off the device, and Genned has no
  internet permission (CI checks the APK for this).
- History, thumbnails and settings stay in the app's private storage.
- "Share result" is a user-initiated hand-off to an app the user picks, which Play doesn't
  count as sharing.

## 5. Sensitive permissions and the bubble

The bubble needs three permissions that reviewers look at closely. Each answer below
matches the code: `overlay/OverlayCaptureService.kt`, `overlay/ForegroundAppWatcher.kt` and
PRIVACY.md "Screen overlay".

**Foreground service declaration** (App content → Foreground service permissions):
- **Type:** Media projection (`FOREGROUND_SERVICE_MEDIA_PROJECTION`).
- **Description:**

  > Genned offers an optional floating bubble that checks whether the post or Reel on
  > screen is likely AI-generated. The user turns it on in the app and Android asks for
  > screen-capture consent each time it starts. When the user taps the bubble, the service
  > reads a single frame of the screen, analyses it on the device with the app's built-in
  > detectors, and shows the result. Nothing is captured while the user scrolls, no frame
  > is stored beyond a small thumbnail in the app's own history, and nothing is sent off
  > the device: the app has no internet permission. The service shows a notification with
  > a Stop button, and stops when the user turns the bubble off, drags it to the close
  > target, or revokes capture.

- **User impact if deferred or interrupted:** "The check the user asked for would not run:
  the bubble only works while the user is looking at the post."
- **Demo video** (about 30 s, uploaded to YouTube as *unlisted*; paste the link):
  1. Open Genned → Home → "Set up the bubble".
  2. Grant the three steps on camera: display over other apps, usage access, and Android's
     screen-capture prompt.
  3. Open a social app, tap the bubble on a post, and show the result appearing.
  4. Pull down the notification and tap Stop. The bubble disappears.

  Don't show other people's private messages or faces in the recording. Use your own post
  or a public sample.

**Usage access (`PACKAGE_USAGE_STATS`).** Play has no separate form, but reviewers ask.
Use this text if they do (or in the review notes):

> Used only by the optional bubble, so it appears only while Instagram or WhatsApp is in
> front. Genned reads the name of the foreground app and nothing else. The user
> grants it in Android Settings, and it isn't used when the bubble is off.

**Display over other apps (`SYSTEM_ALERT_WINDOW`).** This draws the bubble itself, and
only after the user turns it on.

**If Google rejects the bubble:** the fallback is a Play-only build without the bubble and
its three permissions (a `play` product flavor that removes the overlay service, its
manifest entries and the Home/Settings entry points). This is planned, not built; it's built only if a review requires it.

## 6. Closed test (needed before going public)

1. Test and release → Testing → **Closed testing** → Create track (e.g. "Friends").
2. **Upload the AAB:**
   - Download it from the release build's `genned-release` artifact: Actions → Android CI →
     the run that published the release → Artifacts. The file is
     `app-release.aab`.
   - Its versionCode is that run's number + 1000, then × 10. Each later release is higher.
3. **Testers:** add at least **12** Google accounts as an email list or a Google Group.
   Friends and family are fine, and they need an Android phone.
4. Send them the opt-in link from the track page. Each tester opens it, taps "Become a
   tester", then installs Genned from the Play link.
   - Anyone with the GitHub version installed must uninstall it first, unless part 3 was
     done with the same key.
5. Keep at least 12 testers opted in for **14 days in a row**. It helps to ask them to open
   the app a few times and send feedback. Google looks at engagement, and the feedback
   answers questions in step 6.
6. **Apply for production:** Dashboard → "Apply for production". The questions and answers
   to adapt:
   - *How did you recruit testers?* Friends, family and colleagues who use social media and
     want to check images.
   - *How easy was it to recruit testers?* Answer honestly.
   - *Feedback received and changes made:* list real feedback. If none needed a change, say
     so.
   - *Who is the app for?* People who want a private second opinion on whether a photo,
     screenshot or video they've been sent or seen online is AI-generated.
   - *How does it provide value?* It checks on the phone, offline, with no account, and
     says "Uncertain" rather than guessing.
   - *Expected installs in the first year:* your estimate.
   - *Ready for production?* Yes: describe the testing and the automated test suite (unit,
     screenshot and on-device tests in CI, and benchmarks published in MODEL.md).

## 7. Store listing (Grow → Store presence → Main store listing)

Use the "Google Play" text in [store-listing/README.md](../store-listing/README.md). It
avoids naming other companies' apps, which Play's metadata policy is strict about. Assets:

| Asset | File |
|---|---|
| App icon (512 × 512) | `site/assets/brand/icon-square-512.png` |
| Feature graphic (1024 × 500) | `store-listing/featured/genned-featured-1024x500.png` |
| Phone screenshots (2–8) | `store-listing/screenshots/genned-screenshot-01.png` … `-06.png`, in order |
| Category | Tools |
| Tags | e.g. "Photo tools", "Utilities" (pick what the Console offers) |
| Contact email | Required by Play; use an address you're happy to publish |
| Website | `https://as791.github.io/genned/` |

**Release notes ("What's new"):** use the release's `release-notes/<version>.md`, cut to 500
characters.

## 8. Production and later updates

1. **Production:** once access is granted, create a production release with the same AAB
   (or a newer one) and a **staged rollout**. Start at 20%, then go to 100% after a few days
   without crashes in Android vitals.
2. **README and website:** add the Google Play link and badge only once the listing is
   live.
3. **Later updates:** each GitHub release's AAB is uploaded the same way.

To automate this after the first manual upload:
- Create a Google Cloud service account.
- Grant it "Release to testing tracks" in Play Console → Users and permissions.
- Store its JSON key as the repository secret `PLAY_SERVICE_ACCOUNT_JSON`.

A CI job can then upload each release's AAB to the closed track. That job isn't added yet,
and it's harmless without the secret.

## Before every upload

- Android CI is green on the commit, including the no-internet-permission check.
- The device test is green on the API 33 and API 36 emulators.
- `targetSdk` meets Play's current requirement: Android 16 (API 36) for new apps and
  updates from 31 August 2026. It rises every year.
- If permissions or data handling changed, parts 4 and 5 and PRIVACY.md are updated
  first.
