# Mobile Release Guide (`net.stepcov.app`)

Maintainer checklist for building, testing, signing, and releasing the StepCOVNet Capacitor mobile app (`mobile/`).

- **Application ID / Package Name:** `net.stepcov.app`
- **CI Workflow:** [mobile-check.yml](../.github/workflows/mobile-check.yml) (push/PR checks + private debug APK artifact)
- **Release Workflow:** [release-mobile.yml](../.github/workflows/release-mobile.yml) (isolated debug APK & signed Play Store `.aab` jobs)

---

## 1. Local Android Build & ADB Testing (WSL / Windows / Linux)

**Prerequisites:**
- Node.js matching `mobile/.node-version`
- JDK 21 (Temurin)
- Android Studio / Android SDK (`ANDROID_HOME` set) with `platform-tools` (`adb`)

```bash
# 1. Install dependencies & verify
npm --prefix web ci
npm --prefix mobile ci
npm --prefix mobile run check
npm --prefix mobile test

# 2. Build web bundle & sync Capacitor Android project
VITE_API_BASE_URL="https://stepcov.net" npm --prefix mobile run build
npm --prefix mobile run cap:sync

# 3. Build debug APK
cd mobile/android
chmod +x gradlew
./gradlew assembleDebug
```

**Install & test on a physical Android device or emulator:**

```bash
adb devices
adb install -r mobile/android/app/build/outputs/apk/debug/app-debug.apk
adb logcat -s Capacitor:D Chromium:I
```

> **WSL note:** Run `adb.exe` from Windows PowerShell or forward USB via `usbipd-win` if the device is not visible inside WSL.
>
> **Private debug secret:** Never commit `VITE_MOBILE_DEV_SECRET` or set it when building a release `.aab`. For local sideloaded testing against a protected API, pass it only in your shell for a debug build:
> `VITE_API_BASE_URL="https://stepcov.net" VITE_MOBILE_DEV_SECRET="..." npm --prefix mobile run build`

---

## 2. Google Play Console, Upload Keystore & GitHub Secrets

1. Create a **Google Play Console** developer account ($25 one-time fee).
2. Create a new app with package name `net.stepcov.app` and enable **Play App Signing** (Google manages the final app signing key; you hold an upload key).
3. Generate your upload keystore **locally** (store a secure offline backup — never commit it to git):

   ```bash
   keytool -genkeypair -v \
     -keystore stepcov-upload.jks \
     -alias stepcov-upload \
     -keyalg RSA -keysize 4096 \
     -validity 10000
   ```

4. Base64-encode the keystore for GitHub Actions:

   ```bash
   # Linux / macOS / WSL
   base64 -w 0 stepcov-upload.jks > stepcov-upload.jks.b64

   # Windows PowerShell
   [Convert]::ToBase64String([IO.File]::ReadAllBytes("stepcov-upload.jks")) | Set-Content -NoNewline stepcov-upload.jks.b64
   ```

5. Add these repository secrets in **GitHub → Settings → Secrets and variables → Actions**:

   | Secret | Value | Used by |
   | --- | --- | --- |
   | `ANDROID_KEYSTORE_BASE64` | Contents of `stepcov-upload.jks.b64` | `build-release-aab` |
   | `ANDROID_KEYSTORE_PASSWORD` | Keystore password | `build-release-aab` |
   | `ANDROID_KEY_ALIAS` | `stepcov-upload` | `build-release-aab` |
   | `ANDROID_KEY_PASSWORD` | Key password (may match keystore password) | `build-release-aab` |
   | `MOBILE_DEV_SECRET` *(optional)* | Shared secret for private debug APK testing | `build-debug-apk` **only** |
   | `PLAY_SERVICE_ACCOUNT_JSON` *(optional)* | Google Cloud service account JSON granted Play Console release permissions | Automated Play Store upload (`tools/release/play_store_upload.py`) |

   Delete `stepcov-upload.jks.b64` after uploading it to GitHub Secrets.

6. **Trigger a release build:**
   - Via GitHub Actions UI: run **Release Mobile App** (`workflow_dispatch`) with optional `version_name` / `version_code`.
   - Or push a tag: `git tag mobile-v1.0.0 && git push origin mobile-v1.0.0`.
   - When triggered by a `mobile-vMAJOR.MINOR.PATCH` tag with no explicit `version_code`, CI automatically derives a deterministic monotonic `versionCode` as `MAJOR * 10000 + MINOR * 100 + PATCH` (e.g., `mobile-v1.0.0` → `10000`, `mobile-v1.0.1` → `10001`, `mobile-v1.2.3` → `10203`). Minor and patch components must be `< 100` (otherwise pass an explicit `version_code` via `workflow_dispatch`).
   - `build-release-aab` sets `VITE_RELEASE_BUILD="true"`, intentionally omits `MOBILE_DEV_SECRET`, and verifies the signed `.aab` signature via `jarsigner -verify` (requiring `"jar verified."`).
   - `build-debug-apk` uploads ONLY as a private 7-day workflow artifact — never to public GitHub Releases.

---

## 3. Google Cloud Play Integrity API & Worker Secrets

1. In **Google Cloud Console**, select (or create) the project linked in **Play Console → Setup → App integrity → Play Integrity API**.
2. Enable the **Google Play Integrity API**.
3. Create a **Service Account** with no broad project roles; grant it Play Integrity verification permissions in Play Console (and download a JSON key).
4. Configure the Cloudflare Worker secret (outside git):

   ```bash
   wrangler secret put GOOGLE_PLAY_INTEGRITY_SA_JSON
   ```

   Paste the full service account JSON when prompted.
5. *(Optional, for private debug APK sideload testing only)* Set the matching dev secret on the Worker and as `MOBILE_DEV_SECRET` in GitHub Secrets:

   ```bash
   wrangler secret put MOBILE_DEV_SECRET
   ```

   Production release `.aab` builds dead-code-eliminate the dev secret path via `VITE_RELEASE_BUILD="true"` and authenticate exclusively with Play Integrity.

---

## 4. Automated Google Play Upload & Closed Testing Gate

1. **One-time Google Play API setup (zero manual drag-and-drop afterwards):**
   - In **Google Cloud Console**, enable the **Google Play Android Developer API** (`androidpublisher.googleapis.com`) on the project linked to your Play Console account.
   - Create a dedicated Service Account (for example `stepcov-play-release`) with **no** broad Google Cloud project roles, then create and download a **JSON key**.
   - In **Google Play Console → Users and permissions → Invite new users**, paste the service account email, select **App permissions → StepCOVNet**, and grant **Releases → Release to testing tracks** (and **View app information**).
   - Store the JSON key text as the **`PLAY_SERVICE_ACCOUNT_JSON`** repository secret in **GitHub → Settings → Secrets and variables → Actions** (then delete the local key copy).
   - From that point on, every pushed `mobile-v*` tag (or **Release Mobile App** `workflow_dispatch`) builds, signs, verifies, and automatically uploads the `.aab` straight to the **Internal testing** track (`internal`, `status=completed`, zero third-party GitHub Actions). For a brand-new unpublished (draft) Play Console app, run the initial upload via `workflow_dispatch` with `play_status=draft` (and `changes_not_sent_for_review=true` if Play Console requests it) until the app is activated. You can also upload a local `.aab` directly via `python3 -m tools.release.play_store_upload --aab=<path> --track=internal --version-name=1.0.4`.
2. Verify on a real Android device installed via Play Store:
   - App launches cleanly and plays sample charts
   - Android SAF file picker selects local audio with no storage permission prompt
   - Upload → generate → preview → export `.sm` works end-to-end
   - Play Integrity verdict succeeds (no `MOBILE_DEV_SECRET` needed)
3. **New personal developer accounts:** Google Play requires **14 consecutive days** of **Closed testing** with at least **12 opted-in testers** before applying for Production access. Start this track as soon as Internal testing is green.
4. Once approved, promote the verified release from Closed testing → Production (staged rollout recommended: 20% → 50% → 100%).

---

## 5. Play Store Data Safety & Privacy Policy Checklist

Confirm these declarations match the shipped binary before submitting for review:

- **Zero accounts / login:** No email, password, OAuth, or user profile collection.
- **Zero ad / analytics / crash SDKs:** No third-party tracking, advertising ID, or telemetry SDKs.
- **Ephemeral audio upload:** User-selected audio files are transmitted over HTTPS solely to generate charts and are not permanently stored or used for training/marketing.
- **Zero storage permission:** Uses the Android Storage Access Framework (SAF) system picker; no `READ_EXTERNAL_STORAGE` / `READ_MEDIA_AUDIO` / `MANAGE_EXTERNAL_STORAGE`.
- **Privacy Policy URL:** Link the published privacy policy hosted on `https://stepcov.net` in both **Play Console → App content → Privacy policy** and the store listing.
- **Data deletion:** No persistent user accounts or server-side user data retained after request completion; state this clearly in the Data Safety form and privacy policy.

---

## 6. v1.1 iOS Expansion Path (Without a Mac)

When ready to ship on iOS without owning local macOS hardware:

1. Enroll in the **Apple Developer Program** ($99/year).
2. Add the Capacitor iOS platform (can be generated in CI on `macos-latest` or on any machine with Node):

   ```bash
   npm --prefix mobile install @capacitor/ios
   npx --prefix mobile cap add ios
   npm --prefix mobile run cap:sync
   ```

3. Configure **App Attest** (`DCAppAttestService`) in place of Play Integrity for iOS request attestation, and wire verification into the Cloudflare Worker.
4. Add an iOS release job using GitHub Actions `runs-on: macos-latest`:
   - Decode Apple distribution certificate (`.p12`) + provisioning profile (`.mobileprovision`) from GitHub Secrets into a temporary keychain (cleaned up in `if: always()`).
   - Run `xcodebuild archive` and `xcodebuild -exportArchive` to produce the `.ipa`.
   - Upload to **TestFlight** via App Store Connect API key (`xcrun altool` or Fastlane `pilot`).
5. Submit through **App Store Connect** review using the same zero-login, zero-tracking, ephemeral-audio privacy declarations.
