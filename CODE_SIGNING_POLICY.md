# StepCOVNet Code Signing Policy

Free code signing provided by [SignPath.io](https://signpath.io), certificate by [SignPath Foundation](https://signpath.org).

## Scope (Signed Artifacts)

StepCOVNet releases signed Windows executables built exclusively from public source code in this repository (`cpuguy96/StepCOVNet`) by GitHub-hosted runners executing [`.github/workflows/release-desktop.yml`](.github/workflows/release-desktop.yml):

- **`StepCOVNet.exe`** — Native Windows desktop launcher stub installed into `%LocalAppData%\Programs\StepCOVNet\StepCOVNet.exe`.
- **`StepCOVNet-Setup-*-windows-x64.exe`** — Per-user Windows Setup installer (both `stable` and `nightly` release channels).

Third-party runtimes downloaded during optional first-run setup or model installation (such as Astral `uv`, Python, PyTorch, and open-weight ML checkpoints) are **not** re-signed by StepCOVNet; they retain their upstream signatures and/or are verified against pinned SHA-256 checksums.

## Team Roles & Members

Code signing access and release governance map directly to GitHub repository permissions:

- **Committers & Maintainers:** [`@cpuguy96`](https://github.com/cpuguy96) (repository owner).
- **Reviewers:** [`@cpuguy96`](https://github.com/cpuguy96) and designated repository maintainers listed in GitHub repository settings.
- **Approvers (SignPath):** [`@cpuguy96`](https://github.com/cpuguy96).

All code changes entering `master` must pass automated static security checks, type checking, workflow security audits, and the full test suite ([`.github/workflows/pre-submit.yml`](.github/workflows/pre-submit.yml)).

## Privacy Policy

This program will not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it.

Specifically, StepCOVNet Desktop contains **zero** telemetry, crash reporting, analytics, or background phone-home behavior. Network requests occur only when explicitly triggered by the user or installer:

1. **First-run environment setup:** Downloading the pinned Python runtime and Python packages (`uv`, PyTorch) into the local installation folder.
2. **User-initiated model or GPU downloads:** Downloading SHA-256 verified generation checkpoints from [GitHub Releases (`weights`)](https://github.com/cpuguy96/StepCOVNet/releases/tag/weights), pinned Hugging Face audio encoder weights (`m-a-p/MERT-v1-330M`), Beat This! weights, or opt-in NVIDIA CUDA PyTorch wheels.

Once runtime and model files are cached locally, chart generation runs 100% offline.

## Build Provenance & Verification

- Every signed Windows installer is built on a clean GitHub-hosted `ubuntu-latest` runner directly from a verified commit on `cpuguy96/StepCOVNet`.
- Every release artifact is published alongside a companion `.sha256` checksum file verified in CI before upload.
- To verify a downloaded Windows executable locally in PowerShell:

```powershell
Get-AuthenticodeSignature .\StepCOVNet-Setup-windows-x64.exe | Format-List Status, SignerCertificate, TimeStamperCertificate
```

## Maintainer SignPath CI Setup

To activate automated SignPath signing in [`.github/workflows/release-desktop.yml`](.github/workflows/release-desktop.yml):

1. Configure a SignPath Artifact Configuration matching GitHub's artifact ZIP containing Windows `.exe` binaries:
   ```xml
   <artifact-configuration xmlns="http://signpath.io/artifact-configuration/v1">
     <zip-file>
       <pe-file path="*.exe" max-matches="unbounded">
         <authenticode-sign/>
       </pe-file>
     </zip-file>
   </artifact-configuration>
   ```
2. Configure a SignPath Trusted Build System for GitHub repository `cpuguy96/StepCOVNet` targeting workflow `.github/workflows/release-desktop.yml`.
3. Add the following repository **Secrets** under **Settings → Secrets and variables → Actions**:
   - `SIGNPATH_API_TOKEN` — SignPath CI user API token.
   - `SIGNPATH_ORG_ID` — SignPath Organization UUID.
4. Optionally customize these repository **Variables** (defaults shown):
   - `SIGNPATH_PROJECT_SLUG` (default: `stepcovnet`)
   - `SIGNPATH_SIGNING_POLICY_SLUG` (default: `release-signing`)
   - `SIGNPATH_NIGHTLY_POLICY_SLUG` (optional override for `nightly` builds, e.g., `test-signing`)
   - `SIGNPATH_ARTIFACT_CONFIGURATION_SLUG` (optional; omitted uses the project default)
