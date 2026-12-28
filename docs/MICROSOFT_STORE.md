# Publishing StepCOVNet to the Microsoft Store (MSIX)

StepCOVNet builds a Microsoft Store-ready Windows MSIX package (`StepCOVNet-windows-x64.msix`) and submits stable updates to Microsoft Partner Center automatically via [`.github/workflows/release-desktop.yml`](../.github/workflows/release-desktop.yml), [`tools/release/windows_msix.py`](../tools/release/windows_msix.py), and [`tools/release/ms_store_publish.py`](../tools/release/ms_store_publish.py).

When submitted to the Microsoft Store, Microsoft re-signs the MSIX package with a Microsoft-trusted certificate at **$0 cost** for individual developers and serves a Microsoft-signed direct web installer stub for `stepcov.net/download`.

## Runtime Layout Inside MSIX

Because Windows installs MSIX packages under read-only `C:\Program Files\WindowsApps\...`, the MSIX-mode `StepCOVNet.exe` launcher keeps bundled files read-only inside the package directory (`$STEPCOVNET_BUNDLE_ROOT`) and stores the isolated Python `.venv`, cached weights, and user models under per-user `%LocalAppData%\StepCOVNet` (MSIX-virtualized AppData).

When the Microsoft Store delivers an app update, Windows preserves `%LocalAppData%\StepCOVNet`. As long as the Python minor version and desktop requirements are unchanged, the launcher automatically keeps your existing CPU/GPU PyTorch runtime and downloaded models intact and applies only the updated local `stepcovnet` wheel in seconds without re-running first-time setup.

## Store Product Identity (Configured Defaults)

The workflow and [`tools/release/windows_msix_manifest.py`](../tools/release/windows_msix_manifest.py) default to the reserved Microsoft Store identity for **StepCOVNet Studio** (overridable via GitHub Repository Variables):

- `MS_STORE_PACKAGE_NAME`: `cpuguy96.StepCOVNetStudio`
- `MS_STORE_PUBLISHER`: `CN=6AB3D84A-5457-423D-870A-6F51C1C5CCCC`
- `MS_STORE_PUBLISHER_DISPLAY_NAME`: `cpuguy96`
- `MS_STORE_DISPLAY_NAME`: `StepCOVNet Studio`
- `MS_STORE_PRODUCT_ID`: `9PM43QZT7GFH` (`https://apps.microsoft.com/detail/9PM43QZT7GFH`)

## One-Time Setup for Full Release Automation

Partner Center requires the **first** submission to be published manually in the web portal (to configure listings, screenshots, age ratings, privacy policy, and `runFullTrust` notes). After Submission 1 is published, connect Microsoft Entra ID once so GitHub Actions can clone and publish every future update automatically via the Microsoft Store Submission API v1.0 (https://learn.microsoft.com/en-us/windows/uwp/monetize/create-and-manage-submissions-using-windows-store-services):

1. **Associate a Microsoft Entra ID tenant with Partner Center** (https://learn.microsoft.com/en-us/windows/apps/publish/partner-center/associate-azure-ad-with-partner-center):
   - Open **Partner Center → Account settings → Tenants**.
   - Click **Create Microsoft Entra ID** (or **Associate Microsoft Entra ID** if you already have one), create the admin account, and sign in to Partner Center with that Entra ID account.
2. **Create a Partner Center Entra ID application with the `Manager` role:**
   - Open **Partner Center → Account settings → User management → Microsoft Entra applications**.
   - Click **Create Microsoft Entra application** (or add an existing app registration) and assign it the **Manager** role.
   - Click the app name → **Add new key** (save the generated secret value immediately) and note the **Tenant ID**, **Client ID**, and **Key (Client Secret)**.
3. **Add 3 GitHub Repository Secrets** (`Settings → Secrets and variables → Actions → Repository secrets`):
   - `MS_STORE_TENANT_ID`
   - `MS_STORE_CLIENT_ID`
   - `MS_STORE_CLIENT_SECRET`
   - *(Optional)* Add Repository Variable `MS_STORE_PRODUCT_ID` if overriding the default `9PM43QZT7GFH`.

## Automated Release Flow (Every Future Update)

Once the 3 secrets above are configured, shipping a new update to GitHub Releases **and** the Microsoft Store takes one version bump + tag push:

```bash
# 1. Bump [project].version in pyproject.toml (e.g. 2.2.0 -> 2.2.1), add curated
#    player-facing notes under locales.en-us.release_notes in configs/release/ms_store_listing.json,
#    and commit on master
# 2. Push the matching vX.Y.Z tag:
git tag v2.2.1
git push origin v2.2.1
```

GitHub Actions (`Build Portable Desktop Bundles`) automatically:

1. Verifies the `vX.Y.Z` tag matches `[project].version` in `pyproject.toml` and validates `configs/release/ms_store_listing.json` (Store character caps and zero internal repo/CI/research leaks).
2. Builds all desktop bundles (`StepCOVNet-Setup-windows-x64.exe`, `StepCOVNet-windows-x64.msix`, macOS `.dmg`, Linux `.AppImage`, and portable ZIPs) and publishes a permanent versioned `vX.Y.Z` GitHub Release marked as `Latest` with curated Highlights.
3. Clones the last published Partner Center submission, swaps in the newly built `StepCOVNet-X.Y.Z-windows-x64.msix`, syncs `description`, `features`, and curated *What's new in this version* copy from [`configs/release/ms_store_listing.json`](../configs/release/ms_store_listing.json), uploads the package ZIP to Azure Blob Storage, commits the submission, and polls until Partner Center enters `PreProcessing` / certification.
4. Once Microsoft's automated certification completes, the Microsoft Store pushes the update automatically to all existing users (usually within hours).

To refresh Store `description`, `features`, or *What's new* copy without shipping a new `.msix` binary, run a metadata-only submission once the previous submission is published:

```bash
python3 -m tools.release.ms_store_publish \
  --metadata-only \
  --listing-file configs/release/ms_store_listing.json \
  --version 2.2.0
```

You can also trigger the same pipeline manually from **Actions → Build Portable Desktop Bundles → Run workflow** (`channel: stable`, `publish_store: true`). If `MS_STORE_*` secrets are not yet configured, the `publish-microsoft-store` job runs `--dry-run` validation only and skips the API call cleanly.

## Initial Manual Submission Reference

- Partner Center accepts unsigned `.msix` packages and re-signs them with Microsoft's certificate during certification (https://learn.microsoft.com/en-us/windows/msix/package/signing-package-overview).
- For the **`runFullTrust`** restricted capability prompt:
  > StepCOVNet Studio is a Win32 desktop audio workstation that runs a local Python/PyTorch inference runtime in `%LocalAppData%\StepCOVNet` to convert user-selected audio files into playable StepMania `.sm` chart folders on disk and optionally launch local GPU-accelerated inference.

## Microsoft-Signed Web Installer on `stepcov.net/download`

The Microsoft Store web installer is enabled by default for Windows visitors on `stepcov.net/download`:

- [`web/wrangler.jsonc`](../web/wrangler.jsonc) sets `vars.MS_STORE_PRODUCT_ID = "9PM43QZT7GFH"` so `/api/download/windows` redirects (`302`) to Microsoft's signed Store web installer stub at `https://get.microsoft.com/installer/download/9PM43QZT7GFH?referrer=appbadge&launch=true&mode=mini`.
- [`web/src/pages/download.astro`](../web/src/pages/download.astro) defaults `PUBLIC_MS_STORE_PRODUCT_ID` to `"9PM43QZT7GFH"` (overridable via environment variable; set to `""` to hide the Store button), rendering a dedicated **Get it from Microsoft Store** button for Windows visitors linking to `https://apps.microsoft.com/detail/9PM43QZT7GFH?mode=direct` (hidden on macOS, Linux, and mobile) without advertising unsigned `.exe` downloads on the page.
- Direct GitHub Release downloads remain available on the API endpoint via `?format=exe`, `?format=msix`, `?format=zip`, or `?channel=nightly`.
- Verify the official Store badge anytime at https://apps.microsoft.com/badge.
