# Publishing StepCOVNet to the Microsoft Store (MSIX)

StepCOVNet builds a Microsoft Store-ready Windows MSIX package (`StepCOVNet-windows-x64.msix`) automatically in [`.github/workflows/release-desktop.yml`](../.github/workflows/release-desktop.yml) via [`tools/release/windows_msix.py`](../tools/release/windows_msix.py).

When submitted to the Microsoft Store, Microsoft re-signs the MSIX package with a Microsoft-trusted certificate at **$0 cost** for individual developers and serves a Microsoft-signed direct web installer stub for `stepcov.net/download`.

## Runtime Layout Inside MSIX

Because Windows installs MSIX packages under read-only `C:\Program Files\WindowsApps\...`, the MSIX-mode `StepCOVNet.exe` launcher keeps bundled files read-only inside the package directory (`$STEPCOVNET_BUNDLE_ROOT`) and stores the isolated Python `.venv`, cached weights, and user models under per-user `%LocalAppData%\StepCOVNet` (MSIX-virtualized AppData).

## Store Product Identity (Configured Defaults)

The workflow and [`tools/release/windows_msix_manifest.py`](../tools/release/windows_msix_manifest.py) default to the reserved Microsoft Store identity for **StepCOVNet Studio** (overridable via GitHub Repository Variables):

- `MS_STORE_PACKAGE_NAME`: `cpuguy96.StepCOVNetStudio`
- `MS_STORE_PUBLISHER`: `CN=6AB3D84A-5457-423D-870A-6F51C1C5CCCC`
- `MS_STORE_PUBLISHER_DISPLAY_NAME`: `cpuguy96`
- `MS_STORE_DISPLAY_NAME`: `StepCOVNet Studio`
- Store Product ID: `9PM43QZT7GFH` (`https://apps.microsoft.com/detail/9PM43QZT7GFH`)

## Release & Activation Flow

1. **Build the Partner Center-matched MSIX:**
   - Run **Actions → Build Portable Desktop Bundles → Run workflow** (`channel: stable`).
   - Download `StepCOVNet-windows-x64.msix` from the release assets (or `windows-msix` workflow artifact).
2. **Submit `StepCOVNet-windows-x64.msix` in Partner Center:**
   - Upload the `.msix` under **Packages** (Partner Center accepts unsigned `.msix` packages and re-signs them with Microsoft's certificate during certification; see https://learn.microsoft.com/en-us/windows/msix/package/signing-package-overview).
   - For the **`runFullTrust`** restricted capability prompt, provide this explanation:
     > StepCOVNet Studio is a Win32 desktop audio workstation that runs a local Python/PyTorch inference runtime in `%LocalAppData%\StepCOVNet` to convert user-selected audio files into playable StepMania `.sm` chart folders on disk and optionally launch local GPU-accelerated inference.
3. **Activate the Microsoft-signed web installer on `stepcov.net/download` (after Store certification passes):**
   - Set `MS_STORE_PRODUCT_ID=9PM43QZT7GFH` in Cloudflare Workers (so `/api/download/windows` redirects automatically to Microsoft's signed Store web installer stub at `https://get.microsoft.com/installer/download/9PM43QZT7GFH?referrer=appbadge&launch=true&mode=mini`).
   - Set `PUBLIC_MS_STORE_PRODUCT_ID=9PM43QZT7GFH` in the website build environment (so `stepcov.net/download` also shows the Microsoft Store listing link alongside the standalone `.exe` fallback at `/api/download/windows?format=exe`).
   - You can also verify the official Store badge anytime at https://apps.microsoft.com/badge.
