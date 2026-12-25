"""Microsoft Store MSIX manifest, PRI config, and visual asset helpers."""

from __future__ import annotations

import importlib
import pathlib
import re
from xml.sax.saxutils import escape as xml_escape
from xml.sax.saxutils import quoteattr as xml_quoteattr

DEFAULT_PACKAGE_NAME: str = "cpuguy96.StepCOVNetStudio"
DEFAULT_PUBLISHER: str = "CN=6AB3D84A-5457-423D-870A-6F51C1C5CCCC"
DEFAULT_PUBLISHER_DISPLAY_NAME: str = "cpuguy96"
DEFAULT_DISPLAY_NAME: str = "StepCOVNet Studio"
DEFAULT_DESCRIPTION: str = (
    "AI StepMania chart generator and interactive desktop studio."
)
DEFAULT_MIN_WIN_VERSION: str = "10.0.19041.0"
DEFAULT_MAX_WIN_VERSION: str = "10.0.26100.0"

_VERSION_DIGITS_RE = re.compile(r"\d+")
_PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9.-]{3,50}$")
_PUBLISHER_DN_RE = re.compile(r"^CN=[^<>\r\n]+$")

_SQUARE_ASSET_SPECS: tuple[tuple[str, int], ...] = (
    ("StoreLogo.scale-100.png", 50),
    ("StoreLogo.scale-200.png", 100),
    ("Square44x44Logo.scale-100.png", 44),
    ("Square44x44Logo.scale-200.png", 88),
    ("Square44x44Logo.targetsize-16.png", 16),
    ("Square44x44Logo.targetsize-24.png", 24),
    ("Square44x44Logo.targetsize-32.png", 32),
    ("Square44x44Logo.targetsize-48.png", 48),
    ("Square44x44Logo.targetsize-256.png", 256),
    ("Square44x44Logo.targetsize-16_altform-unplated.png", 16),
    ("Square44x44Logo.targetsize-24_altform-unplated.png", 24),
    ("Square44x44Logo.targetsize-32_altform-unplated.png", 32),
    ("Square44x44Logo.targetsize-48_altform-unplated.png", 48),
    ("Square44x44Logo.targetsize-256_altform-unplated.png", 256),
    ("SmallTile.scale-100.png", 71),
    ("SmallTile.scale-200.png", 142),
    ("Square150x150Logo.scale-100.png", 150),
    ("Square150x150Logo.scale-200.png", 300),
    ("LargeTile.scale-100.png", 310),
    ("LargeTile.scale-200.png", 620),
)
_WIDE_ASSET_SPECS: tuple[tuple[str, int, int], ...] = (
    ("Wide310x150Logo.scale-100.png", 310, 150),
    ("Wide310x150Logo.scale-200.png", 620, 300),
)


def normalize_msix_version(version: str) -> str:
    """Convert a package version into a Microsoft Store-valid ``Major.Minor.Build.0``.

    Microsoft Partner Center requires the fourth revision field of an MSIX
    ``Identity/@Version`` to be ``0`` (reserved for Store servicing) and rejects
    ``0.0.0.0``.

    Args:
        version: Package version string (e.g. ``"2.1.0"`` or ``"2.1.3rc1"``).

    Returns:
        Four-part MSIX version string ending in ``.0``.

    Raises:
        ValueError: If no non-zero numeric version component is present.
    """
    parts = [int(tok) % 65536 for tok in _VERSION_DIGITS_RE.findall(version)[:3]]
    while len(parts) < 3:
        parts.append(0)
    if parts == [0, 0, 0]:
        raise ValueError(
            f"MSIX version must contain at least one non-zero component, got {version!r}"
        )
    return f"{parts[0]}.{parts[1]}.{parts[2]}.0"


def validate_msix_identity(
    *,
    package_name: str,
    publisher: str,
    publisher_display_name: str,
) -> tuple[str, str, str]:
    """Validate Partner Center MSIX ``Identity`` and ``Properties`` strings.

    Args:
        package_name: MSIX ``Identity/@Name`` (3-50 ASCII ``[A-Za-z0-9.-]``).
        publisher: X.500 distinguished name starting with ``CN=``.
        publisher_display_name: Non-empty human-readable publisher label.

    Returns:
        Trimmed ``(package_name, publisher, publisher_display_name)`` tuple.

    Raises:
        ValueError: If any identity field violates Microsoft Store constraints.
    """
    name = str(package_name).strip()
    if not _PACKAGE_NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid MSIX Identity Name {package_name!r}: expected 3-50 [A-Za-z0-9.-] chars."
        )
    pub = str(publisher).strip()
    if not _PUBLISHER_DN_RE.fullmatch(pub):
        raise ValueError(
            f"Invalid MSIX Identity Publisher {publisher!r}: expected X.500 DN starting with 'CN='."
        )
    pub_display = str(publisher_display_name).strip()
    if not pub_display or "\n" in pub_display or "\r" in pub_display:
        raise ValueError(
            f"Invalid MSIX PublisherDisplayName {publisher_display_name!r}: must be non-empty single-line text."
        )
    return name, pub, pub_display


def render_appx_manifest(
    *,
    version: str,
    package_name: str = DEFAULT_PACKAGE_NAME,
    publisher: str = DEFAULT_PUBLISHER,
    publisher_display_name: str = DEFAULT_PUBLISHER_DISPLAY_NAME,
    display_name: str = DEFAULT_DISPLAY_NAME,
    description: str = DEFAULT_DESCRIPTION,
) -> str:
    """Render a Microsoft Store-compliant Win32 ``AppxManifest.xml``.

    Declares ``Windows.FullTrustApplication`` with ``rescap:runFullTrust`` for
    ``StepCOVNet.exe`` on ``Windows.Desktop`` (x64) along with Store/Start/Taskbar
    visual asset references under ``Assets\\``.

    Args:
        version: Package version string normalized via :func:`normalize_msix_version`.
        package_name: Partner Center ``Identity/@Name``.
        publisher: Partner Center ``Identity/@Publisher`` (``CN=...``).
        publisher_display_name: Partner Center ``PublisherDisplayName``.
        display_name: App display name shown in Windows Start and Store.
        description: Short single-line app description for Windows shell.

    Returns:
        UTF-8 ``AppxManifest.xml`` document string.
    """
    msix_ver = normalize_msix_version(version)
    clean_name, clean_pub, clean_pub_display = validate_msix_identity(
        package_name=package_name,
        publisher=publisher,
        publisher_display_name=publisher_display_name,
    )
    clean_display = str(display_name).strip() or DEFAULT_DISPLAY_NAME
    clean_desc = str(description).strip() or DEFAULT_DESCRIPTION

    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<Package\n"
        '  xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10"\n'
        '  xmlns:uap="http://schemas.microsoft.com/appx/manifest/uap/windows10"\n'
        '  xmlns:rescap="http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities"\n'
        '  IgnorableNamespaces="uap rescap">\n\n'
        "  <Identity\n"
        f"    Name={xml_quoteattr(clean_name)}\n"
        f"    Publisher={xml_quoteattr(clean_pub)}\n"
        f"    Version={xml_quoteattr(msix_ver)}\n"
        '    ProcessorArchitecture="x64" />\n\n'
        "  <Properties>\n"
        f"    <DisplayName>{xml_escape(clean_display)}</DisplayName>\n"
        f"    <PublisherDisplayName>{xml_escape(clean_pub_display)}</PublisherDisplayName>\n"
        "    <Logo>Assets\\StoreLogo.png</Logo>\n"
        "  </Properties>\n\n"
        "  <Dependencies>\n"
        f'    <TargetDeviceFamily Name="Windows.Desktop" MinVersion="{DEFAULT_MIN_WIN_VERSION}" MaxVersionTested="{DEFAULT_MAX_WIN_VERSION}" />\n'
        "  </Dependencies>\n\n"
        "  <Resources>\n"
        '    <Resource Language="en-US" />\n'
        "  </Resources>\n\n"
        "  <Applications>\n"
        '    <Application Id="StepCOVNet" Executable="StepCOVNet.exe" EntryPoint="Windows.FullTrustApplication">\n'
        "      <uap:VisualElements\n"
        f"        DisplayName={xml_quoteattr(clean_display)}\n"
        f"        Description={xml_quoteattr(clean_desc)}\n"
        '        BackgroundColor="transparent"\n'
        '        Square150x150Logo="Assets\\Square150x150Logo.png"\n'
        '        Square44x44Logo="Assets\\Square44x44Logo.png">\n'
        "        <uap:DefaultTile\n"
        '          Wide310x150Logo="Assets\\Wide310x150Logo.png"\n'
        '          Square71x71Logo="Assets\\SmallTile.png"\n'
        '          Square310x310Logo="Assets\\LargeTile.png" />\n'
        "      </uap:VisualElements>\n"
        "    </Application>\n"
        "  </Applications>\n\n"
        "  <Capabilities>\n"
        '    <rescap:Capability Name="runFullTrust" />\n'
        "  </Capabilities>\n"
        "</Package>\n"
    )


def render_pri_config() -> str:
    """Render a minimal ``priconfig.xml`` for indexing an isolated ``Assets\\`` tree.

    Used with a clean temporary ``pri_root\\Assets\\`` project root so
    ``makepri.exe`` preserves ``Files/Assets/...`` logical names matching
    ``AppxManifest.xml`` without ever scanning bundled Python wheels or JSON
    configs under ``app\\``.

    Returns:
        UTF-8 ``priconfig.xml`` XML document string.
    """
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<resources targetOsVersion="10.0.0" majorVersion="1">\n'
        '  <index root="\\" startIndexAt="">\n'
        "    <default>\n"
        '      <qualifier name="Language" value="en-US" />\n'
        '      <qualifier name="Scale" value="100" />\n'
        "    </default>\n"
        '    <indexer-config type="folder" foldernameAsQualifier="true" filenameAsQualifier="true" qualifierDelimiter="." />\n'
        "  </index>\n"
        "</resources>\n"
    )


def generate_msix_visual_assets(
    icon_png: pathlib.Path, assets_dir: pathlib.Path
) -> list[pathlib.Path]:
    """Generate all Microsoft Store, Start Menu, and unplated Taskbar PNG assets.

    Args:
        icon_png: Source square PNG icon (e.g. 512x512 ``resources/icon.png``).
        assets_dir: Destination ``Assets/`` directory inside the MSIX layout.

    Returns:
        List of generated PNG file paths.

    Raises:
        FileNotFoundError: If ``icon_png`` does not exist.
    """
    src = icon_png.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Icon PNG not found: {src}")
    try:
        pil_image = importlib.import_module("PIL.Image")
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required to generate MSIX visual assets; install `pillow`."
        ) from exc
    assets_dir.mkdir(parents=True, exist_ok=True)
    written: list[pathlib.Path] = []
    resample = pil_image.Resampling.LANCZOS

    with pil_image.open(src) as raw_img:
        base_rgba = raw_img.convert("RGBA")
        for filename, dim in _SQUARE_ASSET_SPECS:
            out_path = assets_dir / filename
            resized = base_rgba.resize((dim, dim), resample=resample)
            resized.save(out_path, format="PNG")
            written.append(out_path)

        for filename, width, height in _WIDE_ASSET_SPECS:
            out_path = assets_dir / filename
            canvas = pil_image.new("RGBA", (width, height), (0, 0, 0, 0))
            icon_dim = max(1, int(round(height * 0.72)))
            emblem = base_rgba.resize((icon_dim, icon_dim), resample=resample)
            offset = ((width - icon_dim) // 2, (height - icon_dim) // 2)
            canvas.paste(emblem, offset, emblem)
            canvas.save(out_path, format="PNG")
            written.append(out_path)

    return written


__all__ = [
    "DEFAULT_DESCRIPTION",
    "DEFAULT_DISPLAY_NAME",
    "DEFAULT_MAX_WIN_VERSION",
    "DEFAULT_MIN_WIN_VERSION",
    "DEFAULT_PACKAGE_NAME",
    "DEFAULT_PUBLISHER",
    "DEFAULT_PUBLISHER_DISPLAY_NAME",
    "generate_msix_visual_assets",
    "normalize_msix_version",
    "render_appx_manifest",
    "render_pri_config",
    "validate_msix_identity",
]
