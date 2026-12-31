from __future__ import annotations

import hashlib
import json
import os
import pathlib
import tempfile
import time
from unittest import mock

import pytest

from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.generator import cli, preset_sync, presets


def _write_ckpt(path: pathlib.Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _write_preset_json(
    path: pathlib.Path,
    *,
    name: str,
    version: str,
    s1_rel: str,
    s1_sha: str,
    s2_rel: str,
    s2_sha: str,
    decoding: dict[str, object] | None = None,
) -> str:
    payload = {
        "schema_version": 1,
        "name": name,
        "version": version,
        "description": f"Test {name} {version}",
        "stage1": {"models": [{"path": s1_rel, "weight": 1.0, "sha256": s1_sha}]},
        "stage2": {
            "models": [{"path": s2_rel, "weight": 1.0, "sha256": s2_sha}],
            "decoding": decoding or {},
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_infer_preset_capabilities_and_overlay_preference(
    tmp_path: pathlib.Path,
) -> None:
    champ = presets.load_preset("champion")
    champ_caps = presets.infer_preset_capabilities(champ)
    assert set(champ_caps).issubset(presets.RUNTIME_PRESET_CAPABILITIES)
    assert "accomp_hpss48" in champ_caps
    assert "drum_local_sim" in champ_caps
    assert "stage2a" in champ_caps
    assert "best_of_n" in champ_caps

    fast = presets.load_preset("fast")
    fast_caps = presets.infer_preset_capabilities(fast)
    assert set(fast_caps).issubset(presets.RUNTIME_PRESET_CAPABILITIES)
    assert "best_of_n" not in fast_caps

    bundled = tmp_path / "bundled" / "fast.json"
    overlay = tmp_path / "overlay" / "fast.json"
    _write_preset_json(
        bundled,
        name="fast",
        version="2026.12.25-old",
        s1_rel="models/s1.pt",
        s1_sha="a" * 64,
        s2_rel="models/s2.pt",
        s2_sha="b" * 64,
    )
    assert not presets.is_overlay_preset_preferred(overlay, bundled)

    # Newer dated overlay wins.
    _write_preset_json(
        overlay,
        name="fast",
        version="2026.12.27-new",
        s1_rel="models/s1.pt",
        s1_sha="a" * 64,
        s2_rel="models/s2.pt",
        s2_sha="b" * 64,
    )
    assert presets.is_overlay_preset_preferred(overlay, bundled)

    # Older dated overlay loses once bundled app upgrades past it.
    _write_preset_json(
        overlay,
        name="fast",
        version="2026.12.20-stale",
        s1_rel="models/s1.pt",
        s1_sha="a" * 64,
        s2_rel="models/s2.pt",
        s2_sha="b" * 64,
    )
    assert not presets.is_overlay_preset_preferred(overlay, bundled)

    # Same version prefers bundled.
    _write_preset_json(
        overlay,
        name="fast",
        version="2026.12.25-old",
        s1_rel="models/s1.pt",
        s1_sha="a" * 64,
        s2_rel="models/s2.pt",
        s2_sha="b" * 64,
    )
    assert not presets.is_overlay_preset_preferred(overlay, bundled)

    # Corrupt overlay safely falls back to bundled.
    overlay.write_text("{broken-json", encoding="utf-8")
    assert not presets.is_overlay_preset_preferred(overlay, bundled)

    # Overlay resolves automatically when PRESET_OVERLAY_DIR_ENV_VAR is set.
    _write_preset_json(
        overlay,
        name="fast",
        version="2026.12.28-newer",
        s1_rel="models/s1.pt",
        s1_sha="a" * 64,
        s2_rel="models/s2.pt",
        s2_sha="b" * 64,
    )
    with mock.patch.dict(
        os.environ,
        {
            presets.PRESETS_ENV_VAR: str(bundled.parent),
            presets.PRESET_OVERLAY_DIR_ENV_VAR: str(overlay.parent),
        },
        clear=True,
    ):
        resolved = presets.resolve_preset_path("fast")
        assert resolved == overlay.resolve()
        assert "fast" in presets.list_presets()


def test_sync_remote_presets_adopts_compatible_and_skips_incompatible(
    tmp_path: pathlib.Path,
) -> None:
    mirror = tmp_path / "mirror"
    app_root = tmp_path / "app"
    bundled_dir = app_root / "app" / "configs" / "generation"
    overlay_dir = app_root / "presets"

    s1_rel = "models/release/stage1/r1/best.pt"
    s2_rel = "models/release/stage2/r2/best.pt"
    s1_sha = _write_ckpt(mirror / s1_rel, b"stage1-v2")
    s2_sha = _write_ckpt(mirror / s2_rel, b"stage2-v2")

    # Bundled fast is older (2026.12.25); bundled champion is already up to date.
    _write_preset_json(
        bundled_dir / "fast.json",
        name="fast",
        version="2026.12.25-old-fast",
        s1_rel="models/old_s1.pt",
        s1_sha="1" * 64,
        s2_rel="models/old_s2.pt",
        s2_sha="2" * 64,
    )
    _write_preset_json(
        bundled_dir / "champion.json",
        name="champion",
        version="2026.12.27-champ",
        s1_rel=s1_rel,
        s1_sha=s1_sha,
        s2_rel=s2_rel,
        s2_sha=s2_sha,
    )

    # Mirror publishes newer compatible fast + future incompatible champion + stale overlay test.
    fast_asset = preset_sync.preset_release_asset_name("fast")
    fast_sha = _write_preset_json(
        mirror / fast_asset,
        name="fast",
        version="2026.12.27-new-fast",
        s1_rel=s1_rel,
        s1_sha=s1_sha,
        s2_rel=s2_rel,
        s2_sha=s2_sha,
    )
    champ_asset = preset_sync.preset_release_asset_name("champion")
    champ_sha = _write_preset_json(
        mirror / champ_asset,
        name="champion",
        version="2027.01.01-future",
        s1_rel=s1_rel,
        s1_sha=s1_sha,
        s2_rel=s2_rel,
        s2_sha=s2_sha,
    )
    (mirror / preset_sync.WEIGHTS_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "presets": {
                    "fast": {
                        "version": "2026.12.27-new-fast",
                        "asset_name": fast_asset,
                        "sha256": fast_sha,
                        "required_capabilities": ["stage1_48f"],
                    },
                    "champion": {
                        "version": "2027.01.01-future",
                        "asset_name": champ_asset,
                        "sha256": champ_sha,
                        "required_capabilities": ["future_v9_feature"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    with mock.patch.dict(os.environ, {}, clear=True):
        res = desktop_launch.refresh_remote_presets(
            app_root, base_url=mirror.as_uri(), force=True
        )
    assert res.updated_presets == ("fast",)
    assert res.incompatible_presets == ("champion",)
    assert (overlay_dir / "fast.json").is_file()
    assert not (overlay_dir / "champion.json").exists()

    # Subsequent call within TTL returns cached state without network I/O.
    with mock.patch.dict(os.environ, {}, clear=True):
        cached = preset_sync.sync_remote_presets(
            overlay_dir=overlay_dir,
            bundled_presets_dir=bundled_dir,
            base_url=mirror.as_uri(),
            ttl_sec=900.0,
        )
    assert cached.skipped_reason == "ttl_cached"
    assert cached.incompatible_presets == ("champion",)

    # Offline mode skips cleanly without touching overlay.
    with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}, clear=True):
        off = preset_sync.sync_remote_presets(
            overlay_dir=overlay_dir,
            bundled_presets_dir=bundled_dir,
            base_url=mirror.as_uri(),
            force=True,
        )
    assert off.skipped_reason == "offline"

    # Loading preset now resolves to updated overlay and pulls new verified checkpoints.
    with mock.patch.dict(
        os.environ,
        {
            presets.APP_ROOT_ENV_VAR: str(app_root),
            presets.PRESETS_ENV_VAR: str(bundled_dir),
        },
        clear=True,
    ):
        loaded_fast = presets.load_preset("fast")
        assert loaded_fast.version == "2026.12.27-new-fast"
        downloaded = preset_sync.ensure_preset_weights(
            "fast", app_root=app_root, base_url=mirror.as_uri()
        )
    assert len(downloaded) == 2
    assert (app_root / s1_rel).read_bytes() == b"stage1-v2"
    assert (app_root / s2_rel).read_bytes() == b"stage2-v2"

    # Bad SHA-256 in manifest rejects update without writing corrupt overlay.
    (mirror / preset_sync.WEIGHTS_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "presets": {
                    "fast": {
                        "version": "2026.12.29-tampered",
                        "asset_name": fast_asset,
                        "sha256": "0" * 64,
                        "required_capabilities": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with mock.patch.dict(os.environ, {}, clear=True):
        bad = preset_sync.sync_remote_presets(
            overlay_dir=overlay_dir,
            bundled_presets_dir=bundled_dir,
            base_url=mirror.as_uri(),
            force=True,
        )
    assert bad.updated_presets == ()
    assert (
        presets.load_preset(overlay_dir / "fast.json").version == "2026.12.27-new-fast"
    )


def test_cli_preset_auto_downloads_missing_weights_and_respects_offline(
    tmp_path: pathlib.Path,
) -> None:
    mirror = tmp_path / "mirror"
    app_root = tmp_path / "cli_root"
    pdir = app_root / "configs" / "generation"
    s1_rel = "models/release/stage1/s1/best.pt"
    s2_rel = "models/release/stage2/s2/best.pt"
    s1_sha = _write_ckpt(mirror / s1_rel, b"cli-s1-bytes")
    s2_sha = _write_ckpt(mirror / s2_rel, b"cli-s2-bytes")
    _write_preset_json(
        pdir / "fast.json",
        name="fast",
        version="2026.12.27-cli-fast",
        s1_rel=s1_rel,
        s1_sha=s1_sha,
        s2_rel=s2_rel,
        s2_sha=s2_sha,
    )

    # With auto_download=True, missing checkpoints download automatically from mirror.
    env = {
        presets.APP_ROOT_ENV_VAR: str(app_root),
        presets.PRESETS_ENV_VAR: str(pdir),
        preset_sync.WEIGHTS_BASE_URL_ENV_VAR: mirror.as_uri(),
        preset_sync.AUTO_UPDATE_PRESETS_ENV_VAR: "0",
    }
    with mock.patch.dict(os.environ, env, clear=True):
        loaded = preset_sync.ensure_cli_preset_ready("fast", auto_download=True)
    assert loaded.version == "2026.12.27-cli-fast"
    assert (app_root / s1_rel).read_bytes() == b"cli-s1-bytes"
    assert (app_root / s2_rel).read_bytes() == b"cli-s2-bytes"

    # In a fresh root under HF_HUB_OFFLINE=1, CLI fails closed without downloading.
    offline_root = tmp_path / "offline_root"
    offline_pdir = offline_root / "configs" / "generation"
    _write_preset_json(
        offline_pdir / "fast.json",
        name="fast",
        version="2026.12.27-cli-fast",
        s1_rel=s1_rel,
        s1_sha=s1_sha,
        s2_rel=s2_rel,
        s2_sha=s2_sha,
    )
    offline_env = {
        presets.APP_ROOT_ENV_VAR: str(offline_root),
        presets.PRESETS_ENV_VAR: str(offline_pdir),
        preset_sync.WEIGHTS_BASE_URL_ENV_VAR: mirror.as_uri(),
        "HF_HUB_OFFLINE": "1",
    }
    with (
        mock.patch.dict(os.environ, offline_env, clear=True),
        pytest.raises(SystemExit),
    ):
        cli.main(
            [
                "--audio_path",
                "song.ogg",
                "--output_file",
                str(tmp_path / "out.sm"),
                "--preset",
                "fast",
            ]
        )
    assert not (offline_root / s1_rel).exists()

    # Check --no-auto_download_preset flag parses properly.
    ns = cli.PARSER.parse_args(
        [
            "--audio_path",
            "song.ogg",
            "--output_file",
            "out.sm",
            "--no-auto_download_preset",
        ]
    )
    assert ns.auto_download_preset is False


def test_sync_remote_presets_prunes_stale_overlay_when_bundled_catches_up(
    tmp_path: pathlib.Path,
) -> None:
    mirror = tmp_path / "mirror"
    bundled_dir = tmp_path / "bundled"
    overlay_dir = tmp_path / "overlay"
    s1_sha = _write_ckpt(mirror / "models/s1.pt", b"s1")
    s2_sha = _write_ckpt(mirror / "models/s2.pt", b"s2")
    _write_preset_json(
        bundled_dir / "fast.json",
        name="fast",
        version="2026.12.28-bundled-newer",
        s1_rel="models/s1.pt",
        s1_sha=s1_sha,
        s2_rel="models/s2.pt",
        s2_sha=s2_sha,
    )
    _write_preset_json(
        overlay_dir / "fast.json",
        name="fast",
        version="2026.12.27-stale-overlay",
        s1_rel="models/s1.pt",
        s1_sha=s1_sha,
        s2_rel="models/s2.pt",
        s2_sha=s2_sha,
    )
    fast_asset = preset_sync.preset_release_asset_name("fast")
    fast_sha = _write_preset_json(
        mirror / fast_asset,
        name="fast",
        version="2026.12.27-stale-overlay",
        s1_rel="models/s1.pt",
        s1_sha=s1_sha,
        s2_rel="models/s2.pt",
        s2_sha=s2_sha,
    )
    (mirror / preset_sync.WEIGHTS_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "presets": {
                    "fast": {
                        "version": "2026.12.27-stale-overlay",
                        "asset_name": fast_asset,
                        "sha256": fast_sha,
                        "required_capabilities": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with mock.patch.dict(os.environ, {}, clear=True):
        res = preset_sync.sync_remote_presets(
            overlay_dir=overlay_dir,
            bundled_presets_dir=bundled_dir,
            base_url=mirror.as_uri(),
            force=True,
        )
    assert res.updated_presets == ()
    assert not (overlay_dir / "fast.json").exists()
    state = preset_sync.read_sync_state(overlay_dir)
    assert state["checked_at"] <= time.time() + 1.0


def test_preset_sync_validation_and_error_guards() -> None:
    with pytest.raises(ValueError, match="Unsafe preset name"):
        preset_sync.preset_release_asset_name("../evil")
    with pytest.raises(ValueError, match="Unsupported download URL scheme"):
        preset_sync.validate_download_url("ftp://example.com/a.pt")
    with pytest.raises(ValueError, match="missing host"):
        preset_sync.validate_download_url("https:///a.pt")
    with pytest.raises(ValueError, match="Remote file://"):
        preset_sync.validate_download_url("file://remote-host/share/a.pt")
    assert preset_sync.resolve_weights_base_url("off") is None
    assert (
        preset_sync.resolve_weights_base_url(manifest_url="https://example.com/weights")
        == "https://example.com/weights"
    )
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        tempfile.TemporaryDirectory() as tmp,
    ):
        tmp_p = pathlib.Path(tmp)
        missing_mirror = tmp_p / "no_mirror"
        res = preset_sync.sync_remote_presets(
            overlay_dir=tmp_p / "ov",
            base_url=missing_mirror.as_uri(),
            force=True,
        )
        assert res.skipped_reason == "fetch_failed"
        assert (
            preset_sync.sync_remote_presets(
                overlay_dir=tmp_p / "ov", base_url="ftp://bad.example", force=True
            ).skipped_reason
            == "invalid_url"
        )
        assert (
            preset_sync.sync_remote_presets(
                overlay_dir=tmp_p / "ov", base_url="off", force=True
            ).skipped_reason
            == "disabled"
        )

        # Manifest without presets key records sync state cleanly.
        empty_mirror = tmp_p / "empty_mirror"
        empty_mirror.mkdir()
        (empty_mirror / preset_sync.WEIGHTS_MANIFEST_FILENAME).write_text(
            json.dumps({"schema_version": 1, "assets": []}), encoding="utf-8"
        )
        ov2 = tmp_p / "ov2"
        no_presets = preset_sync.sync_remote_presets(
            overlay_dir=ov2, base_url=empty_mirror.as_uri(), force=True
        )
        assert no_presets.skipped_reason == "no_presets_in_manifest"
        assert preset_sync.read_sync_state(ov2)["updated_presets"] == []

        # Corrupt sync state file returns empty dict safely.
        (ov2 / preset_sync.SYNC_STATE_FILENAME).write_text("{bad", encoding="utf-8")
        assert preset_sync.read_sync_state(ov2) == {}

        # Non-object manifest fails soft.
        (empty_mirror / preset_sync.WEIGHTS_MANIFEST_FILENAME).write_text(
            "[]", encoding="utf-8"
        )
        assert (
            preset_sync.sync_remote_presets(
                overlay_dir=ov2, base_url=empty_mirror.as_uri(), force=True
            ).skipped_reason
            == "fetch_failed"
        )

        # Unsafe asset name and already-synced overlay version are skipped cleanly.
        (empty_mirror / preset_sync.WEIGHTS_MANIFEST_FILENAME).write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "presets": {
                        "../bad": {"version": "v1", "asset_name": "a.json"},
                        "fast": {
                            "version": "2026.12.28-x",
                            "asset_name": "../escape.json",
                            "sha256": "a" * 64,
                            "required_capabilities": [],
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        unsafe_res = preset_sync.sync_remote_presets(
            overlay_dir=ov2,
            bundled_presets_dir=tmp_p / "empty_bundled",
            base_url=empty_mirror.as_uri(),
            force=True,
        )
        assert unsafe_res.updated_presets == ()


def test_installed_non_git_cli_uses_cache_overlay_and_weights_root(
    tmp_path: pathlib.Path,
) -> None:
    mirror = tmp_path / "mirror"
    fake_repo = tmp_path / "site_packages_root"
    bundled_dir = fake_repo / "configs" / "generation"
    cache_dir = tmp_path / "xdg_cache"

    s1_rel = "models/release/stage1/s1/best.pt"
    s2_rel = "models/release/stage2/s2/best.pt"
    s1_sha = _write_ckpt(mirror / s1_rel, b"pip-s1")
    s2_sha = _write_ckpt(mirror / s2_rel, b"pip-s2")

    _write_preset_json(
        bundled_dir / "fast.json",
        name="fast",
        version="2026.12.25-old",
        s1_rel="models/old1.pt",
        s1_sha="1" * 64,
        s2_rel="models/old2.pt",
        s2_sha="2" * 64,
    )
    fast_asset = preset_sync.preset_release_asset_name("fast")
    fast_sha = _write_preset_json(
        mirror / fast_asset,
        name="fast",
        version="2026.12.27-new",
        s1_rel=s1_rel,
        s1_sha=s1_sha,
        s2_rel=s2_rel,
        s2_sha=s2_sha,
    )
    (mirror / preset_sync.WEIGHTS_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "presets": {
                    "fast": {
                        "version": "2026.12.27-new",
                        "asset_name": fast_asset,
                        "sha256": fast_sha,
                        "required_capabilities": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    env = {
        preset_sync.WEIGHTS_BASE_URL_ENV_VAR: mirror.as_uri(),
        "STEPCOVNET_CACHE_DIR": str(cache_dir),
    }
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(presets, "repo_root", return_value=fake_repo, autospec=True),
    ):
        loaded = preset_sync.ensure_cli_preset_ready("fast", auto_download=True)
        assert loaded.version == "2026.12.27-new"
        assert (cache_dir / s1_rel).read_bytes() == b"pip-s1"
        assert (cache_dir / "presets" / "fast.json").is_file()
        # Does not pollute process env with PRESET_OVERLAY_DIR_ENV_VAR.
        assert presets.PRESET_OVERLAY_DIR_ENV_VAR not in os.environ
