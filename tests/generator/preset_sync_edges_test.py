from __future__ import annotations

import hashlib
import http.server
import json
import os
import pathlib
import threading
import time
import urllib.error
from unittest import mock

import pytest

from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.generator import cli, preset_sync, presets
from tests.generator.preset_sync_test import _write_ckpt, _write_preset_json


def test_git_checkout_skips_overlay_and_explicit_app_root_reads_overlay(
    tmp_path: pathlib.Path,
) -> None:
    git_repo = tmp_path / "git_checkout"
    (git_repo / ".git").mkdir(parents=True)
    (git_repo / "configs" / "generation").mkdir(parents=True)
    with mock.patch.dict(os.environ, {}, clear=True):
        assert presets.get_preset_overlay_dir(git_repo) is None
        res = desktop_launch.refresh_remote_presets(
            git_repo, base_url=tmp_path.as_uri(), force=True
        )
        assert res.skipped_reason == "git_checkout"
        assert not (git_repo / "presets").exists()

    # Explicit app_root without STEPCOVNET_APP_ROOT in env reads overlay consistently.
    app_root = tmp_path / "portable_explicit"
    bundled = app_root / "app" / "configs" / "generation"
    overlay = app_root / "presets"
    s1_sha = _write_ckpt(app_root / "models/s1.pt", b"s1")
    s2_sha = _write_ckpt(app_root / "models/s2.pt", b"s2")
    _write_preset_json(
        bundled / "fast.json",
        name="fast",
        version="2026.12.25-old",
        s1_rel="models/old1.pt",
        s1_sha="1" * 64,
        s2_rel="models/old2.pt",
        s2_sha="2" * 64,
    )
    _write_preset_json(
        overlay / "fast.json",
        name="fast",
        version="2026.12.28-new",
        s1_rel="models/s1.pt",
        s1_sha=s1_sha,
        s2_rel="models/s2.pt",
        s2_sha=s2_sha,
    )
    with mock.patch.dict(
        os.environ, {presets.PRESETS_ENV_VAR: str(bundled)}, clear=True
    ):
        loaded = presets.load_preset("fast", app_root=app_root)
        assert loaded.version == "2026.12.28-new"
        items = preset_sync.collect_preset_download_items(
            "fast", base_url=tmp_path.as_uri(), app_root=app_root
        )
        assert [i.rel_path for i in items] == ["models/s1.pt", "models/s2.pt"]


def test_sync_rejects_identity_mismatch_corrupt_state_and_readonly_dir(
    tmp_path: pathlib.Path,
) -> None:
    mirror = tmp_path / "mirror"
    bundled = tmp_path / "bundled"
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / preset_sync.SYNC_STATE_FILENAME).write_text(
        json.dumps({"checked_at": "not-a-float"}), encoding="utf-8"
    )
    s1_sha = _write_ckpt(mirror / "models/s1.pt", b"s1")
    s2_sha = _write_ckpt(mirror / "models/s2.pt", b"s2")
    # Downloaded preset claims wrong name/version vs manifest entry.
    bad_asset = preset_sync.preset_release_asset_name("fast")
    bad_sha = _write_preset_json(
        mirror / bad_asset,
        name="other_name",
        version="2026.12.28-wrong",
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
                        "version": "2026.12.28-expected",
                        "asset_name": bad_asset,
                        "sha256": bad_sha,
                        "required_capabilities": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with mock.patch.dict(os.environ, {}, clear=True):
        res = preset_sync.sync_remote_presets(
            overlay_dir=overlay,
            bundled_presets_dir=bundled,
            base_url=mirror.as_uri(),
            force=False,
        )
    assert res.updated_presets == ()
    assert not (overlay / "fast.json").exists()

    # NUL byte rejected in preset_release_asset_name.
    with pytest.raises(ValueError, match="Unsafe preset name"):
        preset_sync.preset_release_asset_name("fast\x00evil")

    # --no-auto_download_preset in cli.main prevents downloading missing weights.
    no_dl_root = tmp_path / "no_dl_root"
    no_dl_pdir = no_dl_root / "configs" / "generation"
    _write_preset_json(
        no_dl_pdir / "fast.json",
        name="fast",
        version="2026.12.27-nodl",
        s1_rel="models/s1.pt",
        s1_sha=s1_sha,
        s2_rel="models/s2.pt",
        s2_sha=s2_sha,
    )
    with (
        mock.patch.dict(
            os.environ,
            {
                presets.APP_ROOT_ENV_VAR: str(no_dl_root),
                presets.PRESETS_ENV_VAR: str(no_dl_pdir),
                preset_sync.WEIGHTS_BASE_URL_ENV_VAR: mirror.as_uri(),
            },
            clear=True,
        ),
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
                "--no-auto_download_preset",
            ]
        )
    assert not (no_dl_root / "models/s1.pt").exists()

    # Missing --output_file/--output_dir fails BEFORE attempting any preset download.
    with (
        mock.patch.dict(
            os.environ,
            {
                presets.APP_ROOT_ENV_VAR: str(no_dl_root),
                presets.PRESETS_ENV_VAR: str(no_dl_pdir),
                preset_sync.WEIGHTS_BASE_URL_ENV_VAR: mirror.as_uri(),
            },
            clear=True,
        ),
        pytest.raises(SystemExit),
    ):
        cli.main(["--audio_path", "song.ogg", "--preset", "fast"])
    assert not (no_dl_root / "models/s1.pt").exists()

    # Invalid scalar flag and single-model + ensemble-only flag conflicts fail BEFORE download.
    for bad_argv in (
        [
            "--audio_path",
            "song.ogg",
            "--output_file",
            str(tmp_path / "out.sm"),
            "--preset",
            "fast",
            "--selection_best_of_n",
            "0",
        ],
        [
            "--audio_path",
            "song.ogg",
            "--output_file",
            str(tmp_path / "out.sm"),
            "--preset",
            "fast",
            "--onset_model_path",
            "a.pt",
            "--onset_weights",
            "1.0",
        ],
        [
            "--audio_path",
            "song.ogg",
            "--output_file",
            str(tmp_path / "out.sm"),
            "--preset",
            "fast",
            "--onset_model_path",
            "a.pt",
            "--onset_hold_weights",
            "1.0",
        ],
        [
            "--audio_path",
            "song.ogg",
            "--output_file",
            str(tmp_path / "out.sm"),
            "--preset",
            "fast",
            "--onset_model_path",
            "a.pt",
            "--onset_jump_weights",
            "1.0",
        ],
        [
            "--audio_path",
            "song.ogg",
            "--output_file",
            str(tmp_path / "out.sm"),
            "--preset",
            "fast",
            "--onset_model_path",
            "a.pt",
            "--onset_intro_weights",
            "1.0",
        ],
        [
            "--audio_path",
            "song.ogg",
            "--output_file",
            str(tmp_path / "out.sm"),
            "--preset",
            "fast",
            "--arrow_model_path",
            "a.pt",
            "--arrow_meta_stacker_path",
            "m.pt",
        ],
    ):
        with (
            mock.patch.dict(
                os.environ,
                {
                    presets.APP_ROOT_ENV_VAR: str(no_dl_root),
                    presets.PRESETS_ENV_VAR: str(no_dl_pdir),
                    preset_sync.WEIGHTS_BASE_URL_ENV_VAR: mirror.as_uri(),
                },
                clear=True,
            ),
            pytest.raises(SystemExit),
        ):
            cli.main(bad_argv)
        assert not (no_dl_root / "models/s1.pt").exists()


def test_app_root_bundled_resolution_cli_list_and_desktop_check_overlay(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    app_root = tmp_path / "portable_bundle"
    bundled_dir = app_root / "app" / "configs" / "generation"
    overlay_dir = app_root / "presets"
    s1_old = _write_ckpt(app_root / "models/old_s1.pt", b"old1")
    s2_old = _write_ckpt(app_root / "models/old_s2.pt", b"old2")
    s1_new = _write_ckpt(app_root / "models/new_s1.pt", b"new1")
    s2_new = _write_ckpt(app_root / "models/new_s2.pt", b"new2")
    _write_preset_json(
        bundled_dir / "fast.json",
        name="fast",
        version="2026.12.25-bundled",
        s1_rel="models/old_s1.pt",
        s1_sha=s1_old,
        s2_rel="models/old_s2.pt",
        s2_sha=s2_old,
    )
    _write_preset_json(
        overlay_dir / "fast.json",
        name="fast",
        version="2026.12.28-overlay",
        s1_rel="models/new_s1.pt",
        s1_sha=s1_new,
        s2_rel="models/new_s2.pt",
        s2_sha=s2_new,
    )

    # presets.list_presets / load_preset resolve <app_root>/app/configs/generation + overlay.
    with mock.patch.dict(os.environ, {}, clear=True):
        assert presets.list_presets(app_root=app_root) == ["fast"]
        loaded = presets.load_preset("fast", app_root=app_root)
        assert loaded.version == "2026.12.28-overlay"

        # desktop_launch --check honors <app_root>/presets overlay readiness.
        rc = desktop_launch.main(
            ["--app-root", str(app_root), "--preset", "fast", "--check"]
        )
        assert rc == 0
        check_out = capsys.readouterr().out
        assert "checkpoints ready: True" in check_out

        # Remove new overlay checkpoint -> --check now reports ready: False even though old exists.
        (app_root / "models/new_s1.pt").unlink()
        rc2 = desktop_launch.main(
            ["--app-root", str(app_root), "--preset", "fast", "--check"]
        )
        assert rc2 == 0
        check_out2 = capsys.readouterr().out
        assert "checkpoints ready: False" in check_out2

    # cli --list_presets reflects the overlay preset version & missing checkpoint status.
    env = {
        presets.APP_ROOT_ENV_VAR: str(app_root),
        presets.PRESETS_ENV_VAR: str(bundled_dir),
    }
    with mock.patch.dict(os.environ, env, clear=True):
        assert cli.main(["--list_presets"]) == 0
    list_out = capsys.readouterr().out
    assert "2026.12.28-overlay" in list_out
    assert "missing checkpoints" in list_out


def test_sync_remote_presets_malformed_capability_and_state_types_fail_safe(
    tmp_path: pathlib.Path,
) -> None:
    mirror = tmp_path / "mirror"
    bundled = tmp_path / "bundled"
    overlay = tmp_path / "overlay"
    mirror.mkdir()
    bundled.mkdir()
    overlay.mkdir()

    # Corrupt non-list incompatible_presets in TTL-cached sync state does not crash.
    (overlay / preset_sync.SYNC_STATE_FILENAME).write_text(
        json.dumps({"checked_at": time.time(), "incompatible_presets": 999}),
        encoding="utf-8",
    )
    with mock.patch.dict(os.environ, {}, clear=True):
        ttl_res = preset_sync.sync_remote_presets(
            overlay_dir=overlay,
            bundled_presets_dir=bundled,
            base_url=mirror.as_uri(),
            force=False,
        )
    assert ttl_res.skipped_reason == "ttl_cached"
    assert ttl_res.incompatible_presets == ()

    # Malformed non-list required_capabilities (string or int) marks preset incompatible safely.
    (mirror / preset_sync.WEIGHTS_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "presets": {
                    "fast": {
                        "version": "2026.12.28-str-caps",
                        "asset_name": "preset--fast.json",
                        "sha256": "a" * 64,
                        "required_capabilities": "drum_local_sim",
                    },
                    "champion": {
                        "version": "2026.12.28-int-caps",
                        "asset_name": "preset--champion.json",
                        "sha256": "b" * 64,
                        "required_capabilities": 123,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    with mock.patch.dict(os.environ, {}, clear=True):
        res = preset_sync.sync_remote_presets(
            overlay_dir=overlay,
            bundled_presets_dir=bundled,
            base_url=mirror.as_uri(),
            force=True,
        )
    assert res.updated_presets == ()
    assert res.incompatible_presets == ("champion", "fast")

    # Non-finite checked_at ("inf") is ignored instead of permanently wedging TTL cache.
    (overlay / preset_sync.SYNC_STATE_FILENAME).write_text(
        json.dumps({"checked_at": "inf", "incompatible_presets": []}),
        encoding="utf-8",
    )
    with mock.patch.dict(os.environ, {}, clear=True):
        res_inf = preset_sync.sync_remote_presets(
            overlay_dir=overlay,
            bundled_presets_dir=bundled,
            base_url=mirror.as_uri(),
            force=False,
        )
    assert res_inf.skipped_reason == ""

    # Unversioned remote preset (version: "") never overwrites a versioned bundled preset.
    s1_sha = _write_ckpt(mirror / "models/s1.pt", b"s1")
    s2_sha = _write_ckpt(mirror / "models/s2.pt", b"s2")
    _write_preset_json(
        bundled / "fast.json",
        name="fast",
        version="2026.12.27-bundled",
        s1_rel="models/s1.pt",
        s1_sha=s1_sha,
        s2_rel="models/s2.pt",
        s2_sha=s2_sha,
    )
    unver_asset = preset_sync.preset_release_asset_name("fast")
    unver_sha = _write_preset_json(
        mirror / unver_asset,
        name="fast",
        version="",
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
                        "version": "",
                        "asset_name": unver_asset,
                        "sha256": unver_sha,
                        "required_capabilities": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with mock.patch.dict(os.environ, {}, clear=True):
        res_unver = preset_sync.sync_remote_presets(
            overlay_dir=overlay,
            bundled_presets_dir=bundled,
            base_url=mirror.as_uri(),
            force=True,
        )
    assert res_unver.updated_presets == ()
    assert not (overlay / "fast.json").exists()

    # Future schema_version in overlay never shadows a valid bundled preset.
    (overlay / "fast.json").write_text(
        json.dumps(
            {
                "schema_version": 99,
                "name": "fast",
                "version": "2099.01.01-future",
            }
        ),
        encoding="utf-8",
    )
    assert not presets.is_overlay_preset_preferred(
        overlay / "fast.json", bundled / "fast.json"
    )


def test_coverage_remaining_branches_for_sync_downloads_presets_and_launch(
    tmp_path: pathlib.Path,
) -> None:
    # 1. desktop_launch.refresh_remote_presets invalid_url and disabled paths.
    app_dir = tmp_path / "portable_app"
    (app_dir / "configs" / "generation").mkdir(parents=True)
    with mock.patch.dict(os.environ, {}, clear=True):
        assert (
            desktop_launch.refresh_remote_presets(
                app_dir, base_url="ftp://bad.example"
            ).skipped_reason
            == "invalid_url"
        )
        assert (
            desktop_launch.refresh_remote_presets(
                app_dir, base_url="off"
            ).skipped_reason
            == "disabled"
        )
        # resolve_bundled_presets_dir falls back to <app_root>/configs/generation.
        assert (
            presets.resolve_bundled_presets_dir(None, app_dir)
            == app_dir / "configs" / "generation"
        )

    # 2. download_file_verified max_bytes enforcement.
    src_big = tmp_path / "big.bin"
    src_big.write_bytes(b"0123456789")
    with pytest.raises(ValueError, match="exceeded 4 bytes"):
        preset_sync.download_file_verified(
            src_big.as_uri(),
            tmp_path / "out.bin",
            allow_unverified_remote=True,
            max_bytes=4,
        )

    # 3. presets.is_overlay_preset_preferred edge branches.
    ov = tmp_path / "ov.json"
    bu = tmp_path / "bu.json"
    s1_sha = _write_ckpt(tmp_path / "m/s1.pt", b"s1")
    s2_sha = _write_ckpt(tmp_path / "m/s2.pt", b"s2")
    _write_preset_json(
        ov,
        name="fast",
        version="2026.12.27-b",
        s1_rel="m/s1.pt",
        s1_sha=s1_sha,
        s2_rel="m/s2.pt",
        s2_sha=s2_sha,
    )
    assert presets.is_overlay_preset_preferred(ov, None) is True
    bu.write_text("{corrupt", encoding="utf-8")
    assert presets.is_overlay_preset_preferred(ov, bu) is True

    # Same-day revision mtime check + OSError fallback.
    _write_preset_json(
        bu,
        name="fast",
        version="2026.12.27-a",
        s1_rel="m/s1.pt",
        s1_sha=s1_sha,
        s2_rel="m/s2.pt",
        s2_sha=s2_sha,
    )
    os.utime(bu, (1000, 1000))
    os.utime(ov, (2000, 2000))
    assert presets.is_overlay_preset_preferred(ov, bu) is True
    orig_stat = pathlib.Path.stat

    def _fail_stat(
        self_p: pathlib.Path, *, follow_symlinks: bool = True
    ) -> os.stat_result:
        if self_p == ov:
            raise OSError("stat failed")
        return orig_stat(self_p, follow_symlinks=follow_symlinks)

    with mock.patch.object(pathlib.Path, "stat", side_effect=_fail_stat, autospec=True):
        assert presets._is_mtime_newer_or_equal(ov, bu) is False  # noqa: SLF001

    # Legacy undated vs dated and legacy vs legacy ordering.
    _write_preset_json(
        ov,
        name="fast",
        version="v1",
        s1_rel="m/s1.pt",
        s1_sha=s1_sha,
        s2_rel="m/s2.pt",
        s2_sha=s2_sha,
    )
    assert presets.is_overlay_preset_preferred(ov, bu) is False
    _write_preset_json(
        bu,
        name="fast",
        version="v2",
        s1_rel="m/s1.pt",
        s1_sha=s1_sha,
        s2_rel="m/s2.pt",
        s2_sha=s2_sha,
    )
    assert presets.is_overlay_preset_preferred(ov, bu) is False
    _write_preset_json(
        ov,
        name="fast",
        version="v3",
        s1_rel="m/s1.pt",
        s1_sha=s1_sha,
        s2_rel="m/s2.pt",
        s2_sha=s2_sha,
    )
    os.utime(bu, (1000, 1000))
    os.utime(ov, (2000, 2000))
    assert presets.is_overlay_preset_preferred(ov, bu) is True

    # 4. preset_sync internal helpers: version ordering, _fetch_json_bounded non-dict,
    # _write_sync_state replace OSError cleanup, get_cli_weights_root MODELS_BASE_DIR.
    assert preset_sync._is_remote_version_older_or_same("2026.12.27-x", "") is False  # noqa: SLF001
    assert (
        preset_sync._is_remote_version_older_or_same("2026.12.27-a", "2026.12.27-a")  # noqa: SLF001
        is True
    )
    assert (
        preset_sync._is_remote_version_older_or_same("2026.12.27-b", "2026.12.27-a")  # noqa: SLF001
        is False
    )
    assert preset_sync._is_remote_version_older_or_same("2026.12.27-a", "v1") is False  # noqa: SLF001
    assert preset_sync._is_remote_version_older_or_same("v1", "2026.12.27-a") is True  # noqa: SLF001
    assert preset_sync._is_remote_version_older_or_same("v1", "v2") is True  # noqa: SLF001
    assert preset_sync._is_remote_version_older_or_same("v2", "v1") is False  # noqa: SLF001

    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object"):
        preset_sync._fetch_json_bounded(list_json.as_uri(), timeout_sec=5.0)  # noqa: SLF001

    oversized_json = tmp_path / "oversized.json"
    oversized_json.write_bytes(b" " * (2 * 1024 * 1024 + 16))
    with pytest.raises(ValueError, match="exceeded size cap"):
        preset_sync._fetch_json_bounded(oversized_json.as_uri(), timeout_sec=5.0)  # noqa: SLF001

    state_dir = tmp_path / "state_replace_fail"
    state_dir.mkdir()
    with mock.patch.object(
        pathlib.Path, "replace", side_effect=OSError("replace denied"), autospec=True
    ):
        preset_sync._write_sync_state(state_dir, {"checked_at": 1.0})  # noqa: SLF001
    assert list(state_dir.glob(".preset_sync_state.*.tmp")) == []

    custom_models = tmp_path / "custom_models_base"
    with mock.patch.dict(
        os.environ, {presets.MODELS_BASE_DIR_ENV_VAR: str(custom_models)}, clear=True
    ):
        assert preset_sync.get_cli_weights_root() == custom_models.resolve()

    # 5. sync_remote_presets manifest filtering, corrupt bundled/overlay recovery,
    # missing required_capabilities (None), remote HTTP unhashed skip/reject, and
    # inferred-capability rejection after download.
    mirror2 = tmp_path / "mirror2"
    bundled2 = tmp_path / "bundled2"
    overlay2 = tmp_path / "overlay2"
    mirror2.mkdir()
    bundled2.mkdir()
    overlay2.mkdir()
    (bundled2 / "fast.json").write_text("{corrupt", encoding="utf-8")
    (overlay2 / "fast.json").write_text("{corrupt", encoding="utf-8")
    f_asset = preset_sync.preset_release_asset_name("fast")
    f_sha = _write_preset_json(
        mirror2 / f_asset,
        name="fast",
        version="2026.12.28-recovered",
        s1_rel="models/s1.pt",
        s1_sha=s1_sha,
        s2_rel="models/s2.pt",
        s2_sha=s2_sha,
    )
    incompat_asset = preset_sync.preset_release_asset_name("champion")
    incompat_sha = _write_preset_json(
        mirror2 / incompat_asset,
        name="champion",
        version="2026.12.28-inferred-cap",
        s1_rel="models/s1.pt",
        s1_sha=s1_sha,
        s2_rel="models/s2.pt",
        s2_sha=s2_sha,
        decoding={"selection_best_of_n": 4},
    )
    (mirror2 / preset_sync.WEIGHTS_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "presets": {
                    "bad_entry": "not-a-dict",
                    "default": {"version": "2026.12.28"},
                    "fast": {
                        "version": "2026.12.28-recovered",
                        "asset_name": f_asset,
                        "sha256": f_sha,
                    },
                    "champion": {
                        "version": "2026.12.28-inferred-cap",
                        "asset_name": incompat_asset,
                        "sha256": incompat_sha,
                        "required_capabilities": [],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    reduced_caps = presets.RUNTIME_PRESET_CAPABILITIES - {"best_of_n"}
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(presets, "RUNTIME_PRESET_CAPABILITIES", reduced_caps),
    ):
        res2 = preset_sync.sync_remote_presets(
            overlay_dir=overlay2,
            bundled_presets_dir=bundled2,
            base_url=mirror2.as_uri(),
            force=True,
        )
    assert res2.updated_presets == ("fast",)
    assert res2.incompatible_presets == ("champion",)

    # Forced re-sync when overlay already matches remote version is a no-op.
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(presets, "RUNTIME_PRESET_CAPABILITIES", reduced_caps),
    ):
        res2_again = preset_sync.sync_remote_presets(
            overlay_dir=overlay2,
            bundled_presets_dir=bundled2,
            base_url=mirror2.as_uri(),
            force=True,
        )
    assert res2_again.updated_presets == ()
    assert res2_again.incompatible_presets == ("champion",)

    # Remote HTTP mirror skips manifest entries without sha256 and rejects presets with unhashed ckpts.
    import functools  # noqa: PLC0415
    import http.server  # noqa: PLC0415
    import threading  # noqa: PLC0415

    http_mirror = tmp_path / "http_mirror"
    http_mirror.mkdir()
    http_overlay = tmp_path / "http_overlay"
    unhashed_json = json.dumps(
        {
            "schema_version": 1,
            "name": "fast",
            "version": "2026.12.28-unhashed",
            "description": "Unhashed",
            "stage1": {"models": [{"path": "models/s1.pt", "weight": 1.0}]},
            "stage2": {"models": [{"path": "models/s2.pt", "weight": 1.0}]},
        }
    ).encode("utf-8")
    unhashed_sha = hashlib.sha256(unhashed_json).hexdigest()
    (http_mirror / "preset--fast.json").write_bytes(unhashed_json)
    (http_mirror / preset_sync.WEIGHTS_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "presets": {
                    "nosha": {
                        "version": "2026.12.28-nosha",
                        "asset_name": "preset--nosha.json",
                        "sha256": "",
                        "required_capabilities": [],
                    },
                    "fast": {
                        "version": "2026.12.28-unhashed",
                        "asset_name": "preset--fast.json",
                        "sha256": unhashed_sha,
                        "required_capabilities": [],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    handler = functools.partial(_QuietHandler, directory=str(http_mirror))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    srv_thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    srv_thread.start()
    try:
        base_http = f"http://127.0.0.1:{server.server_port}"
        with mock.patch.dict(os.environ, {}, clear=True):
            res_http = preset_sync.sync_remote_presets(
                overlay_dir=http_overlay,
                bundled_presets_dir=tmp_path / "empty_bundled",
                base_url=base_http,
                force=True,
            )
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)
    assert res_http.updated_presets == ()
    assert not (http_overlay / "fast.json").exists()


def test_sync_remote_presets_blocks_http_to_file_manifest_redirect(
    tmp_path: pathlib.Path,
) -> None:
    secret_json = tmp_path / "local_manifest.json"
    secret_json.write_text('{"schema_version": 1, "presets": {}}', encoding="utf-8")
    target_uri = secret_json.as_uri()
    redirect_target = {"url": target_uri}

    class _RedirectHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            self.send_response(302)
            self.send_header("Location", redirect_target["url"])
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    srv_thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    srv_thread.start()
    try:
        base_http = f"http://127.0.0.1:{server.server_port}"
        with pytest.raises(urllib.error.HTTPError):
            preset_sync._fetch_json_bounded(  # noqa: SLF001
                f"{base_http}/weights_manifest.json", timeout_sec=5.0
            )
        redirect_target["url"] = "ftp://evil.example/weights_manifest.json"
        with pytest.raises(ValueError, match="Unsupported download URL scheme"):
            preset_sync._fetch_json_bounded(  # noqa: SLF001
                f"{base_http}/weights_manifest.json", timeout_sec=5.0
            )
        with mock.patch.dict(os.environ, {}, clear=True):
            res = preset_sync.sync_remote_presets(
                overlay_dir=tmp_path / "ov_redir",
                bundled_presets_dir=tmp_path / "empty_bundled",
                base_url=base_http,
                force=True,
            )
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=5.0)
    assert res.skipped_reason
    assert res.updated_presets == ()
