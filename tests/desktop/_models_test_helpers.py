from __future__ import annotations

import json
import pathlib


class _BadResolvePath(pathlib.Path):
    def resolve(self, strict: bool = False) -> pathlib.Path:
        raise OSError("unresolvable path")


def _write_preset(
    presets_dir: pathlib.Path,
    name: str,
    s1_rel: str,
    s1_sha: str,
    s2_rel: str,
    s2_sha: str,
    *,
    extra_s2_models: list[dict[str, object]] | None = None,
    meta_stacker_path: str | None = None,
    meta_stacker_sha256: str = "",
    kind_planner_path: str | None = None,
    kind_planner_sha256: str = "",
) -> None:
    presets_dir.mkdir(parents=True, exist_ok=True)
    s2_models: list[dict[str, object]] = [
        {"path": s2_rel, "weight": 1.0, "sha256": s2_sha}
    ]
    if extra_s2_models:
        s2_models.extend(extra_s2_models)
    stage2: dict[str, object] = {"models": s2_models}
    if meta_stacker_path:
        stage2["meta_stacker_path"] = meta_stacker_path
        stage2["meta_stacker_sha256"] = meta_stacker_sha256
    if kind_planner_path:
        stage2["decoding"] = {"selection_kind_planner_path": kind_planner_path}
        stage2["kind_planner_sha256"] = kind_planner_sha256
    payload = {
        "schema_version": 1,
        "name": name,
        "version": "v1",
        "description": "Test preset",
        "stage1": {"models": [{"path": s1_rel, "weight": 1.0, "sha256": s1_sha}]},
        "stage2": stage2,
    }
    (presets_dir / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
