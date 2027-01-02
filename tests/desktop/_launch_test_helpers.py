from __future__ import annotations

import json
import pathlib


def _write_minimal_preset(
    presets_dir: pathlib.Path,
    *,
    name: str = "fast",
    s1_rel: str = "models/release/stage1/run_a/best.pt",
    s1_sha: str = "",
    s2_rel: str = "models/release/stage2/run_b/best.pt",
    s2_sha: str = "",
    kp_rel: str | None = "models/release/stage2a/kp/best.pt",
    kp_sha: str = "",
    s2_extra: tuple[str, str] | None = None,
    meta_rel: str | None = None,
    meta_sha: str = "",
) -> pathlib.Path:
    s2_models = [{"path": s2_rel, "weight": 1.0, "sha256": s2_sha}]
    if s2_extra is not None:
        s2_models.append({"path": s2_extra[0], "weight": 1.0, "sha256": s2_extra[1]})
    decoding: dict[str, object] = {}
    if kp_rel is not None:
        decoding["selection_kind_planner_path"] = kp_rel
    payload = {
        "schema_version": 1,
        "name": name,
        "version": "test-v1",
        "description": "Test desktop preset",
        "stage1": {
            "models": [{"path": s1_rel, "weight": 1.0, "sha256": s1_sha}],
            "threshold": 0.5,
        },
        "stage2": {
            "models": s2_models,
            "blend_mode": "probs",
            "meta_stacker_path": meta_rel,
            "meta_stacker_sha256": meta_sha,
            "kind_planner_sha256": kp_sha,
            "decoding": decoding,
        },
    }
    presets_dir.mkdir(parents=True, exist_ok=True)
    path = presets_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
