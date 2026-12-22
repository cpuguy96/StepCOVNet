from __future__ import annotations

import dataclasses
import enum
import pathlib
import tempfile
import unittest

from stepcovnet.core import serde as _serde


class _Mode(enum.StrEnum):
    FAST = "fast"
    EXACT = "exact"


@dataclasses.dataclass
class _SimpleCfg(_serde.DictSerializableMixin):
    name: str
    count: int = 1


@dataclasses.dataclass
class _InnerCfg(_serde.DataclassConfigMixin):
    mode: _Mode = _Mode.FAST
    pairs: tuple[tuple[str, str], ...] = ()
    fixed_pair: tuple[int, int] = (4, 8)
    opt_ratio: float | None = None
    out_path: pathlib.Path | None = None


@dataclasses.dataclass
class _NestedPlain:
    tag: str


@dataclasses.dataclass
class _OuterCfg(_serde.DataclassConfigMixin):
    inner: _InnerCfg
    floats: tuple[float, ...] = ()
    labels: tuple[str, ...] = ()
    meta: dict[str, str] = dataclasses.field(default_factory=dict)
    fixed_floats: tuple[float, float] = (1.0, 2.0)
    fixed_strs: tuple[str, str] = ("x", "y")
    mixed: tuple[int, str] = (1, "a")
    raw_bytes: tuple[bytes, ...] = ()
    union_val: int | str | None = None
    plain: _NestedPlain | None = None


class SerdeTest(unittest.TestCase):
    def test_dict_serializable_mixin_roundtrip(self) -> None:
        item = _SimpleCfg.from_dict({"name": "demo", "count": 3})
        self.assertEqual(item.as_dict(), {"name": "demo", "count": 3})

    def test_dataclass_config_roundtrip_and_type_coercion(self) -> None:
        raw = {
            "inner": {
                "mode": "exact",
                "pairs": [["a.json", "/root_a"]],
                "fixed_pair": [16, 32],
                "opt_ratio": None,
                "out_path": "tmp/out.json",
            },
            "floats": [1, 2.5],
            "labels": ["alpha", "beta"],
        }
        cfg = _OuterCfg.from_dict(raw)
        self.assertEqual(cfg.inner.mode, _Mode.EXACT)
        self.assertEqual(cfg.inner.pairs, (("a.json", "/root_a"),))
        self.assertEqual(cfg.inner.fixed_pair, (16, 32))
        self.assertIsNone(cfg.inner.opt_ratio)
        self.assertEqual(cfg.floats, (1.0, 2.5))
        self.assertEqual(cfg.labels, ("alpha", "beta"))

        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "nested" / "cfg.json"
            cfg.inner.out_path = path
            cfg.to_json(path)
            loaded = _OuterCfg.from_json(path)
            self.assertEqual(loaded.inner.mode, _Mode.EXACT)
            self.assertEqual(loaded.inner.pairs, (("a.json", "/root_a"),))

    def test_load_versioned_json_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            missing_ver = root / "missing.json"
            _serde.save_json(missing_ver, {"a": 1})
            with self.assertRaisesRegex(ValueError, "missing schema_version"):
                _serde.load_versioned_json(missing_ver, 1, label="manifest.json")

            wrong_ver = root / "wrong.json"
            _serde.save_json(wrong_ver, {"schema_version": 2})
            with self.assertRaisesRegex(ValueError, "unsupported schema_version 2"):
                _serde.load_versioned_json(wrong_ver, 1)

            valid = root / "valid.json"
            _serde.save_json(valid, {"schema_version": 1, "ok": True})
            self.assertEqual(_serde.load_versioned_json(valid, 1)["ok"], True)

    def test_validators_and_normalizers(self) -> None:
        _serde.require_ge("x", 1, 1)
        _serde.require_gt("x", 1.5, 1.0)
        _serde.require_in_range("p", 0.0, 0.0, 1.0)
        _serde.require_in_range("p", 1.0, 0.0, 1.0, inclusive_high=True)
        _serde.require_choice("m", "a", ("a", "b"))
        _serde.require_npy_suffix("s", ".mert.npy")

        with self.assertRaises(ValueError):
            _serde.require_ge("x", 0, 1)
        with self.assertRaises(ValueError):
            _serde.require_gt("x", 0.0, 0.0)
        with self.assertRaises(ValueError):
            _serde.require_in_range("p", 1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            _serde.require_choice("m", "c", ("a", "b"))
        with self.assertRaises(ValueError):
            _serde.require_npy_suffix("s", "mert.pt")

        self.assertEqual(
            _serde.strip_strs([" A ", "", "b"], lower=True, as_tuple=True),
            ("a", "b"),
        )
        self.assertEqual(
            _serde.normalize_extra_sources([[" a.json ", " root "]], as_tuples=True),
            (("a.json", "root"),),
        )
        with self.assertRaises(ValueError):
            _serde.normalize_extra_sources([("a.json", "")], require_nonempty_root=True)
        with self.assertRaises(ValueError):
            _serde.normalize_extra_sources(["bad_str"])

        raw_extra = {
            "inner": {"pairs": [["a", "b"]]},
            "meta": {"k": "v"},
            "fixed_floats": [3, 4],
            "fixed_strs": [1, 2],
            "mixed": [5, "z"],
            "raw_bytes": [b"a"],
            "union_val": "hello",
            "ignored_unknown_key": 99,
        }
        parsed = _OuterCfg.from_dict(raw_extra)
        parsed.plain = _NestedPlain(tag="t")
        dumped = parsed.as_dict()
        self.assertEqual(dumped["meta"], {"k": "v"})
        self.assertEqual(dumped["plain"], {"tag": "t"})
        self.assertEqual(parsed.fixed_floats, (3.0, 4.0))
        self.assertEqual(parsed.fixed_strs, ("1", "2"))
        self.assertEqual(parsed.mixed, [5, "z"])
        self.assertEqual(parsed.union_val, "hello")
        with self.assertRaises(ValueError):
            _OuterCfg.from_dict({"inner": {"pairs": ["not_a_pair"]}})


if __name__ == "__main__":
    unittest.main()
