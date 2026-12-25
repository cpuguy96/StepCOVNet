"""Shared dataclass JSON serialization and configuration validation helpers."""

from __future__ import annotations

import dataclasses
import enum
import json
import os
import pathlib
import types
import typing
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Self, get_args, get_origin


def _to_json_value(value: Any) -> Any:
    """Recursively convert dataclass, enum, path, and sequence values for JSON."""
    if isinstance(value, DataclassConfigMixin):
        return value.as_dict()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _to_json_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, Mapping):
        return {key: _to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_value(item) for item in value]
    return value


def _coerce_tuple_value(raw: Any, type_args: tuple[Any, ...]) -> Any:
    """Coerce a serialized JSON list into the annotated tuple shape."""
    if len(type_args) == 2 and type_args[1] is Ellipsis:
        elem_type = type_args[0]
        if get_origin(elem_type) is tuple and get_args(elem_type) == (str, str):
            pairs: list[tuple[str, str]] = []
            for item in raw:
                if isinstance(item, str) or len(item) != 2:
                    raise ValueError(
                        "each pair item must be a 2-element (str, str) sequence, "
                        f"got {item!r}"
                    )
                pairs.append((str(item[0]), str(item[1])))
            return tuple(pairs)
        if elem_type in (int, float, str):
            return tuple(elem_type(item) for item in raw)
    elif all(arg is int for arg in type_args):
        return tuple(int(item) for item in raw)
    elif all(arg is float for arg in type_args):
        return tuple(float(item) for item in raw)
    elif all(arg is str for arg in type_args):
        return tuple(str(item) for item in raw)
    return raw


def _coerce_field_value(raw: Any, annotation: Any) -> Any:
    """Coerce a raw deserialized value according to a dataclass field annotation."""
    origin = get_origin(annotation)
    type_args = get_args(annotation)
    if origin is typing.Union or isinstance(annotation, types.UnionType):
        if raw is None:
            return None
        non_none = [arg for arg in type_args if arg is not type(None)]
        if len(non_none) == 1:
            return _coerce_field_value(raw, non_none[0])
        return raw
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return annotation(raw)
    if isinstance(annotation, type) and issubclass(annotation, DataclassConfigMixin):
        return annotation.from_dict(raw if raw is not None else {})
    if origin is tuple and type_args:
        return _coerce_tuple_value(raw, type_args)
    return raw


class DictSerializableMixin:
    """Simple mixin providing ``as_dict`` and ``from_dict`` for dataclasses."""

    def as_dict(self) -> dict[str, Any]:
        """Serialize dataclass fields to a dictionary.

        Returns:
            Dictionary mapping field names to serialized values.
        """
        return dataclasses.asdict(self)  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Instantiate this dataclass from a field dictionary.

        Args:
            data: Mapping of dataclass field names to values.

        Returns:
            New instance of ``cls``.
        """
        return cls(**data)


class DataclassConfigMixin:
    """Mixin providing typed JSON/dict serialization for configuration dataclasses."""

    def as_dict(self) -> dict[str, Any]:
        """Serialize config fields into JSON-compatible Python types.

        Returns:
            Nested JSON-serializable dictionary of field values.
        """
        return {
            field.name: _to_json_value(getattr(self, field.name))
            for field in dataclasses.fields(self)  # type: ignore[arg-type]
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Instantiate this config class from a mapping, coercing typed fields.

        Args:
            data: Raw configuration mapping.

        Returns:
            Validated instance of ``cls``.
        """
        type_hints = typing.get_type_hints(cls)
        kwargs: dict[str, Any] = {}
        for field in dataclasses.fields(cls):  # type: ignore[arg-type]
            if field.name in data:
                kwargs[field.name] = _coerce_field_value(
                    data[field.name], type_hints.get(field.name)
                )
        return cls(**kwargs)

    @classmethod
    def from_json(cls, path: str | os.PathLike[str]) -> Self:
        """Load and deserialize a config instance from a JSON file.

        Args:
            path: Path to the input JSON file.

        Returns:
            Instantiated config object.
        """
        with pathlib.Path(path).open(encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_json(self, path: str | os.PathLike[str]) -> None:
        """Write this config instance to disk as indented JSON.

        Args:
            path: Destination JSON file path.
        """
        save_json(path, self.as_dict())


def save_json(path: str | os.PathLike[str], payload: Any) -> pathlib.Path:
    """Write ``payload`` to ``path`` as formatted UTF-8 JSON.

    Args:
        path: Destination file path (parent directories are created as needed).
        payload: JSON-serializable object.

    Returns:
        Resolved ``pathlib.Path`` written to disk.
    """
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return out_path


def load_versioned_json(
    path: str | os.PathLike[str],
    expected_version: int,
    *,
    label: str = "",
) -> dict[str, Any]:
    """Load a JSON file and validate its ``schema_version`` field.

    Args:
        path: Path to a schema-versioned JSON file.
        expected_version: Required integer ``schema_version``.
        label: Optional human-readable label for error messages (defaults to
            ``path``).

    Returns:
        Parsed JSON dictionary.

    Raises:
        ValueError: If ``schema_version`` is missing or mismatches
            ``expected_version``.
    """
    path_obj = pathlib.Path(path)
    with path_obj.open(encoding="utf-8") as handle:
        data = json.load(handle)
    version = data.get("schema_version")
    target_label = label or str(path_obj)
    if version is None:
        raise ValueError(f"missing schema_version in {target_label}")
    if version != expected_version:
        raise ValueError(
            f"unsupported schema_version {version} in {target_label}; "
            f"expected {expected_version}"
        )
    return data


def require_ge(name: str, value: float | int, minimum: float | int) -> None:
    """Validate that ``value >= minimum``, raising ``ValueError`` otherwise.

    Args:
        name: Field name used in the error message.
        value: Numeric value to check.
        minimum: Inclusive lower bound.

    Raises:
        ValueError: If ``value < minimum``.
    """
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def require_gt(name: str, value: float | int, bound: float | int) -> None:
    """Validate that ``value > bound``, raising ``ValueError`` otherwise.

    Args:
        name: Field name used in the error message.
        value: Numeric value to check.
        bound: Exclusive lower bound.

    Raises:
        ValueError: If ``value <= bound``.
    """
    if value <= bound:
        raise ValueError(f"{name} must be > {bound}, got {value}")


def require_in_range(
    name: str,
    value: float | int,
    low: float | int,
    high: float | int,
    *,
    inclusive_high: bool = False,
) -> None:
    """Validate that ``value`` lies within ``[low, high)`` or ``[low, high]``.

    Args:
        name: Field name used in the error message.
        value: Numeric value to check.
        low: Inclusive lower bound.
        high: Upper bound.
        inclusive_high: Treat ``high`` as inclusive when True, else exclusive.

    Raises:
        ValueError: If ``value`` falls outside the interval.
    """
    in_bounds = low <= value <= high if inclusive_high else low <= value < high
    if not in_bounds:
        right_bracket = "]" if inclusive_high else ")"
        raise ValueError(
            f"{name} must be in [{low}, {high}{right_bracket}, got {value}"
        )


def require_choice(name: str, value: Any, choices: Iterable[Any]) -> None:
    """Validate that ``value`` belongs to ``choices``.

    Args:
        name: Field name used in the error message.
        value: Candidate value to check.
        choices: Allowed options.

    Raises:
        ValueError: If ``value`` is not in ``choices``.
    """
    allowed = tuple(choices)
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


def require_npy_suffix(name: str, value: str) -> None:
    """Validate that ``value`` starts with ``'.'`` and ends with ``'.npy'``.

    Args:
        name: Field name used in the error message.
        value: Filename suffix string.

    Raises:
        ValueError: If ``value`` does not have the expected ``.npy`` suffix shape.
    """
    if not value.startswith(".") or not value.endswith(".npy"):
        raise ValueError(
            f"{name} must start with '.' and end with '.npy', got {value!r}"
        )


def strip_strs(
    items: Iterable[Any],
    *,
    lower: bool = False,
    as_tuple: bool = False,
) -> Any:
    """Strip whitespace and drop empty entries from an iterable of values.

    Args:
        items: Raw elements to stringify and strip.
        lower: Lowercase non-empty items when True.
        as_tuple: Return a ``tuple`` instead of a ``list`` when True.

    Returns:
        Cleaned ``list[str]`` or ``tuple[str, ...]``.
    """
    cleaned = [
        str(item).strip().lower() if lower else str(item).strip()
        for item in items
        if str(item).strip()
    ]
    return tuple(cleaned) if as_tuple else cleaned


def normalize_extra_sources(
    items: Sequence[Any],
    *,
    as_tuples: bool = False,
    require_nonempty_root: bool = False,
) -> Any:
    """Validate and normalize ``(training_index_path, data_root)`` pairs.

    Args:
        items: Sequence of 2-element source pairs.
        as_tuples: Return a tuple of pairs when True; list of lists otherwise.
        require_nonempty_root: Require ``data_root`` to be non-empty when True.

    Returns:
        Normalized pairs matching ``as_tuples``.

    Raises:
        ValueError: If any entry is malformed or has an empty required path.
    """
    normalized: list[Any] = []
    for item in items:
        if isinstance(item, str) or len(item) != 2:
            raise ValueError(
                "each extra_sources item must be (training_index_path, data_root), "
                f"got {item!r}"
            )
        index_path = str(item[0]).strip()
        data_root = str(item[1]).strip()
        if not index_path or (require_nonempty_root and not data_root):
            raise ValueError(f"invalid extra_sources entry: {item!r}")
        normalized.append(
            (index_path, data_root) if as_tuples else [index_path, data_root]
        )
    return tuple(normalized) if as_tuples else normalized


def read_json_dict(path: pathlib.Path) -> dict[str, Any] | None:
    """Read a JSON object from ``path``, returning ``None`` on error or non-dict.

    Args:
        path: Candidate JSON file path.

    Returns:
        Parsed dictionary or ``None``.
    """
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None
