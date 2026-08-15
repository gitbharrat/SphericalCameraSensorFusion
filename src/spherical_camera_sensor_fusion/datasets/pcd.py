"""Small PCD reader for XYZ point clouds."""

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from spherical_camera_sensor_fusion.models import FloatArray

_NUMPY_TYPES = {
    ("F", 4): "<f4",
    ("F", 8): "<f8",
    ("I", 1): "i1",
    ("I", 2): "<i2",
    ("I", 4): "<i4",
    ("I", 8): "<i8",
    ("U", 1): "u1",
    ("U", 2): "<u2",
    ("U", 4): "<u4",
    ("U", 8): "<u8",
}


@dataclass(frozen=True)
class PcdHeader:
    """Fields required to decode a PCD data section."""

    fields: tuple[str, ...]
    sizes: tuple[int, ...]
    types: tuple[str, ...]
    counts: tuple[int, ...]
    point_count: int
    encoding: str


def load_xyz_pcd(path: Path) -> FloatArray:
    """Load XYZ coordinates from an ASCII or uncompressed binary PCD file."""
    with path.open("rb") as stream:
        header = _read_header(stream)
        _require_xyz(header.fields)
        if header.encoding == "binary":
            points = _read_binary(stream, header)
        elif header.encoding == "ascii":
            points = _read_ascii(stream, header)
        else:
            raise ValueError(f"unsupported PCD encoding: {header.encoding}")
    if points.shape != (header.point_count, 3):
        raise ValueError("PCD data length does not match its header")
    return points


def _read_header(stream: BinaryIO) -> PcdHeader:
    """Read PCD metadata and leave the stream at the data payload."""
    values: dict[str, list[str]] = {}
    for _ in range(100):
        raw_line = stream.readline()
        if not raw_line:
            break
        line = raw_line.decode("ascii").strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        key = parts[0].upper()
        values[key] = parts[1:]
        if key == "DATA":
            return _build_header(values)
    raise ValueError("PCD header has no DATA line")


def _build_header(values: dict[str, list[str]]) -> PcdHeader:
    """Build typed PCD metadata from header tokens."""
    fields = tuple(values.get("FIELDS", ()))
    sizes = tuple(int(value) for value in values.get("SIZE", ()))
    types = tuple(values.get("TYPE", ()))
    raw_counts = values.get("COUNT", ["1"] * len(fields))
    counts = tuple(int(value) for value in raw_counts)
    point_values = values.get("POINTS", values.get("WIDTH", ()))
    if not point_values:
        raise ValueError("PCD header has no point count")
    header = PcdHeader(
        fields=fields,
        sizes=sizes,
        types=types,
        counts=counts,
        point_count=int(point_values[0]),
        encoding=_single_value(values, "DATA").lower(),
    )
    _validate_header(header)
    return header


def _validate_header(header: PcdHeader) -> None:
    """Validate parallel PCD field metadata."""
    field_count = len(header.fields)
    if field_count == 0:
        raise ValueError("PCD header has no fields")
    if not all(len(values) == field_count for values in _field_metadata(header)):
        raise ValueError("PCD field metadata lengths do not match")
    if header.point_count < 0:
        raise ValueError("PCD point count cannot be negative")


def _field_metadata(header: PcdHeader) -> tuple[tuple[object, ...], ...]:
    """Return PCD metadata whose lengths must match the fields."""
    return header.sizes, header.types, header.counts


def _single_value(values: dict[str, list[str]], key: str) -> str:
    """Return exactly one header value."""
    items = values.get(key, ())
    if len(items) != 1:
        raise ValueError(f"PCD header field {key} must have one value")
    return items[0]


def _require_xyz(fields: tuple[str, ...]) -> None:
    """Ensure the PCD file contains Cartesian coordinates."""
    if not {"x", "y", "z"}.issubset(fields):
        raise ValueError("PCD file must contain x, y, and z fields")


def _read_binary(stream: BinaryIO, header: PcdHeader) -> FloatArray:
    """Decode an uncompressed binary PCD payload."""
    dtype = np.dtype(_dtype_fields(header))
    expected_bytes = header.point_count * dtype.itemsize
    payload = stream.read(expected_bytes)
    if len(payload) != expected_bytes:
        raise ValueError("PCD binary payload is truncated")
    records = np.frombuffer(payload, dtype=dtype, count=header.point_count)
    return _select_structured_xyz(records)


def _dtype_fields(header: PcdHeader) -> list[tuple]:
    """Build NumPy structured dtype descriptors for PCD fields."""
    descriptors = []
    for name, size, type_name, count in zip(
        header.fields,
        header.sizes,
        header.types,
        header.counts,
    ):
        numpy_type = _NUMPY_TYPES.get((type_name, size))
        if numpy_type is None:
            raise ValueError(f"unsupported PCD field type: {type_name}{size}")
        descriptor = (name, numpy_type) if count == 1 else (name, numpy_type, (count,))
        descriptors.append(descriptor)
    return descriptors


def _select_structured_xyz(records: np.ndarray) -> FloatArray:
    """Copy XYZ columns from structured records into a plain array."""
    columns = [np.asarray(records[name], dtype=np.float64) for name in ("x", "y", "z")]
    if any(column.ndim != 1 for column in columns):
        raise ValueError("x, y, and z PCD fields must have COUNT 1")
    return np.column_stack(columns)


def _read_ascii(stream: BinaryIO, header: PcdHeader) -> FloatArray:
    """Decode an ASCII PCD payload."""
    data = np.loadtxt(stream, dtype=np.float64, ndmin=2, max_rows=header.point_count)
    expected_columns = sum(header.counts)
    if data.shape != (header.point_count, expected_columns):
        raise ValueError("PCD ASCII payload does not match its header")
    offsets = np.cumsum((0, *header.counts[:-1]))
    indices = [int(offsets[header.fields.index(name)]) for name in ("x", "y", "z")]
    return data[:, indices]
