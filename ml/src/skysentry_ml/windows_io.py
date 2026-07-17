"""Read/write varint length-delimited protobuf `Window` streams.

This is the on-disk capture format written by `skysentry-core --dump-windows`
(prost's `encode_length_delimited`): each record is a base-128 varint byte
length followed by the encoded message - the standard protobuf framing for
streams of messages. The reader is deliberately strict: a truncated tail is
an error, not a silent partial read.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

from skysentry_ml.features import NUM_CHANNELS
from skysentry_ml.gen.skysentry.v1 import telemetry_pb2 as pb


def _read_varint(f: BinaryIO) -> int | None:
    """Read one LEB128 varint; None at clean EOF; ValueError mid-stream."""
    shift = 0
    value = 0
    while True:
        byte = f.read(1)
        if not byte:
            if shift == 0:
                return None
            raise ValueError("truncated varint at end of stream")
        b = byte[0]
        value |= (b & 0x7F) << shift
        if not b & 0x80:
            return value
        shift += 7
        if shift > 63:
            raise ValueError("varint too long (corrupt stream)")


def _write_varint(f: BinaryIO, value: int) -> None:
    while True:
        bits = value & 0x7F
        value >>= 7
        if value:
            f.write(bytes([bits | 0x80]))
        else:
            f.write(bytes([bits]))
            return


def read_windows(path: Path) -> Iterator[pb.Window]:
    with path.open("rb") as f:
        while True:
            length = _read_varint(f)
            if length is None:
                return
            payload = f.read(length)
            if len(payload) != length:
                raise ValueError(f"{path}: truncated record (want {length} bytes)")
            window = pb.Window()
            window.ParseFromString(payload)
            yield window


def write_windows(path: Path, windows: Iterable[pb.Window]) -> None:
    with path.open("wb") as f:
        for w in windows:
            payload = w.SerializeToString()
            _write_varint(f, len(payload))
            f.write(payload)


def to_array(window: pb.Window) -> NDArray[np.float32]:
    """Decode one Window into a (rows, cols) array, validating its shape."""
    if window.cols != NUM_CHANNELS:
        raise ValueError(f"window has {window.cols} channels, expected {NUM_CHANNELS}")
    if window.rows * window.cols != len(window.values):
        raise ValueError(
            f"window seq={window.seq}: {window.rows}x{window.cols} != {len(window.values)} values"
        )
    return np.asarray(window.values, dtype=np.float32).reshape(window.rows, window.cols)


def load_dataset(
    paths: Iterable[Path],
) -> tuple[NDArray[np.float32], NDArray[np.float64], NDArray[np.float64]]:
    """Load capture files -> (windows [n,rows,cols], t_start [n], t_end [n]).

    All windows must share one shape (they do, by construction: one service
    configuration produced them).
    """
    arrays: list[NDArray[np.float32]] = []
    t_start: list[float] = []
    t_end: list[float] = []
    for path in paths:
        for w in read_windows(path):
            arrays.append(to_array(w))
            t_start.append(w.t_start)
            t_end.append(w.t_end)
    if not arrays:
        raise ValueError("no windows found in capture files")
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"inconsistent window shapes in captures: {sorted(shapes)}")
    return np.stack(arrays), np.asarray(t_start), np.asarray(t_end)
