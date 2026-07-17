"""On-disk capture format: varint framing round-trips and strict failure on
truncation (a half-written capture must never silently train a model)."""

from pathlib import Path

import numpy as np
import pytest

from skysentry_ml import windows_io
from skysentry_ml.features import NUM_CHANNELS
from skysentry_ml.gen.skysentry.v1 import telemetry_pb2 as pb


def make_window(seq: int, rows: int = 64) -> pb.Window:
    w = pb.Window()
    w.seq = seq
    w.t_start = seq * 1.6
    w.t_end = seq * 1.6 + 6.4
    w.rows = rows
    w.cols = NUM_CHANNELS
    # Payload > 127 bytes so the varint prefix needs multiple bytes.
    w.values.extend(float(i % 17) for i in range(rows * NUM_CHANNELS))
    return w


def test_write_read_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "w.pb"
    original = [make_window(i) for i in range(5)]
    windows_io.write_windows(path, original)
    restored = list(windows_io.read_windows(path))
    assert len(restored) == 5
    for a, b in zip(original, restored, strict=True):
        assert a.SerializeToString() == b.SerializeToString()


def test_truncated_stream_raises(tmp_path: Path) -> None:
    path = tmp_path / "w.pb"
    windows_io.write_windows(path, [make_window(0)])
    data = path.read_bytes()
    path.write_bytes(data[:-10])
    with pytest.raises(ValueError, match="truncated"):
        list(windows_io.read_windows(path))


def test_to_array_validates_shape() -> None:
    w = make_window(0)
    del w.values[:3]
    with pytest.raises(ValueError, match="values"):
        windows_io.to_array(w)


def test_to_array_layout_is_row_major() -> None:
    w = pb.Window(rows=2, cols=NUM_CHANNELS)
    w.values.extend(float(i) for i in range(2 * NUM_CHANNELS))
    arr = windows_io.to_array(w)
    assert arr.shape == (2, NUM_CHANNELS)
    assert arr[1, 0] == NUM_CHANNELS  # second row starts after one full row


def test_load_dataset_rejects_mixed_shapes(tmp_path: Path) -> None:
    path = tmp_path / "w.pb"
    windows_io.write_windows(path, [make_window(0, rows=64), make_window(1, rows=32)])
    with pytest.raises(ValueError, match="inconsistent"):
        windows_io.load_dataset([path])


def test_load_dataset_returns_time_arrays(tmp_path: Path) -> None:
    path = tmp_path / "w.pb"
    windows_io.write_windows(path, [make_window(i) for i in range(3)])
    windows, t_start, t_end = windows_io.load_dataset([path])
    assert windows.shape == (3, 64, NUM_CHANNELS)
    assert windows.dtype == np.float32
    assert t_start.tolist() == pytest.approx([0.0, 1.6, 3.2])
    assert (t_end > t_start).all()
