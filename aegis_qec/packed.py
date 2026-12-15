"""Strict little-endian bit-packed detector and observable boundaries."""

import numpy as np


def validate_packed(data, *, num_bits, num_shots=None, label="Packed data"):
    if num_bits < 0 or (num_shots is not None and num_shots < 0):
        raise ValueError(f"{label}: negative dimensions.")
    array = np.asarray(data)
    width = (num_bits + 7) // 8
    if array.dtype != np.uint8:
        raise ValueError(f"{label}: expected numpy.uint8, got {array.dtype}.")
    if array.ndim != 2 or array.shape[1] != width or (
        num_shots is not None and array.shape[0] != num_shots
    ):
        expected_rows = num_shots if num_shots is not None else "*"
        raise ValueError(f"{label}: invalid shape {array.shape}; expected ({expected_rows}, {width}).")
    if num_bits % 8 and np.any(array[:, -1] >> (num_bits % 8)):
        raise ValueError(f"{label}: nonzero padding bits.")
    return np.ascontiguousarray(array)


def read_packed_file(path, *, num_bits, num_shots, label="Packed file"):
    if num_bits < 0 or num_shots < 0:
        raise ValueError(f"{label}: negative dimensions.")
    width = (num_bits + 7) // 8
    expected = num_shots * width
    raw = np.fromfile(path, dtype=np.uint8, count=expected + 1)
    if raw.size != expected:
        raise ValueError(f"{label}: incorrect byte count; expected {expected}.")
    return validate_packed(raw.reshape(num_shots, width), num_bits=num_bits,
                           num_shots=num_shots, label=label)
