"""Independent known answers, packed boundary regressions, and physical checks."""

import numpy as np
import pytest

from aegis_qec.convention_oracle import fixture_answer, surface_answer, surface_checks
from aegis_qec.packed import read_packed_file, validate_packed


def matrices(n):
    pairs = [fixture_answer(i, n) for i in range(1024)]
    return tuple(np.array([list(row[k]) for row in pairs], dtype=np.uint8) for k in (0, 1))


@pytest.mark.parametrize("n", [2, 10])
def test_exhaustive_oracle(n):
    det, obs = matrices(n)
    assert np.array_equal(validate_packed(det, num_bits=10, num_shots=1024), det)
    assert np.array_equal(validate_packed(obs, num_bits=n, num_shots=1024), obs)
    assert len(set(map(bytes, det))) == 1024
    assert len(set(map(bytes, obs))) == 1 << n
    for i in range(1024):
        bits = [i >> j & 1 for j in range(10)]
        expected = ((bits[0] ^ bits[2] ^ bits[7]) + 2 * (bits[1] ^ bits[8] ^ bits[9])) if n == 2 else i
        assert int.from_bytes(bytes(obs[i]), "little") == expected


@pytest.mark.parametrize("bits", [1, 2, 7, 9, 10, 15])
def test_reject_padding(bits):
    a = np.zeros((4, (bits + 7) // 8), dtype=np.uint8)
    a[0, -1] = 1 << (bits % 8)
    with pytest.raises(ValueError, match="padding"):
        validate_packed(a, num_bits=bits)


@pytest.mark.parametrize("bad", [
    np.array([[256]], dtype=np.int64), np.array([[1.0]]),
    np.array([1], dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8),
])
def test_reject_malformed(bad):
    with pytest.raises(ValueError):
        validate_packed(bad, num_bits=2, num_shots=1)


def test_file_exact_bytes(tmp_path):
    path = tmp_path / "data"
    for raw in [b"", b"\x00\x00", b"\x04"]:
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            read_packed_file(path, num_bits=2, num_shots=1)
    path.write_bytes(b"\x03")
    assert read_packed_file(path, num_bits=2, num_shots=1).tolist() == [[3]]


@pytest.mark.parametrize("d", [3, 5])
def test_geometry(d):
    x, z = surface_checks(d, "x"), surface_checks(d, "z")
    assert len(x) == len(z) == (d * d - 1) // 2
    assert all(len(a & b) % 2 == 0 for a in x.values() for b in z.values())
    assert all(len(s & {(1, j) for j in range(1, 2 * d, 2)}) % 2 == 0 for s in z.values())
    assert all(len(s & {(j, 1) for j in range(1, 2 * d, 2)}) % 2 == 0 for s in x.values())
    assert surface_answer(d, "x", [(j, 1, "Z") for j in range(1, 2 * d, 2)]) == (set(), 1)
    assert surface_answer(d, "z", [(1, j, "X") for j in range(1, 2 * d, 2)]) == (set(), 1)
    for basis, opposite in [("x", "z"), ("z", "x")]:
        for support in surface_checks(d, opposite).values():
            assert surface_answer(d, basis, [(u, v, opposite.upper()) for u, v in support]) == (set(), 0)


def fixture(stim, n, pattern=None):
    circuit = stim.Circuit("R 0 1 2 3 4 5 6 7 8 9")
    faults = list(range(10)) if pattern is None else [j for j in range(10) if pattern >> j & 1]
    if faults:
        circuit.append("X_ERROR", faults, 0.1 if pattern is None else 1.0)
    circuit.append("M", list(range(10)))
    for j in range(10):
        circuit.append("DETECTOR", [stim.target_rec(j - 10)])
    if n == 2:
        circuit += stim.Circuit("OBSERVABLE_INCLUDE(0) rec[-10] rec[-8] rec[-3]\nOBSERVABLE_INCLUDE(1) rec[-9] rec[-2] rec[-1]")
    else:
        for j in range(10):
            circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(j - 10)], j)
    return circuit


@pytest.mark.parametrize("n", [2, 10])
def test_stim_and_decoders(n, tmp_path):
    stim = pytest.importorskip("stim")
    pymatching = pytest.importorskip("pymatching")
    from aegis_qec.comparison import compare_decoders_exact_shots
    from aegis_qec.decoder_plugins import builtin_custom_decoders

    det, obs = matrices(n)
    for pattern in [0, 1023, 3, 257, 640] + [1 << j for j in range(10)]:
        sampled, truth = fixture(stim, n, pattern).compile_detector_sampler(seed=42).sample(
            shots=2, separate_observables=True, bit_packed=True
        )
        np.testing.assert_array_equal(sampled, np.repeat(det[pattern:pattern + 1], 2, axis=0))
        np.testing.assert_array_equal(truth, np.repeat(obs[pattern:pattern + 1], 2, axis=0))

    circuit = fixture(stim, n)
    dem = circuit.detector_error_model(decompose_errors=True)
    unpacked = np.array([[i >> j & 1 for j in range(10)] for i in range(1024)], dtype=np.uint8)
    expected = np.array([[int.from_bytes(bytes(row), "little") >> j & 1 for j in range(n)] for row in obs], dtype=np.uint8)
    for correlated, decoder in zip((False, True), builtin_custom_decoders().values(), strict=True):
        matching = pymatching.Matching.from_detector_error_model(dem, enable_correlations=correlated)
        np.testing.assert_array_equal(matching.decode_batch(unpacked, enable_correlations=correlated), expected)
        compiled = decoder.compile_decoder_for_dem(dem=dem)
        np.testing.assert_array_equal(compiled.decode_shots_bit_packed(bit_packed_detection_event_data=det), obs)
        dem_path, det_path, obs_path = (tmp_path / name for name in ("fixture.dem", "det.b8", "obs.b8"))
        dem.to_file(dem_path)
        det.tofile(det_path)
        decoder.decode_via_files(num_shots=1024, num_dets=10, num_obs=n, dem_path=dem_path,
                                 dets_b8_in_path=det_path, obs_predictions_b8_out_path=obs_path, tmp_dir=tmp_path)
        assert obs_path.read_bytes() == obs.tobytes()
        corrupted = det.copy()
        corrupted[0, -1] |= 4
        with pytest.raises(ValueError, match="padding"):
            compiled.decode_shots_bit_packed(bit_packed_detection_event_data=corrupted)
        det_path.write_bytes(det.tobytes() + b"\x00")
        with pytest.raises(ValueError, match="byte count"):
            decoder.decode_via_files(num_shots=1024, num_dets=10, num_obs=n, dem_path=dem_path,
                                     dets_b8_in_path=det_path, obs_predictions_b8_out_path=obs_path, tmp_dir=tmp_path)

    path = tmp_path / "fixture.stim"
    circuit.to_file(path)
    report = compare_decoders_exact_shots(circuit_path=str(path), shots=1024,
                                         replay_samples=(det, obs), include_external_plugins=False)
    assert all(row["errors"] == 0 for row in report["rows"])
    # Actual decoder/scorer negative controls, not just comparison of synthetic bytes.
    wrong_truth = obs.copy()
    wrong_truth[:, 0] = (obs[:, 0] & 252) | ((obs[:, 0] & 1) << 1) | ((obs[:, 0] & 2) >> 1)
    assert not np.array_equal(wrong_truth, obs)
    bad_report = compare_decoders_exact_shots(circuit_path=str(path), shots=1024,
                                             replay_samples=(det, wrong_truth), include_external_plugins=False)
    assert all(row["errors"] == 512 for row in bad_report["rows"])
    valid_but_reversed = np.packbits(unpacked[:, ::-1], axis=1, bitorder="little")
    bad_report = compare_decoders_exact_shots(circuit_path=str(path), shots=1024,
                                             replay_samples=(valid_but_reversed, obs), include_external_plugins=False)
    assert all(row["errors"] > 0 for row in bad_report["rows"])
    reversed_bits = np.packbits(unpacked, axis=1, bitorder="big")
    with pytest.raises(ValueError, match="padding"):
        compare_decoders_exact_shots(circuit_path=str(path), shots=1024,
                                     replay_samples=(reversed_bits, obs), include_external_plugins=False)


@pytest.mark.parametrize("distance", [3, 5])
@pytest.mark.parametrize("basis", ["x", "z"])
def test_surface_final_faults(distance, basis):
    stim = pytest.importorskip("stim")
    circuit = stim.Circuit.generated(f"surface_code:rotated_memory_{basis}", distance=distance, rounds=distance)
    coords = circuit.get_detector_coordinates()
    qubits = {tuple(xy[:2]): q for q, xy in circuit.get_final_qubit_coordinates().items()}
    sites = [(x, y) for x in range(1, 2 * distance, 2) for y in range(1, 2 * distance, 2)]
    cut = max(i for i, op in enumerate(circuit) if isinstance(op, stim.CircuitInstruction) and op.name in ("M", "MX"))
    faults = [[(x, y, p)] for x, y in sites for p in ("X", "Y", "Z")]
    opposite = "z" if basis == "x" else "x"
    faults += [[], [(x, y, opposite.upper()) for x, y in sites if (y == 1 if basis == "x" else x == 1)]]
    faults += [[(x, y, opposite.upper()) for x, y in support] for support in surface_checks(distance, opposite).values()]
    for group in faults:
        expected_syndrome, expected_obs = surface_answer(distance, basis, group)
        injected = circuit[:cut]
        for x, y, p in group:
            injected.append(p + "_ERROR", [qubits[x, y]], 1.0)
        injected += circuit[cut:]
        detectors, observables = injected.compile_detector_sampler(seed=42).sample(shots=2, separate_observables=True)
        expected = [tuple(coords[i][:2]) in expected_syndrome and coords[i][2] == distance for i in range(circuit.num_detectors)]
        np.testing.assert_array_equal(detectors, np.tile(expected, (2, 1)))
        np.testing.assert_array_equal(observables, np.full((2, 1), expected_obs, dtype=bool))


def test_plugin_corruption_is_rejected(tmp_path):
    stim = pytest.importorskip("stim")
    from aegis_qec.decoder_plugins import normalize_decoder_plugin

    dem = fixture(stim, 2).detector_error_model(decompose_errors=True)
    det, obs = matrices(2)

    class BadCompiled:
        def decode_shots_bit_packed(self, *, bit_packed_detection_event_data):
            bit_packed_detection_event_data[:] = 0
            return np.full_like(obs, 4)

    class BadDecoder:
        def compile_decoder_for_dem(self, *, dem):
            return BadCompiled()

    compiled = normalize_decoder_plugin("bad-padding", BadDecoder()).compile_decoder_for_dem(dem=dem)
    before = det.copy()
    with pytest.raises(ValueError, match="padding"):
        compiled.decode_shots_bit_packed(bit_packed_detection_event_data=det)
    np.testing.assert_array_equal(det, before)

    class BadFile:
        def __init__(self, data):
            self.data = data

        def decode_via_files(self, **kwargs):
            from pathlib import Path
            Path(kwargs["obs_predictions_b8_out_path"]).write_bytes(self.data)

    for data, reason in [(obs.tobytes() + b"\x00", "byte count"), (bytes([4]) * 1024, "padding")]:
        decoder = normalize_decoder_plugin("bad-file", BadFile(data))
        with pytest.raises(ValueError, match=reason):
            decoder.compile_decoder_for_dem(dem=dem).decode_shots_bit_packed(bit_packed_detection_event_data=det)
        dem_path, det_path, obs_path = (tmp_path / name for name in ("model.dem", "det.b8", "obs.b8"))
        dem.to_file(dem_path)
        det.tofile(det_path)
        with pytest.raises(ValueError, match=reason):
            decoder.decode_via_files(num_shots=1024, num_dets=10, num_obs=2, dem_path=dem_path,
                                     dets_b8_in_path=det_path, obs_predictions_b8_out_path=obs_path, tmp_dir=tmp_path)
