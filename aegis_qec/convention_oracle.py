"""Known answers computed without Stim, PyMatching, or NumPy packing."""


def fixture_masks(num_observables):
    if num_observables == 2:
        return (0b0010000101, 0b1100000010)
    if num_observables == 10:
        return tuple(1 << i for i in range(10))
    raise ValueError("Fixture supports 2 or 10 observables.")


def fixture_answer(pattern, num_observables):
    if not 0 <= pattern < 1024:
        raise ValueError("Expected a 10-bit detector pattern.")
    masks = fixture_masks(num_observables)
    truth = sum(((pattern & mask).bit_count() % 2) << i for i, mask in enumerate(masks))
    return pattern.to_bytes(2, "little"), truth.to_bytes((num_observables + 7) // 8, "little")


def surface_checks(distance, basis):
    """Rotated patch check centers and adjacent odd-coordinate data sites."""
    if distance not in (3, 5) or basis not in ("x", "z"):
        raise ValueError("Expected distance 3 or 5 and basis x or z.")
    edge = 2 * distance
    checks = {}
    for x in range(0, edge + 1, 2):
        for y in range(0, edge + 1, 2):
            if ((x + y) // 2) % 2 != (basis == "x"):
                continue
            if basis == "x" and not 0 < x < edge:
                continue
            if basis == "z" and not 0 < y < edge:
                continue
            sites = frozenset((u, v) for u in (x - 1, x + 1) for v in (y - 1, y + 1)
                              if 0 < u < edge and 0 < v < edge)
            checks[x, y] = sites
    return checks


def surface_answer(distance, basis, faults):
    """Final-round Pauli faults: syndrome and logical anticommutation parity."""
    checks = surface_checks(distance, basis)
    active = set()
    for x, y, pauli in faults:
        if pauli not in ("X", "Y", "Z") or not (0 < x < 2 * distance and 0 < y < 2 * distance and x % 2 and y % 2):
            raise ValueError("Invalid data-site Pauli fault.")
        if pauli != basis.upper():
            active.symmetric_difference_update({(x, y)})
    syndrome = {center for center, sites in checks.items() if len(active & sites) % 2}
    logical = sum(x == 1 if basis == "x" else y == 1 for x, y in active) % 2
    return syndrome, logical
