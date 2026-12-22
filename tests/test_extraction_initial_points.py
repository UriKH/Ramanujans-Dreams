"""Legacy extraction (STRATEGY='legacy'): signature decoding, pFq symmetry dedup, and the brute-force lattice
mapping that picks one representative point per shard signature."""
import numpy as np

from dreamer.extraction.utils import initial_points


def test_decode_signatures_bit_order():
    """Little-endian bit packing: 0b101 over three hyperplanes is (+1, -1, +1); no input gives a (0, M) matrix."""
    decoded = initial_points.decode_signatures([(5,)], 3)
    assert np.array_equal(decoded, np.array([[1, -1, 1]], dtype=np.int8))
    assert initial_points.decode_signatures([], 4).shape == (0, 4)


def test_filter_symmetrical_cones_deduplicates_points():
    """Equivalent pFq cones (permuted numerator coords) reduce to one representative; distinct cones stay."""
    mapping = {
        (1,): np.array([3, 1, 4]),
        (2,): np.array([1, 3, 4]),
        (3,): np.array([2, 5, 6]),
    }
    # Separate [1,3,4] and [2,5,6] by signature so symmetry-dedup keeps exactly two cones.
    A = np.array([[1, 1, 1]], dtype=np.int64)
    b = np.array([-9], dtype=np.int64)
    filtered = initial_points.filter_symmetrical_cones(mapping, p=2, q=1, shift=[0, 0, 0], A=A, b=b)

    assert len(filtered) == 2


class _DummyIterator:
    """Simple iterator wrapper that also exposes length for tqdm total handling."""

    def __init__(self, items):
        self._items = list(items)

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)


class _DummyPool:
    """Sequential Pool replacement to keep tests deterministic and process-safe."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def imap_unordered(self, func, tasks, chunksize=1):
        del chunksize
        results = []
        for task in tasks:
            # compute_mapping uses an adaptor that expects one packed task argument.
            results.append(func(task))
        return _DummyIterator(results)


def test_compute_mapping_selects_closest_point_per_signature(monkeypatch):
    """With one signature the representative is the point nearest the origin, not the first one seen."""
    monkeypatch.setattr(initial_points, "create_pool", lambda *a, **k: _DummyPool())
    monkeypatch.setattr(initial_points.mp, "cpu_count", lambda: 1)

    D = 1
    S = 5
    A = np.array([[1]], dtype=np.int64)
    b = np.array([10], dtype=np.int64)

    mapping = initial_points.compute_mapping(D=D, S=S, A=A, b=b, prefix_dims=1)

    assert len(mapping) == 1
    selected = next(iter(mapping.values()))
    assert np.array_equal(selected, np.array([0], dtype=np.int64))



def _legacy_symmetry_audit(shift):
    """
    Run the legacy pFq dedup (p=2, q=0) on a symmetric 2D arrangement in the shifted lattice and audit it.

    The absolute hyperplanes ``x1 - x2``, ``x1 - k``, ``x2 - k``, ``x1 + x2 - m`` are invariant under ``x1 <-> x2``;
    the lattice is ``x = z + shift``.  A true orbit is ``{sign(z), sign(swap(z + shift) - shift)}``.
    :param shift: The two (exact) shifts; their difference must be an integer.
    :return: ``(n_true_orbits, n_kept, n_orbits_covered)``.
    """
    import itertools
    import math
    s = np.array([float(v) for v in shift])
    k = 2 + s[0] - math.floor(s[0])  # x1 = k and x2 = k are lattice hyperplanes
    A = np.array([[1, -1], [1, 0], [0, 1], [1, 1]], dtype=np.int64)
    b = np.rint([s[0] - s[1], s[0] - k, s[1] - k, s[0] + s[1] - 1]).astype(np.int64)
    mapping = {}
    for z in itertools.product(range(-6, 7), repeat=2):
        z = np.array(z, dtype=np.int64)
        v = A @ z + b
        if np.any(v == 0):
            continue
        sig = tuple(int(x) for x in (v > 0))
        if sig not in mapping or z @ z < mapping[sig] @ mapping[sig]:
            mapping[sig] = z

    def orbit(z):
        image = np.rint((z + s)[::-1] - s).astype(np.int64)
        return frozenset(tuple(int(x) for x in (A @ w + b > 0)) for w in (z, image))

    true_orbits = {orbit(z) for z in mapping.values()}
    kept = initial_points.filter_symmetrical_cones(mapping, p=2, q=0, shift=list(shift), A=A, b=b)
    return len(true_orbits), len(kept), len({orbit(z) for z in kept.values()})


def test_filter_symmetrical_cones_groups_negative_shifts_by_floor():
    """Shifts -1/2 and 1/2 differ by an integer, so the swap is a symmetry and each orbit keeps one shard
    (truncation v - int(v) used to split them: -0.5 != 0.5, no dedup)."""
    from fractions import Fraction
    n_orbits, n_kept, n_covered = _legacy_symmetry_audit([Fraction(-1, 2), Fraction(1, 2)])
    assert n_kept == n_covered == n_orbits


def test_filter_symmetrical_cones_never_drops_an_orbit_for_integer_shift_offsets():
    """Shifts 0 and 2 share the fractional part but not the integer part: the swap must act on absolute
    coordinates.  Sorting the shifted-lattice point directly merged distinct orbits and lost a shard."""
    for shift in ([0, 2], [1, -1]):
        n_orbits, n_kept, n_covered = _legacy_symmetry_audit(shift)
        assert n_kept == n_covered == n_orbits, shift
