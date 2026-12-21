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

