"""
Deterministic chunked writing of the micro-climb's rows (R91).

The micro-climb's walks finish in an order that depends on walk timing (``search.MICRO_CLIMB_SCHEDULE = 'async'``
steps every climb as soon as its own walks are back).  :class:`ChunkedRowSink` sits between the evaluators and the
shard JSONL writer: it holds each new row under its trajectory id and its *chunk* (a virtual round, see
:func:`~dreamer.search.methods.flatland.discrete_local_max.parallel_micro_climb`) and writes the rows of every
complete chunk at once, sorted by ``(chunk, trajectory id)``.  Since the chunk of a row and the set of rows of a
chunk do not depend on timing, the file is byte-identical from run to run, and between the two schedules — as far as
every walk has the same outcome (limits: the shared (p, q) form cache and re-walked failed walks; see the
``parallel_micro_climb`` docstring).
"""

import math
from typing import Callable, Dict, List, Optional, Tuple


class ChunkedRowSink:
    """
    Buffer rows by trajectory id and write them in chunks, ordered by ``(chunk, trajectory id)``.

    Rows arrive through :meth:`keyed` (:func:`~dreamer.search.methods.flatland.evaluator.emit_row` passes the
    trajectory id).  :meth:`flush_below` writes every buffered row whose chunk is below a bound; the chunk of a
    row is read at flush time from ``chunk_of`` (it may still decrease until the chunk is complete).  A row whose
    trajectory has no chunk yet stays until :meth:`flush_all`.  A whole flush goes to the underlying sink's
    ``write_chunk(items)`` when it has one (one ``write`` + flush of the file), else item by item.

    A row handed to the plain ``__call__`` (a sink caller that does not pass a trajectory id) is written through at
    once, so it is never lost; inside the micro-climb every row comes with its id.

    :param sink: The underlying row sink (the shard JSONL writer's ``push``, or any callable).
    :param chunk_of: ``trajectory id -> chunk`` (``None`` or missing: unknown); ``None`` puts every row in chunk 0
        (the round schedule flushes each round with :meth:`flush_all`).
    """

    def __init__(self, sink: Callable, chunk_of: Optional[Callable[[str], Optional[float]]] = None):
        self._sink = sink
        self._chunk_of = chunk_of or (lambda tid: 0)
        self._rows: Dict[str, List] = {}
        self.buffered = 0
        self.max_buffered = 0
        self.rows = 0
        self.chunk_rows: List[int] = []

    def __call__(self, item) -> None:
        """
        Write a row that comes without a trajectory id straight through.
        :param item: The sink tuple.
        """
        self._write([item])

    def keyed(self, tid: str, item) -> None:
        """
        Buffer a new row of trajectory *tid*.
        :param tid: Trajectory id.
        :param item: The sink tuple.
        """
        self._rows.setdefault(tid, []).append(item)
        self.buffered += 1
        self.max_buffered = max(self.max_buffered, self.buffered)

    def _chunk(self, tid: str) -> float:
        """
        The current chunk of *tid* (``inf`` when unknown).
        :param tid: Trajectory id.
        :return: The chunk.
        """
        c = self._chunk_of(tid)
        return math.inf if c is None else c

    def flush_below(self, bound: float) -> int:
        """
        Write every buffered row whose chunk is below *bound*, sorted by ``(chunk, trajectory id)``.
        :param bound: Chunks ``< bound`` are complete.
        :return: Number of rows written.
        """
        ready: List[Tuple[float, str]] = []
        for tid in self._rows:
            c = self._chunk(tid)
            if c < bound:
                ready.append((c, tid))
        if not ready:
            return 0
        ready.sort()
        items = []
        for _, tid in ready:
            items.extend(self._rows.pop(tid))
        self.buffered -= len(items)
        self._write(items)
        self.rows += len(items)
        self.chunk_rows.append(len(items))
        return len(items)

    def flush_all(self) -> int:
        """
        Write everything still buffered, sorted by ``(chunk, trajectory id)`` (end of the climb or of a round, and
        the ``finally`` of an exception).
        :return: Number of rows written.
        """
        if not self._rows:
            return 0
        ready = sorted((self._chunk(tid), tid) for tid in self._rows)
        items = []
        for _, tid in ready:
            items.extend(self._rows.pop(tid))
        self.buffered = 0
        self._write(items)
        self.rows += len(items)
        self.chunk_rows.append(len(items))
        return len(items)

    def _write(self, items: List) -> None:
        """
        Hand *items* to the underlying sink as one chunk.
        :param items: Sink tuples in write order.
        """
        write_chunk = getattr(self._sink, "write_chunk", None)
        if write_chunk is not None:
            write_chunk(items)
        else:
            for item in items:
                self._sink(item)
