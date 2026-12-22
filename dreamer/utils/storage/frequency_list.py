from typing import Callable, Any, Optional


class FrequencyList:
    """
    A self-organizing list optimized for linear scanning.
    Items accessed most frequently bubble to the top.

    Optional cross-process sharing
    ------------------------------
    When a *shared_log* is supplied (a ``multiprocessing.Manager().list()``
    proxy), every locally-appended value is also pushed to that shared log, and
    new values discovered by *other* processes are pulled into this local list
    before each scan (:meth:`find`).  Each process therefore keeps its own
    in-memory list — so the (potentially expensive) ``matcher`` scans stay fully
    parallel — while the small discovered values propagate through the shared
    log.  This lets the per-shard search workers reuse each other's identified
    ``(p, q)`` relations instead of re-deriving them N times.

    The shared log is append-only; per-process eviction (``max_size``) is local
    and unaffected.  ``shared_log=None`` keeps the cache process-local.
    """

    def __init__(self, max_size: int = 100, shared_log: Optional[Any] = None):
        """
        Creates an empty list.
        :param max_size: Maximum number of locally-retained items. When full, the last item is evicted (the
            lowest frequency; among never-matched items, the newest).
        :param shared_log: Optional ``multiprocessing.Manager().list()`` proxy
            shared across processes.  ``None`` keeps the cache process-local.
        """
        self.items = []  # List of [value, frequency]
        self.max_size = max_size
        self.shared_log = shared_log
        self._synced_len = 0  # How many shared_log entries we've folded in.

    def _add_local(self, value: Any) -> bool:
        """
        Inserts a value at the end of the local list with frequency 0 (dedup + eviction).
        :param value: Value to insert.
        :return: ``True`` if the value was newly inserted, ``False`` if it was
            already present.
        """
        for item in self.items:
            if item[0] == value:
                return False

        if len(self.items) >= self.max_size:
            self.items.pop()  # Remove least frequent (last item)

        # Insert at end with freq=0
        self.items.append([value, 0])
        return True

    def _sync_from_shared(self) -> None:
        """
        Folds in any values appended to ``shared_log`` by other processes.
        Fetches only the **new tail** of the shared log (entries after the
        cursor) — copying the whole, ever-growing log on every scan made each
        lookup cost O(log size) in IPC and memory.  Advances the cursor so each
        shared entry is folded in at most once; entries already present locally
        are skipped by :meth:`_add_local`'s dedup.
        """
        if self.shared_log is None:
            return
        try:
            n = len(self.shared_log)
            if n <= self._synced_len:
                self._synced_len = n
                return
            new_values = self.shared_log[self._synced_len:n]
        except Exception:
            # A torn-down manager (end of shard search) must never break a scan.
            return
        for value in new_values:
            self._add_local(value)
        self._synced_len = n

    def append(self, value: Any):
        """
        Adds a new item to the cache (starts with freq=0); a value already present is ignored.
        When a ``shared_log`` is configured, a newly-inserted value is also published to it so other processes can
        reuse it.
        :param value: Value to add.
        """
        added = self._add_local(value)
        if added and self.shared_log is not None:
            try:
                self.shared_log.append(value)
            except Exception:
                # Manager unavailable (shutdown) — keep the local entry; sharing
                # is a best-effort accelerator, never a correctness requirement.
                pass

    def find(self, matcher: Callable[[Any], bool]) -> Optional[Any]:
        """
        Scans the list for the first value with ``matcher(value)`` true, increments its frequency and bubbles it up
        past neighbours of lower frequency. Pulls in any cross-process discoveries first when a shared log is set.
        :param matcher: Predicate on a cached value.
        :return: The first matching value, or None when none matches.
        """
        self._sync_from_shared()
        for i, item in enumerate(self.items):
            # 1. Check condition (The expensive part)
            if matcher(item[0]):

                # 2. Increment Frequency
                item[1] += 1

                # 3. Bubble Up (The optimization)
                # Swap with left neighbor if this item has higher frequency
                curr_idx = i
                while curr_idx > 0 and self.items[curr_idx][1] > self.items[curr_idx - 1][1]:
                    # Python swap is atomic and fast
                    self.items[curr_idx], self.items[curr_idx - 1] = \
                        self.items[curr_idx - 1], self.items[curr_idx]
                    curr_idx -= 1
                return item[0]
        return None

    def values(self) -> list:
        """
        Returns every cached value (most frequently matched first), after pulling in other processes' discoveries.
        Used by the LLL shard-cache policy, which scores all cached forms, not only the first match.
        :return: List of values.
        """
        self._sync_from_shared()
        return [item[0] for item in self.items]
