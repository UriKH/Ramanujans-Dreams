"""Post-process stage: Tier-3 attributes, R36 form verification and graphs over the stored JSONL (lazy exports)."""
from dreamer._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "Tier3PostProcessModV1": "dreamer.post_process.tier3_post_process_mod:Tier3PostProcessModV1",
})
