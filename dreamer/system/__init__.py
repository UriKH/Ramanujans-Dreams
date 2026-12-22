"""
The pipeline driver: :class:`System` (imported lazily, see ``dreamer/_lazy.py``) and the module base classes it
runs.
"""
from dreamer._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "System": ".system:System",
    "Module": "dreamer.utils.schemes.module:Module",
    "CatchErrorInModule": "dreamer.utils.schemes.module:CatchErrorInModule",
})
