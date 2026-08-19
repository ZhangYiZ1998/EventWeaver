"""Event parsing, conditioning, training, and evaluation package.

The package intentionally exports no symbols eagerly. Importing it prepends the
repository's migrated ``common/data_utils`` directory to ``sys.path`` so legacy
``from common...`` imports inside event-processing modules continue to resolve.
This import-time path update is the package's only side effect.
"""
import sys as _sys
from pathlib import Path as _Path

# Event-processing modules retain legacy ``from common...`` imports. Adding the
# migrated data-utility parent keeps those imports working without requiring
# every caller to reproduce repository-specific path setup.
_DATA_UTILS_DIR = _Path(__file__).resolve().parent.parent / "data_utils"
if str(_DATA_UTILS_DIR) not in _sys.path:
    _sys.path.insert(0, str(_DATA_UTILS_DIR))
