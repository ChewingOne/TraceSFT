"""Supervised fine-tuning experiments, training-data revision and evaluation."""

import sys
from pathlib import Path

from ._compat import legacy_imports

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Normal package discovery takes precedence over the legacy import names.
if legacy_imports not in sys.meta_path:
    sys.meta_path.append(legacy_imports)
