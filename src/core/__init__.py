"""Deprecated compatibility shim: use :mod:`sglalign` instead.

The implementation moved to ``src/sglalign``; this module only registers import
aliases so that ``from core.sglsim import ...`` keeps working.  No code lives
here.
"""

import importlib
import sys

import sglalign as _pkg

for _name, _value in vars(_pkg).items():
    if not _name.startswith("__"):
        globals()[_name] = _value

#: ``core.<old>`` -> ``sglalign.<new>``
_ALIASES = {
    "_types": "_types",
    "contracts": "contracts",
    "kernel": "kernel",
    "metrics": "metrics",
    "pipeline": "pipeline",
    "chardiff": "chardiff",
    "sglsim": "similarity",
    "sglalign": "aligner",
    "sgldiff": "diff",
    "sgltext": "segmentation",
    "sglword": "worddiff",
    "sglcmi": "magnitude",
}

for _old, _new in _ALIASES.items():
    _module = importlib.import_module(f"sglalign.{_new}")
    sys.modules[f"{__name__}.{_old}"] = _module
    globals()[_old] = _module

for _sub in ("align", "measure", "reorder", "render", "segment"):
    _module = importlib.import_module(f"sglalign.plugins.{_sub}")
    sys.modules[f"{__name__}.plugins.{_sub}"] = _module

sys.modules[f"{__name__}.plugins"] = _pkg.plugins
globals()["plugins"] = _pkg.plugins

__version__ = _pkg.__version__
