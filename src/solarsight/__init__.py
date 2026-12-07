"""SolarSight: coronal holes in SDO/AIA images, from a U-Net trained on two labelling
conventions.

    import solarsight

    result = solarsight.detect("2024-12-19 12:00")
    print(result)
    result.plot()

    tracks = solarsight.track("2024-12-01", "2024-12-31")   # one ID per hole, day to day

See ``solarsight.inference`` for the steps (``fetch``, ``load_model``, ``Model.predict``) and
``solarsight.tracking`` for the tracking rules.
The names below load on first use, so ``import solarsight`` and its research subpackages
(training, preprocessing, art) don't import torch until they need it.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("solarsight")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "0+unknown"

_MODULES = {"Detection": "inference", "Model": "inference", "Observation": "inference",
            "detect": "inference", "fetch": "inference", "load_model": "inference",
            "Tracks": "tracking", "track": "tracking"}
__all__ = sorted(_MODULES)


def __getattr__(name: str):
    if name in _MODULES:
        return getattr(import_module(f"solarsight.{_MODULES[name]}"), name)
    raise AttributeError(f"module 'solarsight' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
