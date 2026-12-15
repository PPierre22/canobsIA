"""
canobsia: deep learning analyses of the RGB orthomosaics of the canobs drone observatories (https://www.canobs.net).

Takes the orthomosaics produced by canobsR / canobspy and computes, with vision foundation models:
  - feature maps (DINOv2 tokens written as a georeferenced multi-band GeoTIFF), the heavy step;
  - (to come) maps of crown deciduousness predicted from these features;
  - (to come) segmentation of the phenophases (leafy / leafless / flushing).

Used by the R package canobsIA, or on its own (command line ``python -m canobsia``, scripts).
Submodules are imported on demand, so that importing canobsia never requires torch:
    from canobsia import features     # feature maps (modes "legacy" and "v2")
    from canobsia import mosaics      # discovery of the canobsR orthomosaics
"""
import importlib

__version__ = "0.1.0"  # same version as the R package canobsIA

_SUBMODULES = ("mosaics", "features", "tiling", "backbones", "device", "selftest", "bench", "provenance")


def __getattr__(name):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
