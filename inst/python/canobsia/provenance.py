"""
Provenance of the files made by canobsIA, with the conventions of canobsR (canobspy/provenance.py): metadata items
CANOBS_<STEP>_<KEY> in the GeoTIFF (terra::describe(file) in R, gdalinfo, QGIS: Properties > Information).

The items CANOBS_* of the mosaic the file is made from (CANOBS_MOSAIC_*, CANOBS_ALIGN_*, ... written by canobsR) are
copied first, so that a feature map keeps the trace of the whole chain: flights -> mosaic -> alignment -> features.
"""
import datetime
import json
import platform


_CACHE = {}


def code_sha256():
    """SHA-256 of the Python sources of canobsia (identifies the exact code, even between two git commits)."""
    if "code" not in _CACHE:
        import hashlib
        import os
        import canobsia
        root = os.path.dirname(os.path.abspath(canobsia.__file__))
        h = hashlib.sha256()
        for d, _, files in sorted(os.walk(root)):
            for f in sorted(files):
                if f.endswith(".py"):
                    h.update(os.path.relpath(os.path.join(d, f), root).replace("\\", "/").encode())
                    with open(os.path.join(d, f), "rb") as fh:
                        h.update(fh.read())
        _CACHE["code"] = h.hexdigest()
    return _CACHE["code"]


def versions():
    import canobsia
    out = {"canobsia": canobsia.__version__, "canobsia_code_sha256": code_sha256(),
           "python": platform.python_version(), "platform": platform.platform()}
    for name in ("torch", "timm", "numpy", "rasterio", "pyarrow"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = "?"
    try:
        import torch
        out["cuda"] = torch.version.cuda
        out["hip"] = getattr(torch.version, "hip", None)
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return out


def stamp(path, step, items, inherit_from=None):
    """Adds CANOBS_<step>_<KEY> = value (dicts / lists in JSON) and the date; copies CANOBS_* of inherit_from."""
    import rasterio
    md = {}
    if inherit_from:
        with rasterio.open(inherit_from) as src:
            md.update({k: v for k, v in src.tags().items()
                       if k.startswith("CANOBS_") and not k.startswith(f"CANOBS_{step}_")})
    md[f"CANOBS_{step}_DATE"] = datetime.datetime.now().isoformat(timespec="seconds")
    for k, v in items.items():
        if v is None or v == "":
            continue
        md[f"CANOBS_{step}_{k.upper()}"] = json.dumps(v) if isinstance(v, (dict, list, tuple)) else str(v)
    with rasterio.open(path, "r+") as dst:
        dst.update_tags(**md)
    return md
