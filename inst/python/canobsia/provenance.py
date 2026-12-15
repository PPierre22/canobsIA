"""
Provenance of the files made by canobsIA, with the conventions of canobsR (canobspy/provenance.py): metadata items
CANOBS_<STEP>_<KEY> in the GeoTIFF (terra::describe(file) in R, gdalinfo, QGIS: Properties > Information).

The items CANOBS_* of the mosaic the file is made from (CANOBS_MOSAIC_*, CANOBS_ALIGN_*, ... written by canobsR) are
copied first, so that a feature map keeps the trace of the whole chain: flights -> mosaic -> alignment -> features.
"""
import datetime
import json
import platform


def versions():
    out = {"canobsia": None, "python": platform.python_version()}
    import canobsia
    out["canobsia"] = canobsia.__version__
    for name in ("torch", "timm", "rasterio"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = "?"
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
