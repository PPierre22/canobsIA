"""
Discovery of the orthomosaics produced by canobsR / canobspy.

canobsR names its orthomosaics <YYYYMMDD>_<site>_ORTHO[...].tif (e.g. 20261015_Bouamir_ORTHO_aligned.tif). The date
is taken from the first 8-digit group that is a valid date; files whose name contains "mask" are ignored.
"""
import datetime
import os
import re

TIF_EXT = (".tif", ".tiff")
_DATE = re.compile(r"(?<!\d)(\d{4})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)")


def date_of(path):
    """Date (ISO string) found in the file name, or None."""
    for m in _DATE.finditer(os.path.basename(path)):
        try:
            return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            continue
    return None


def find(inputs, pattern=None):
    """
    List of the orthomosaics in `inputs` (files and/or folders, not recursive), sorted by date then name.

    Returns a list of dicts {path, name, date}. `pattern`: optional regular expression the file name must match.
    """
    if isinstance(inputs, str):
        inputs = [inputs]
    files = []
    for x in inputs:
        if os.path.isdir(x):
            files += [os.path.join(x, f) for f in os.listdir(x)]
        elif os.path.isfile(x):
            files.append(x)
        else:
            raise FileNotFoundError(f"no file or folder {x}")
    rx = re.compile(pattern) if pattern else None
    out = []
    for f in files:
        name = os.path.basename(f)
        if not name.lower().endswith(TIF_EXT) or "mask" in name.lower():
            continue
        if rx and not rx.search(name):
            continue
        out.append({"path": os.path.abspath(f).replace("\\", "/"), "name": name, "date": date_of(name)})
    out.sort(key=lambda d: (d["date"] or "9999", d["name"]))
    return out


def describe(inputs, pattern=None, date_from=None, date_to=None):
    """
    The orthomosaics of `inputs` (files and/or folders) with what is needed to choose them and to check that they
    can be compared: date, size, pixel size, CRS, origin, and the position of the origin in the pixel grid
    (`grid_dx`, `grid_dy`, in pixels: identical for all the dates when the mosaics share one pixel grid).
    Only the headers are read (fast on a network drive). date_from / date_to: "YYYY-MM-DD", inclusive.
    """
    import rasterio
    out = []
    for m in find(inputs, pattern=pattern):
        if date_from and (m["date"] or "") < date_from:
            continue
        if date_to and (m["date"] or "9999") > date_to:
            continue
        r = dict(m)
        try:
            with rasterio.open(m["path"]) as s:
                t = s.transform
                r.update(width=s.width, height=s.height, bands=s.count, dtype=s.dtypes[0], res_m=abs(t.a),
                         crs=str(s.crs), xmin=t.c, ymax=t.f, nodata=s.nodata,
                         grid_dx=round((t.c / t.a) % 1, 3), grid_dy=round((t.f / abs(t.e)) % 1, 3),
                         gb=round(os.path.getsize(m["path"]) / 1e9, 2))
        except Exception as e:  # noqa: BLE001 - an unreadable file is listed with its error
            r["error"] = f"{type(e).__name__}: {e}"
        out.append(r)
    return out


def crop(mosaic, out_file=None, size=5000, x=None, y=None, overwrite=False):
    """
    Writes a square crop of `size` x `size` pixels of `mosaic`, to test the analyses on a small area.

    x, y: centre of the crop in the coordinates of the mosaic (its CRS); by default the centre of the mosaic.
    out_file: by default <mosaic>_crop<size>.tif next to the mosaic (the date stays at the start of the name).
    The crop keeps the bands, type, CRS, resolution and nodata of the mosaic; it is written tiled and compressed.
    Returns a dict {output, width, height, col_off, row_off, valid_fraction}.
    """
    import numpy as np
    import rasterio
    from rasterio.windows import Window

    if out_file is None:
        out_file = os.path.splitext(mosaic)[0] + f"_crop{int(size)}.tif"
    if os.path.abspath(out_file) == os.path.abspath(mosaic):
        raise ValueError("out_file must differ from the mosaic")
    if os.path.exists(out_file) and not overwrite:
        raise ValueError(f"{out_file} exists (overwrite=True to replace it)")
    with rasterio.open(mosaic) as src:
        if x is None or y is None:
            row_c, col_c = src.height // 2, src.width // 2
        else:
            row_c, col_c = src.index(x, y)
        w, h = min(int(size), src.width), min(int(size), src.height)
        col0 = int(min(max(col_c - w // 2, 0), src.width - w))
        row0 = int(min(max(row_c - h // 2, 0), src.height - h))
        win = Window(col0, row0, w, h)
        data = src.read(window=win)
        tags = src.tags()                      # CANOBS_* of canobsR (provenance) kept
        profile = src.profile.copy()
        profile.update(driver="GTiff", width=w, height=h, transform=src.window_transform(win), tiled=True,
                       blockxsize=512, blockysize=512, compress="deflate", predictor=2, BIGTIFF="IF_SAFER")
        if src.count >= 4:
            valid = data[3] > 0
        elif src.nodata is not None:
            valid = ~np.all(data[:3] == src.nodata, axis=0)
        else:
            valid = np.any(data[:3] > 0, axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    with rasterio.open(out_file, "w", **profile) as dst:
        dst.write(data)
        dst.update_tags(**tags, CANOBS_CROP_OF=str(mosaic).replace("\\", "/"),
                        CANOBS_CROP_WINDOW=f"col {col0}, row {row0}, {w} x {h} px")
    frac = round(float(valid.mean()), 3)
    if frac < 0.5:
        print(f"[canobsia] warning: only {frac:.0%} of the crop is inside the mosaic: give x, y to move it", flush=True)
    return {"output": os.path.abspath(out_file).replace("\\", "/"), "width": w, "height": h, "col_off": col0,
            "row_off": row0, "valid_fraction": frac}
