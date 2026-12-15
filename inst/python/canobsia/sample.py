"""
Fixed sample of points inside tree crowns, drawn once and used at every date.

The points lie on a regular grid of step `spacing` (m) anchored on the origin of the CRS (the same grid for every
crown and every run), inside the crown eroded by `min_dist_edge` (inner buffer, 2 m in the article). Up to
`n_per_crown` of them are drawn at random in each crown, with a draw that only depends on `seed` and on the
identifier of the crown (the same crown gets the same points if the list of crowns changes). Crowns with fewer than
`min_points` points are left out.

The points are then given to extract.run(): at every date, each point takes the features of the cell of the
feature map that contains it, so that every point has a time series (instead of different cells at each date).
With a step >= the size of the cells (0.7 m for DINOv2, 0.8 m for DINOv3 at 5 cm), two points never share a cell.
"""
import zlib

import numpy as np


def _fmt(v):
    """Identifier as text: 12.0 -> "12"."""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _rng(seed, crown_id):
    return np.random.default_rng([int(seed), zlib.crc32(_fmt(crown_id).encode())])


def pixels(crowns, out_file, id_col, ids=None, layer=None, spacing=1.0, min_dist_edge=2.0, n_per_crown=20,
           min_points=5, seed=1, keep_cols=None, overwrite=False):
    """
    Writes the points (GeoPackage, layer "points") with columns point_id ("<crown>_<k>"), <id_col>, dist_edge
    (distance to the edge of the crown, m), n_in_crown (points available in the crown before the draw) and
    keep_cols (default: every column of the crowns). Returns a summary dict.

    ids: optional list of the crowns to use (e.g. after a stratification); default all.
    n_per_crown: None or 0 keeps every point of the grid.
    """
    import os

    import geopandas as gpd
    import pandas as pd
    import shapely

    if os.path.exists(out_file) and not overwrite:
        raise FileExistsError(f"{out_file} exists: overwrite=True to replace it (the points of a run must not change)")
    g = gpd.read_file(crowns, layer=layer)
    if g.crs is None or g.crs.is_geographic:
        raise ValueError(f"{crowns}: a projected CRS (metres) is needed, found {g.crs}")
    if id_col not in g.columns:
        raise ValueError(f"{crowns}: no column {id_col!r}")
    if g[id_col].duplicated().any():
        raise ValueError(f"{crowns}: column {id_col!r} has duplicated values")
    n0 = len(g)
    if ids is not None:
        want = pd.Series(list(ids)).astype(g[id_col].dtype)
        missing = set(want) - set(g[id_col])
        if missing:
            raise ValueError(f"{len(missing)} id(s) not found in {crowns}, e.g. {sorted(missing, key=str)[:5]}")
        g = g[g[id_col].isin(want)]
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    if keep_cols is None:
        keep_cols = [c for c in g.columns if c not in ("geometry", id_col)]
    rows, geoms = [], []
    n_small = 0
    for _, crown in g.iterrows():
        poly = crown.geometry
        inner = poly.buffer(-min_dist_edge) if min_dist_edge > 0 else poly
        if inner.is_empty:
            n_small += 1
            continue
        x0, y0, x1, y1 = inner.bounds
        xs = (np.arange(np.floor(x0 / spacing), np.ceil(x1 / spacing)) + 0.5) * spacing
        ys = (np.arange(np.floor(y0 / spacing), np.ceil(y1 / spacing)) + 0.5) * spacing
        X, Y = np.meshgrid(xs, ys)
        X, Y = X.ravel(), Y.ravel()
        ok = shapely.contains_xy(inner, X, Y)
        X, Y = X[ok], Y[ok]
        if len(X) < min_points:
            n_small += 1
            continue
        k = np.arange(len(X))
        if n_per_crown and len(X) > n_per_crown:
            k = np.sort(_rng(seed, crown[id_col]).choice(len(X), n_per_crown, replace=False))
        pts = shapely.points(X[k], Y[k])
        d = shapely.distance(poly.boundary, pts)
        for j, (p, dd) in enumerate(zip(pts, d)):
            row = {"point_id": f"{_fmt(crown[id_col])}_{j + 1}", id_col: crown[id_col], "dist_edge": float(dd),
                   "n_in_crown": int(len(X))}
            row.update({c: crown[c] for c in keep_cols})
            rows.append(row)
            geoms.append(p)
    out = gpd.GeoDataFrame(rows, geometry=geoms, crs=g.crs)
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    if os.path.exists(out_file):
        os.remove(out_file)
    out.to_file(out_file, layer="points", driver="GPKG")
    return {"output": out_file.replace("\\", "/"), "crowns_in_file": n0, "crowns_asked": int(len(g)),
            "crowns_kept": int(out[id_col].nunique()) if len(out) else 0, "crowns_too_small": n_small,
            "points": len(out), "spacing": spacing, "min_dist_edge": min_dist_edge, "n_per_crown": n_per_crown,
            "seed": seed}


def attributes(crowns, layer=None, min_dist_edge=2.0):
    """
    Table of the crowns without the geometry, with area_m2 and area_inner_m2 (area after the inner buffer
    min_dist_edge), to choose / stratify the crowns in R. Returns {"columns": [...], "rows": [[...], ...]}.
    """
    import geopandas as gpd
    import pandas as pd
    g = gpd.read_file(crowns, layer=layer)
    if g.crs is None or g.crs.is_geographic:
        raise ValueError(f"{crowns}: a projected CRS (metres) is needed, found {g.crs}")
    df = pd.DataFrame(g.drop(columns="geometry"))
    df["area_m2"] = g.geometry.area.round(2)
    df["area_inner_m2"] = g.geometry.buffer(-min_dist_edge).area.round(2) if min_dist_edge > 0 else df["area_m2"]
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime("%Y-%m-%d")
    df = df.astype(object).where(pd.notna(df), None)
    return {"columns": list(df.columns), "rows": df.values.tolist()}
