"""
Vote between dates: the crowns that a segmentation model finds again at several dates of a series of mosaics.

Input: one GeoPackage of crowns per date (canobsia.canopyrs.crowns). The outlines of different dates that overlap
enough are one crown, each date giving at most one vote to a crown; the crowns with enough votes are kept, with the
outline shared by at least half of the dates that saw them. Vector work only: no GPU, no mosaic needed.
"""
import math
import os
from pathlib import Path

import numpy as np

from canobsia.mosaics import date_of

_STEP = 0.1                                     # m, grid on which the outlines of a crown are superimposed
_SMOOTH = 0.15                                  # m, removes the steps of this grid from the outlines
_OVERLAP = 0.3                                  # a crown covered more than this by a better one is removed (as CanopyRS)


def _surface(g):
    """The polygons of a geometry (an intersection may also hold lines and points)."""
    import shapely
    g = shapely.make_valid(g)
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    return shapely.union_all([p for p in getattr(g, "geoms", []) if p.geom_type in ("Polygon", "MultiPolygon")])


def without_overlap(geoms, weights, max_overlap=_OVERLAP):
    """By decreasing weight: a crown covered by a better one over more than `max_overlap` is removed, otherwise it
    loses the shared part. Returns the indices kept and their geometries."""
    import shapely
    g = list(geoms)
    tree = shapely.STRtree(g)
    done, kept = np.zeros(len(g), bool), []
    for i in np.argsort(-np.asarray(weights, float), kind="stable"):
        if done[i]:
            continue
        done[i] = True
        kept.append(int(i))
        for j in tree.query(g[i], predicate="intersects"):      # geometries only shrink: the tree stays valid
            if done[j]:
                continue
            common = _surface(g[i].intersection(g[j]))
            if common.area == 0:
                continue
            rest = _surface(g[j].difference(common))
            if common.area / g[j].area > max_overlap or rest.area == 0:
                done[j] = True
            elif rest.geom_type == "MultiPolygon":
                big = max(rest.geoms, key=lambda p: p.area)
                if big.area / rest.area > 0.5:
                    g[j] = big
                else:
                    done[j] = True
            else:
                g[j] = rest
    return kept, [g[i] for i in kept]


def _pairs(g):
    """Pairs (i, j, IoU) of the geometries that touch each other."""
    import shapely
    i, j = shapely.STRtree(g).query(g, predicate="intersects")
    common, area = shapely.area(shapely.intersection(g[i], g[j])), shapely.area(g)
    return i, j, common / (area[i] + area[j] - common)


def _majority_outline(polys):
    """Outline of the surface covered by at least half of the polygons (largest part, without holes)."""
    import shapely
    from rasterio.features import rasterize, shapes
    from rasterio.transform import from_origin
    if len(polys) == 1:
        return polys[0]
    x0, y0, x1, y1 = shapely.total_bounds(polys)
    w, h = int((x1 - x0) / _STEP) + 3, int((y1 - y0) / _STEP) + 3
    tr = from_origin(x0 - _STEP, y1 + _STEP, _STEP, _STEP)
    n = sum(rasterize([p], (h, w), transform=tr, dtype="uint8").astype("int16") for p in polys)
    mask = (n * 2 >= len(polys)).astype("uint8")
    parts = [shapely.geometry.shape(s) for s, _ in shapes(mask, mask=mask == 1, transform=tr)]
    if not parts:
        return polys[0]
    p = shapely.Polygon(max(parts, key=lambda s: s.area).exterior).simplify(_STEP / 2).buffer(0)
    s = _surface(p.buffer(_SMOOTH).buffer(-2 * _SMOOTH).buffer(_SMOOTH))
    if s.geom_type == "MultiPolygon" and not s.is_empty:
        s = max(s.geoms, key=lambda q: q.area)
    return p if s.is_empty else s.simplify(_STEP / 5)


def group(geoms, scores, dates, min_iou=0.5):
    """Groups the outlines of the same crown. geoms, scores, dates (0, 1, 2...): one value per outline.
    Returns a list of dicts: members (indices), dates, weight (sum of the scores), geometry."""
    g, s, d = np.asarray(geoms, object), np.asarray(scores, float), np.asarray(dates, int)
    i, j, iou = _pairs(g)
    ok = (iou >= min_iou) & (d[i] != d[j])
    i, j, iou = i[ok], j[ok], iou[ok]
    o = np.lexsort((-iou, i))
    i, j = i[o], j[o]
    start, end = np.searchsorted(i, np.arange(len(g))), np.searchsorted(i, np.arange(len(g)), side="right")
    taken, out = np.zeros(len(g), bool), []
    for a in np.argsort(-s, kind="stable"):
        if taken[a]:
            continue
        members, seen = [int(a)], {int(d[a])}
        for b in j[start[a]:end[a]]:            # neighbours by decreasing IoU: the best one of each date
            if not taken[b] and int(d[b]) not in seen:
                members.append(int(b))
                seen.add(int(d[b]))
        taken[members] = True
        out.append({"members": members, "dates": sorted(seen), "weight": s[members].sum()})
    return out


def vote(crowns, output, min_dates=None, min_iou=0.5, n_last=None):
    """Vote between the files `crowns` (one GeoPackage per date); see the help of the R function cia_crowns_vote()."""
    import geopandas as gpd
    import pandas as pd
    import shapely
    files = [Path(f) for f in ([crowns] if isinstance(crowns, str) else crowns)]
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f"file not found: {f}")
    by_date = {}
    for f in files:
        d = date_of(f.name)
        if d is None:
            raise ValueError(f"no date (YYYYMMDD) in the name of {f.name}")
        if d in by_date:
            raise ValueError(f"two files have the date {d}: {by_date[d].name} and {f.name}. One site at a time.")
        by_date[d] = f
    dates = sorted(by_date)
    if n_last is not None:
        if int(n_last) < 2:
            raise ValueError("n_last must be at least 2.")
        dates = dates[-int(n_last):]
    n = len(dates)
    if n < 2:
        raise ValueError(f"the vote needs at least 2 dates, {n} given.")
    k = max(2, math.ceil(n / 3)) if min_dates is None else int(min_dates)
    if not 1 <= k <= n:
        raise ValueError(f"min_dates must be between 1 and the number of dates ({n}).")
    if not 0 < float(min_iou) < 1:
        raise ValueError("min_iou must be between 0 and 1.")
    output = Path(output).resolve()
    if output in [f.resolve() for f in files]:
        raise ValueError("output is one of the input files.")

    geoms, scores, date, crs = [], [], [], None
    for q, d in enumerate(dates):
        g = gpd.read_file(by_date[d])
        if "score" not in g:
            raise ValueError(f"no column score in {by_date[d].name}: is it an output of cia_crowns_segmentation()?")
        crs = crs or g.crs
        if g.crs != crs:
            g = g.to_crs(crs)
        p = [_surface(x) for x in shapely.simplify(g.geometry.values, 0.05)]
        keep = [i for i, x in enumerate(p) if x.area > 0]
        geoms += [p[i] for i in keep]
        scores += list(g["score"].values[keep])
        date += [q] * len(keep)
    if crs is None or not crs.is_projected:
        raise ValueError("the crowns must be in a projected CRS, in metres.")

    ga = np.empty(len(geoms), object)
    ga[:] = geoms
    groups = [x for x in group(ga, scores, date, float(min_iou)) if len(x["dates"]) >= k] if geoms else []
    kept, shape = without_overlap([_majority_outline(list(ga[x["members"]])) for x in groups],
                                  [x["weight"] for x in groups])
    cols = ("crown_id", "n_dates", "share", "score", "first_seen", "last_seen", "seen_last", "dates", "area_m2")
    rows = []
    for c, (i, s) in enumerate(zip(kept, shape), 1):
        x = groups[i]
        v = x["dates"]
        rows.append((c, len(v), round(len(v) / n, 3), round(float(x["weight"]) / len(v), 4), dates[v[0]], dates[v[-1]],
                     int(v[-1] == n - 1), " ".join(dates[q].replace("-", "") for q in v), round(s.area, 2)))
    res = gpd.GeoDataFrame(pd.DataFrame(rows, columns=cols), geometry=shape, crs=crs)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.stem + "_tmp.gpkg")
    res.to_file(tmp, driver="GPKG", layer="crowns")
    os.replace(tmp, output)
    print(f"{len(res)} crowns seen on at least {k} of {n} dates ({dates[0]} to {dates[-1]})", flush=True)
    return {"output": str(output).replace("\\", "/"), "crowns": len(res), "dates": dates, "min_dates": k,
            "seen_last": int(sum(r[6] for r in rows))}
