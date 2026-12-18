"""
Features of fixed points (or of all the cells of crown polygons), for series of orthomosaics: the batch of the
training data.

For every orthomosaic, the feature map of every backbone is computed (features.v2) and the cells that contain a
point (or whose centre lies in a polygon) are written to a Parquet file, one row per point (cell and polygon):

    <id_col>, <keep_cols...>, date, mosaic, row, col, x, y, dist_edge, R, G, B, valid_frac, f000 ... f(D-1)

  - the usual input is the GeoPackage of points of sample.pixels(): the same points inside each crown at every
    date, so that every point has its time series; its columns (point_id, crown_id, species...) are kept with
    keep_cols;
  - row / col: cell of the feature grid of the mosaic; x / y: its centre (CRS of the mosaic);
  - dist_edge: for polygons, distance (m) from the centre of the cell to the edge of the polygon; for points, the
    column dist_edge of the file if there is one (written by sample.pixels), else NaN;
  - R, G, B: mean colour of the pixels of the cell (0-255), valid_frac: fraction of its pixels with data; to filter
    shadows, gaps and edges of the mosaic;
  - f000...: features, int16 x scale (Parquet metadata "canobsia", default 1/500) or float32;
  - cells without data (outside the mosaic) are not written. A cell can appear for two crowns that overlap.

Each mosaic is read once for all the backbones; with cache_dir it is first copied to a local disk (mosaics on a
network server), then deleted.

The feature map itself is not written (keep_features=False, default): the crowns are taken from the rows of the map
while they are computed, so the disk only receives the Parquet files.

Layout of out_dir, one folder per backbone (a "run"):

    <out_dir>/<backbone>/run.json            parameters of the run (identical for all mosaics, checked at restart)
    <out_dir>/<backbone>/log.txt             log of every launch (appended)
    <out_dir>/<backbone>/status/<stem>.json  one file per mosaic: done / error, times, counts, versions, source tags
    <out_dir>/<backbone>/crowns/<stem>.parquet
    <out_dir>/<backbone>/features/<stem>_feat_v2.tif   (keep_features=True only)

Restart: a mosaic whose status is "done" and whose Parquet exists is skipped; an interrupted mosaic is computed
again (its partial file *.part is replaced). Several jobs (SLURM array) can share the same out_dir with
shard="i/n": each takes one mosaic out of n, they only write their own files.
"""
import datetime as _dt
import hashlib
import json
import os
import socket
import time

import numpy as np

from canobsia import mosaics as _mosaics

# parameters whose change makes the data of a run incompatible (checked at restart)
_FROZEN = ("backbone", "timm_name", "weights_sha256", "patch_size", "tile_size", "stride", "resolution",
           "resampling", "precision", "dtype", "int16_scale", "sigma_frac", "min_valid", "mean", "std",
           "crowns_sha256", "crowns_layer", "id_col", "keep_cols", "min_dist_edge", "canobsia_feature_version")
FEATURE_VERSION = "v2"


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_crowns(crowns, layer=None, id_col=None, keep_cols=None):
    """GeoDataFrame of the crowns (or points): column id_col (default crown_id, else row number), keep_cols."""
    import geopandas as gpd
    g = gpd.read_file(crowns, layer=layer)
    if g.crs is None:
        raise ValueError(f"{crowns}: no coordinate reference system")
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    if id_col is None:
        id_col = "crown_id"
        if id_col not in g.columns:
            g[id_col] = np.arange(1, len(g) + 1)
    if id_col not in g.columns:
        raise ValueError(f"{crowns}: no column {id_col!r} (columns: {', '.join(map(str, g.columns))})")
    if g[id_col].duplicated().any():
        raise ValueError(f"{crowns}: column {id_col!r} has duplicated values")
    keep_cols = [c for c in (keep_cols or []) if c != id_col]
    miss = [c for c in keep_cols if c not in g.columns]
    if miss:
        raise ValueError(f"{crowns}: no column(s) {miss}")
    kinds = set(g.geom_type)
    if not kinds <= {"Polygon", "MultiPolygon", "Point"}:
        raise ValueError(f"{crowns}: polygons (crowns) or points expected, found {sorted(kinds)}")
    extra = ["dist_edge"] if kinds == {"Point"} and "dist_edge" in g.columns and "dist_edge" not in keep_cols else []
    g = g[[id_col] + keep_cols + extra + ["geometry"]].reset_index(drop=True)
    g.attrs["id_col"], g.attrs["keep_cols"] = id_col, keep_cols
    return g


def cells_of(geoms, transform, height, width):
    """
    Cells (row, col) of a grid for each geometry: cells whose centre is inside a polygon, cell containing a point.
    Returns arrays (index of the geometry, row, col, x, y, dist_edge).
    """
    import shapely
    a, e, c, f = transform.a, transform.e, transform.c, transform.f
    out = [[], [], [], [], [], []]
    for i, gm in enumerate(geoms):
        if gm.geom_type == "Point":
            col, row = int(np.floor((gm.x - c) / a)), int(np.floor((gm.y - f) / e))
            if 0 <= row < height and 0 <= col < width:
                for k, v in enumerate((i, row, col, c + (col + .5) * a, f + (row + .5) * e, np.nan)):
                    out[k].append(np.array([v]))
            continue
        x0, y0, x1, y1 = gm.bounds
        c0, c1 = max(int(np.floor((x0 - c) / a)), 0), min(int(np.ceil((x1 - c) / a)), width)
        r0, r1 = max(int(np.floor((y1 - f) / e)), 0), min(int(np.ceil((y0 - f) / e)), height)
        if c1 <= c0 or r1 <= r0:
            continue
        rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
        rr, cc = rr.ravel(), cc.ravel()
        xs, ys = c + (cc + .5) * a, f + (rr + .5) * e
        inside = shapely.contains_xy(gm, xs, ys)
        if not inside.any():
            continue
        rr, cc, xs, ys = rr[inside], cc[inside], xs[inside], ys[inside]
        d = shapely.distance(gm.boundary, shapely.points(xs, ys))
        for k, v in enumerate((np.full(len(rr), i), rr, cc, xs, ys, d)):
            out[k].append(np.asarray(v))
    if not out[0]:
        return (np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0), np.zeros(0),
                np.zeros(0, np.float32))
    idx, rows, cols, xs, ys, d = (np.concatenate(o) for o in out)
    return idx.astype(np.int64), rows.astype(np.int32), cols.astype(np.int32), xs, ys, d.astype(np.float32)


class CrownSink:
    """Receives the rows of a feature map (features.v2.compute) and writes the cells of the crowns to Parquet."""

    def __init__(self, crowns, out_file, date, mosaic, dtype="int16", metadata=None, batch_rows=200_000,
                 min_dist_edge=0.0):
        self.crowns, self.out_file, self.date, self.mosaic = crowns, out_file, date, mosaic
        self.id_col = crowns.attrs.get("id_col", "crown_id")
        self.keep_cols = list(crowns.attrs.get("keep_cols", []))
        self.min_dist_edge = min_dist_edge or 0.0
        self.dtype, self.metadata, self.batch_rows = dtype, metadata or {}, batch_rows
        self.writer, self.pending, self.n_cells, self.n_crowns = None, [], 0, 0

    def start(self, grid):
        import shapely
        g = self.crowns.to_crs(grid["crs"])
        t, H, W = grid["transform"], grid["height"], grid["width"]
        x0, y1 = t.c, t.f
        x1, y0 = t.c + W * t.a, t.f + H * t.e
        g = g.iloc[g.sindex.query(shapely.box(x0, y0, x1, y1), predicate="intersects")].reset_index(drop=True)
        idx, self.r, self.c, self.x, self.y, self.d = cells_of(list(g.geometry), t, H, W)
        if "dist_edge" in g.columns:          # points of sample.pixels(): distance to the edge of their crown
            self.d = g["dist_edge"].to_numpy(np.float32)[idx]
        if self.min_dist_edge > 0:            # inner buffer applied now (less data); NaN kept
            keep = np.isnan(self.d) | (self.d >= self.min_dist_edge)
            idx, self.r, self.c, self.x, self.y, self.d = (v[keep] for v in (idx, self.r, self.c, self.x, self.y,
                                                                              self.d))
        order = np.argsort(self.r, kind="stable")
        idx = idx[order]
        for k in ("r", "c", "x", "y", "d"):
            setattr(self, k, getattr(self, k)[order])
        import pyarrow as pa
        self.attrs, self.types = {}, {}
        for c in [self.id_col] + self.keep_cols:
            col = g[c]
            if col.dtype == object:           # text with missing values: the type of the whole column, not of a part
                col = col.where(col.notna(), None)
            self.types[c] = pa.array(col, from_pandas=True).type
            self.attrs[c] = col.to_numpy()[idx]
        self.rgbv = np.zeros((len(idx), 3), np.uint8)
        self.vfrac = np.zeros(len(idx), np.float32)
        self.names = [f"f{i:03d}" for i in range(grid["count"])]
        self.n_crowns_in = len(g)
        self.grid = grid

    def rgb(self, r0, means, vfrac):
        """Mean colour (3, n, Wc) and fraction of valid pixels (n, Wc) of the cell rows [r0, r0 + n)."""
        lo, hi = np.searchsorted(self.r, [r0, r0 + means.shape[1]])
        if hi > lo:
            rr, cc = self.r[lo:hi] - r0, self.c[lo:hi]
            self.rgbv[lo:hi] = np.clip(np.round(means[:, rr, cc].T), 0, 255).astype(np.uint8)
            self.vfrac[lo:hi] = vfrac[rr, cc]

    def rows(self, r0, feats, valid):
        from canobsia.features.v2 import quantize
        lo, hi = np.searchsorted(self.r, [r0, r0 + feats.shape[1]])
        if hi <= lo:
            return
        rr, cc = self.r[lo:hi] - r0, self.c[lo:hi]
        ok = valid[rr, cc]
        sel = np.arange(lo, hi)[ok]
        if not len(sel):
            return
        f = feats[:, rr[ok], cc[ok]]                        # (D, cells)
        if self.dtype == "int16":
            f, _ = quantize(f, np.ones(f.shape[1], bool))
        f = np.ascontiguousarray(f.T, dtype=f.dtype if self.dtype == "int16" else np.float32)   # (cells, D)
        self.pending.append((sel, f))
        if sum(len(s) for s, _ in self.pending) >= self.batch_rows:
            self._write()

    def _table(self, sel, f):
        import pyarrow as pa
        cols = {c: pa.array(self.attrs[c][sel], type=self.types[c], from_pandas=True)
                for c in [self.id_col] + self.keep_cols}
        cols.update({
            "date": pa.array(np.full(len(sel), self.date or "", dtype=object), pa.string()).dictionary_encode(),
            "mosaic": pa.array(np.full(len(sel), self.mosaic, dtype=object), pa.string()).dictionary_encode(),
            "row": pa.array(self.r[sel]), "col": pa.array(self.c[sel]),
            "x": pa.array(self.x[sel]), "y": pa.array(self.y[sel]), "dist_edge": pa.array(self.d[sel]),
            "R": pa.array(self.rgbv[sel, 0]), "G": pa.array(self.rgbv[sel, 1]), "B": pa.array(self.rgbv[sel, 2]),
            "valid_frac": pa.array(self.vfrac[sel])})
        ft = pa.int16() if self.dtype == "int16" else pa.float32()
        for i, n in enumerate(self.names):
            cols[n] = pa.array(f[:, i], ft)
        return pa.table(cols)

    def _write(self, force_schema=False):
        import pyarrow.parquet as pq
        if not self.pending and not force_schema:
            return
        if self.pending:
            sel = np.concatenate([s for s, _ in self.pending])
            f = np.concatenate([v for _, v in self.pending])
        else:
            sel, f = np.zeros(0, np.int64), np.zeros((0, len(self.names)), np.float32)
        self.pending = []
        table = self._table(sel, f)
        if self.writer is None:
            meta = dict(table.schema.metadata or {})
            meta[b"canobsia"] = json.dumps(self.metadata, default=str).encode()
            self.writer = pq.ParquetWriter(self.out_file, table.schema.with_metadata(meta), compression="zstd",
                                           compression_level=3)
        self.writer.write_table(table.cast(self.writer.schema))
        self.n_cells += len(sel)

    def close(self):
        self._write(force_schema=self.writer is None)    # no cell: a file with the schema only (mosaic done)
        self.writer.close()
        self.n_crowns = 0
        if self.n_cells:
            import pyarrow.parquet as pq
            ids = pq.read_table(self.out_file, columns=[self.id_col]).column(0)
            self.n_crowns = int(len(ids.unique()))


def read(path, columns=None, float_features=True):
    """Parquet file(s) of extract.run as a pandas DataFrame, features as float32 (int16 x scale)."""
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    files = [path] if os.path.isfile(path) else None
    d = ds.dataset(files or path, format="parquet")
    df = d.to_table(columns=columns).to_pandas()
    meta = json.loads((pq.read_schema((files or sorted(d.files))[0]).metadata or {}).get(b"canobsia", b"{}"))
    if float_features and meta.get("dtype") == "int16":
        fc = [c for c in df.columns if c.startswith("f") and c[1:].isdigit()]
        df[fc] = df[fc].astype(np.float32) * np.float32(meta.get("int16_scale", 1 / 500))
    return df


class _Log:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg, echo=True):
        line = f"{_dt.datetime.now().isoformat(timespec='seconds')} {msg}"
        if echo:
            print(f"[canobsia] {msg}", flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def _atomic_json(path, obj):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def _source_tags(path):
    import rasterio
    with rasterio.open(path) as s:
        tags = {k: v for k, v in s.tags().items() if k.startswith("CANOBS")}
        return tags, {"width": s.width, "height": s.height, "res_m": abs(s.transform.a), "crs": str(s.crs),
                      "bytes": os.path.getsize(path), "mtime": _dt.datetime.fromtimestamp(
                          os.path.getmtime(path)).isoformat(timespec="seconds")}


def _shard(found, shard):
    if not shard:
        return found
    i, n = (int(v) for v in str(shard).split("/"))
    if not 0 <= i < n:
        raise ValueError("shard must be 'i/n' with 0 <= i < n")
    return [m for k, m in enumerate(found) if k % n == i]


def _done(status_file, pq_file):
    if not (os.path.exists(status_file) and os.path.exists(pq_file)):
        return False
    with open(status_file, encoding="utf-8") as f:
        return json.load(f).get("status") == "done"


def run(mosaics, crowns, out_dir, backbones=("dinov2_vits14",), layer=None, id_col=None, keep_cols=None,
        weights=None, weights_dir=None, device="auto", stride=None, tile_size=None, resolution=None,
        resampling=None, precision="auto", dtype="int16", batch_size=8, keep_features=False, pattern=None,
        shard=None, overwrite=False, sigma_frac=0.5, min_valid=0.5, min_dist_edge=0.0, cache_dir=None, extra=None):
    """
    Features of the points (or of the cells of the polygons) of `crowns` (GeoPackage / shapefile) for every
    orthomosaic of `mosaics` (files and/or folders) and every backbone of `backbones`. See the module docstring.

    extra: other sets of points taken from the same feature maps (no second computation), each written in its own
        out_dir with the same layout. A list of dicts {"crowns": file, "out_dir": dir, "id_col": ..., "keep_cols":
        [...], "layer": ..., "dates": [...]}; "dates" (YYYY-MM-DD or YYYYMMDD), if given, limits the set to the
        mosaics of these dates. A mosaic already done for `crowns` but not for an extra set is computed again for
        that set only.

    id_col: column identifying the points / polygons (unique); keep_cols: other columns copied to the output.
    weights: None, a file (one backbone), or a dict {backbone: file}.
    min_dist_edge: only the cells at least this far (m) from the edge of their crown are written (0 = all).
    cache_dir: local folder where each mosaic is copied before being read (mosaics on a network server), then
        deleted; None reads the mosaics where they are.
    Returns the list of the status of the mosaics (one per mosaic and backbone).
    """
    import shutil

    from canobsia import backbones as _bb
    from canobsia import device as _device
    from canobsia import provenance
    from canobsia.features import v2

    if isinstance(backbones, str):
        backbones = [backbones]
    if isinstance(keep_cols, str):
        keep_cols = [keep_cols]
    if dtype not in ("int16", "float32"):
        raise ValueError("dtype must be 'int16' or 'float32'")
    if isinstance(weights, str) and len(backbones) > 1:
        raise ValueError("several backbones: give weights as a dict {backbone: file}")
    found = _mosaics.find(mosaics, pattern=pattern)
    if not found:
        raise FileNotFoundError(f"no orthomosaic (.tif) found in {mosaics}")
    found = _shard(found, shard)
    dev = _device.resolve(device)
    if precision == "auto":
        precision = "fp16" if dev.startswith("cuda") else "fp32"
    g = read_crowns(crowns, layer=layer, id_col=id_col, keep_cols=keep_cols)
    crowns_sha = sha256_file(crowns)
    vers = provenance.versions()
    extras = []
    for k, e in enumerate(extra or []):
        if not e.get("crowns") or not e.get("out_dir"):
            raise ValueError("every extra set needs 'crowns' and 'out_dir'")
        if os.path.abspath(e["out_dir"]) == os.path.abspath(out_dir):
            raise ValueError("an extra set needs its own out_dir")
        kc = e.get("keep_cols")
        ge = read_crowns(e["crowns"], layer=e.get("layer"), id_col=e.get("id_col"),
                         keep_cols=[kc] if isinstance(kc, str) else kc)
        dates = e.get("dates")
        dates = None if dates is None else {str(d).replace("-", "")[:8] for d in
                                            ([dates] if isinstance(dates, str) else dates)}
        extras.append({"g": ge, "crowns": e["crowns"], "out_dir": e["out_dir"], "layer": e.get("layer"),
                       "sha": sha256_file(e["crowns"]), "dates": dates, "name": f"extra{k + 1}"})

    # 1. every backbone: model, parameters frozen in run.json, log ---------------------------------------------
    runs = {}
    try:
        for bb in backbones:
            rdir = os.path.join(out_dir, bb)
            for sub in ("status", "crowns") + (("features",) if keep_features else ()):
                os.makedirs(os.path.join(rdir, sub), exist_ok=True)
            log = _Log(os.path.join(rdir, "log.txt"))
            runs[bb] = {"dir": rdir, "log": log}
            log(f"start on {socket.gethostname()}, device {dev}, {len(found)} mosaic(s)"
                + (f" (shard {shard})" if shard else "") + f", backbone {bb}")
            w = weights.get(bb) if isinstance(weights, dict) else weights
            model, spec, wsrc = _bb.load(bb, weights=w, device=dev, tile_size=tile_size, weights_dir=weights_dir)
            st = stride or spec.stride
            params = {
                "canobsia_feature_version": FEATURE_VERSION, "backbone": bb, "timm_name": spec.timm_name,
                "weights_sha256": wsrc["sha256"], "weights_source": wsrc, "patch_size": spec.patch_size,
                "tile_size": spec.tile_size, "stride": st, "resolution": resolution,
                "resampling": resampling if resolution else None, "precision": precision, "dtype": dtype,
                "int16_scale": v2.INT16_SCALE if dtype == "int16" else None, "sigma_frac": sigma_frac,
                "min_valid": min_valid, "mean": list(spec.mean), "std": list(spec.std),
                "embed_dim": spec.embed_dim, "licence": spec.licence,
                "crowns": os.path.abspath(crowns), "crowns_sha256": crowns_sha, "crowns_layer": layer,
                "id_col": g.attrs["id_col"], "keep_cols": g.attrs["keep_cols"],
                "min_dist_edge": float(min_dist_edge or 0), "n_crowns": len(g), "crowns_crs": str(g.crs),
                "cell_rule": "cell containing the point; cells whose centre is inside the polygon",
            }
            run_file = os.path.join(rdir, "run.json")
            if os.path.exists(run_file):
                with open(run_file, encoding="utf-8") as f:
                    old = json.load(f)["params"]
                diff = {k: (old.get(k), params.get(k)) for k in _FROZEN if old.get(k) != params.get(k)}
                if diff:
                    raise ValueError(f"{run_file}: this run was started with other parameters, its data would not "
                                     f"be comparable. Differences (before, now): {diff}. Use another out_dir.")
            else:
                _atomic_json(run_file, {"params": params, "created": _dt.datetime.now().isoformat(timespec="seconds"),
                                        "host": socket.gethostname(), "versions": vers})
            log(f"parameters: tile {spec.tile_size}, stride {st}, resolution {resolution or 'native'}, "
                f"{precision}, {dtype}, weights {wsrc['sha256'][:12]}")
            runs[bb].update(model=model, spec=spec, stride=st, params=params, meta=dict(params, versions=vers))
            runs[bb]["extras"] = []
            for e in extras:
                edir = os.path.join(e["out_dir"], bb)
                for sub in ("status", "crowns"):
                    os.makedirs(os.path.join(edir, sub), exist_ok=True)
                ep = dict(params, crowns=os.path.abspath(e["crowns"]), crowns_sha256=e["sha"], crowns_layer=e["layer"],
                          id_col=e["g"].attrs["id_col"], keep_cols=e["g"].attrs["keep_cols"], n_crowns=len(e["g"]),
                          crowns_crs=str(e["g"].crs), main_out_dir=os.path.abspath(out_dir),
                          dates=sorted(e["dates"]) if e["dates"] else None)
                erun = os.path.join(edir, "run.json")
                if os.path.exists(erun):
                    with open(erun, encoding="utf-8") as f:
                        old = json.load(f)["params"]
                    diff = {k: (old.get(k), ep.get(k)) for k in _FROZEN if old.get(k) != ep.get(k)}
                    if diff:
                        raise ValueError(f"{erun}: this run was started with other parameters, its data would not "
                                         f"be comparable. Differences (before, now): {diff}. Use another out_dir.")
                else:
                    _atomic_json(erun, {"params": ep, "created": _dt.datetime.now().isoformat(timespec="seconds"),
                                        "host": socket.gethostname(), "versions": vers})
                runs[bb]["extras"].append(dict(e, dir=edir, meta=dict(ep, versions=vers)))

        def log_all(msg):
            for k, r_ in enumerate(runs.values()):
                r_["log"](msg, echo=k == 0)

        # 2. every mosaic, read (and copied) once for all the backbones ------------------------------------------
        results = []
        for i, m in enumerate(found, 1):
            stem = os.path.splitext(os.path.basename(m["path"]))[0]
            todo = []
            mdate = str(m["date"] or "").replace("-", "")[:8]
            for bb, R in runs.items():
                pq_file = os.path.join(R["dir"], "crowns", stem + ".parquet")
                status_file = os.path.join(R["dir"], "status", stem + ".json")
                main_todo = overwrite or not _done(status_file, pq_file)
                ex_todo = []
                for e in R["extras"]:
                    if e["dates"] is not None and mdate not in e["dates"]:
                        continue
                    e_pq = os.path.join(e["dir"], "crowns", stem + ".parquet")
                    e_st = os.path.join(e["dir"], "status", stem + ".json")
                    if overwrite or not _done(e_st, e_pq):
                        ex_todo.append((e, e_pq, e_st))
                if not main_todo:
                    results.append({"backbone": bb, "mosaic": m["path"], "date": m["date"],
                                    "output": pq_file.replace("\\", "/"), "status": "exists"})
                    if not ex_todo:
                        R["log"](f"{i}/{len(found)} {stem}: done before, skipped")
                if main_todo or ex_todo:
                    todo.append((bb, pq_file if main_todo else None, status_file, ex_todo))
            if not todo:
                continue
            local, t_copy = m["path"], None
            try:
                tags, info = _source_tags(m["path"])
            except Exception as e:  # noqa: BLE001
                tags, info = {}, {"error": f"{type(e).__name__}: {e}"}
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
                local = os.path.join(cache_dir, os.path.basename(m["path"]))
                t = time.time()
                try:
                    shutil.copyfile(m["path"], local)
                    t_copy = round(time.time() - t, 1)
                    log_all(f"{i}/{len(found)} {stem}: copied to {cache_dir} in {t_copy} s")
                except Exception as e:  # noqa: BLE001
                    local = None
                    err = f"copy to cache_dir failed: {type(e).__name__}: {e}"
            try:
                for bb, pq_file, status_file, ex_todo in todo:
                    R = runs[bb]
                    R["log"](f"{i}/{len(found)} {stem}" + ("" if pq_file else " (extra point sets only)"))
                    outs = []     # (kind, parquet, status file, sink, result dict)
                    t0 = time.time()
                    feat = (os.path.join(R["dir"], "features", stem + "_feat_v2.tif")
                            if keep_features and pq_file else None)
                    try:
                        if local is None:
                            raise OSError(err)
                        if pq_file:
                            sink = CrownSink(g, pq_file + ".part", m["date"], stem, dtype=dtype,
                                             metadata=dict(R["meta"], mosaic=m["path"], date=m["date"],
                                                           source_tags=tags),
                                             min_dist_edge=min_dist_edge)
                            outs.append(("main", pq_file, status_file, sink))
                        for e, e_pq, e_st in ex_todo:
                            sink = CrownSink(e["g"], e_pq + ".part", m["date"], stem, dtype=dtype,
                                             metadata=dict(e["meta"], mosaic=m["path"], date=m["date"],
                                                           source_tags=tags))
                            outs.append((e["name"], e_pq, e_st, sink))
                        stats = {}
                        v2.compute(local, feat, R["model"], R["spec"], device=dev, stride=R["stride"],
                                   batch_size=batch_size, dtype=dtype, backbone_name=bb, precision=precision,
                                   stats=stats, resolution=resolution, resampling=resampling,
                                   sinks=[o[3] for o in outs], sigma_frac=sigma_frac, min_valid=min_valid)
                        sec = round(time.time() - t0, 1)
                        for kind, pqf, stf, sink in outs:
                            os.replace(pqf + ".part", pqf)
                            r = {"backbone": bb, "mosaic": m["path"], "date": m["date"],
                                 "output": pqf.replace("\\", "/"), "status": "done", "seconds": sec,
                                 "n_cells": sink.n_cells, "n_crowns": sink.n_crowns,
                                 "n_crowns_in_mosaic": sink.n_crowns_in,
                                 "parquet_mb": round(os.path.getsize(pqf) / 2 ** 20, 1), "copy_s": t_copy,
                                 "stats": stats, "point_set": kind}
                            R["log"](f"  done in {sec} s ({kind}): {sink.n_crowns} ids, {sink.n_cells} cells, "
                                     f"{r['parquet_mb']} MB")
                            _atomic_json(stf, dict(r, host=socket.gethostname(), device=dev, batch_size=batch_size,
                                                   finished=_dt.datetime.now().isoformat(timespec="seconds"),
                                                   source=info, source_tags=tags, versions=vers))
                            results.append(r)
                        if feat:
                            provenance.stamp(feat, "FEATURES", {k: R["params"][k] for k in _FROZEN
                                                                if k in R["params"]}
                                             | {"source": m["path"], "versions": vers}, inherit_from=local)
                    except Exception as e:  # noqa: BLE001 - one bad mosaic does not stop the series
                        error = f"{type(e).__name__}: {e}"
                        sec = round(time.time() - t0, 1)
                        R["log"](f"  error: {error}")
                        files = ([(pq_file, status_file, "main")] if pq_file else []) + \
                                [(e_pq, e_st, ex["name"]) for ex, e_pq, e_st in ex_todo]
                        for pqf, stf, kind in files:
                            for p_ in (pqf + ".part",):
                                if os.path.exists(p_):
                                    os.remove(p_)
                            r = {"backbone": bb, "mosaic": m["path"], "date": m["date"],
                                 "output": pqf.replace("\\", "/"), "status": "error", "seconds": sec,
                                 "error": error, "point_set": kind}
                            _atomic_json(stf, dict(r, host=socket.gethostname(), device=dev, batch_size=batch_size,
                                                   finished=_dt.datetime.now().isoformat(timespec="seconds"),
                                                   source=info, source_tags=tags, versions=vers))
                            results.append(r)
                        if feat and os.path.exists(feat):
                            os.remove(feat)
            finally:
                if cache_dir and local and os.path.exists(local):
                    os.remove(local)
        for bb, R in runs.items():
            n = {s_: sum(1 for x in results if x["backbone"] == bb and x["status"] == s_
                         and x.get("point_set", "main") == "main")
                 for s_ in ("done", "exists", "error")}
            R["log"](f"end: {n['done']} done, {n['exists']} done before, {n['error']} error(s)")
        return results
    finally:
        for R in runs.values():
            R["log"].close()
            R.pop("model", None)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def summary(out_dir):
    """Table of the status files of all the runs in out_dir (what is done, what failed)."""
    rows = []
    for bb in sorted(os.listdir(out_dir)):
        sdir = os.path.join(out_dir, bb, "status")
        if not os.path.isdir(sdir):
            continue
        for f in sorted(os.listdir(sdir)):
            if f.endswith(".json"):
                with open(os.path.join(sdir, f), encoding="utf-8") as h:
                    s = json.load(h)
                rows.append({k: s.get(k) for k in ("backbone", "date", "mosaic", "status", "seconds", "n_crowns",
                                                    "n_cells", "parquet_mb", "error", "host", "finished")})
    return rows
