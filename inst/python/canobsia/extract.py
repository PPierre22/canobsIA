"""
Features of the cells of tree crowns (or of points), for series of orthomosaics: the batch of the training data.

For every orthomosaic and every backbone, the feature map is computed (features.v2) and the cells whose centre
lies in a crown polygon (or that contain a point) are written to a Parquet file, one row per cell and crown:

    crown_id, date, mosaic, row, col, x, y, dist_edge, f000 ... f(D-1)

  - row / col: cell of the feature grid of the mosaic; x / y: its centre (CRS of the mosaic);
  - dist_edge: distance (m) from the centre of the cell to the edge of the crown (NaN for points). All the cells of
    the crown are kept: the inner buffer of the article (2 m) is a filter `dist_edge >= 2` applied afterwards, and
    can be changed without computing anything again;
  - f000...: features, int16 x scale (Parquet metadata "canobsia", default 1/500) or float32;
  - cells without data (outside the mosaic) are not written. A cell can appear for two crowns that overlap.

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
           "crowns_sha256", "crowns_layer", "id_col", "min_dist_edge", "canobsia_feature_version")
FEATURE_VERSION = "v2"


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_crowns(crowns, layer=None, id_col=None):
    """GeoDataFrame of the crowns (or points) with a column crown_id."""
    import geopandas as gpd
    g = gpd.read_file(crowns, layer=layer)
    if g.crs is None:
        raise ValueError(f"{crowns}: no coordinate reference system")
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()
    if id_col is None:
        id_col = "crown_id" if "crown_id" in g.columns else None
    if id_col is None:
        g["crown_id"] = np.arange(1, len(g) + 1)
    else:
        if id_col not in g.columns:
            raise ValueError(f"{crowns}: no column {id_col!r} (columns: {', '.join(map(str, g.columns))})")
        if g[id_col].duplicated().any():
            raise ValueError(f"{crowns}: column {id_col!r} has duplicated values")
        g["crown_id"] = g[id_col]
    kinds = set(g.geom_type)
    if not kinds <= {"Polygon", "MultiPolygon", "Point"}:
        raise ValueError(f"{crowns}: polygons (crowns) or points expected, found {sorted(kinds)}")
    return g[["crown_id", "geometry"]].reset_index(drop=True)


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
        self.min_dist_edge = min_dist_edge or 0.0
        self.dtype, self.metadata, self.batch_rows = dtype, metadata or {}, batch_rows
        self.writer, self.pending, self.n_cells, self.n_crowns = None, [], 0, 0

    def start(self, grid):
        g = self.crowns.to_crs(grid["crs"])
        t, H, W = grid["transform"], grid["height"], grid["width"]
        x0, y1 = t.c, t.f
        x1, y0 = t.c + W * t.a, t.f + H * t.e
        g = g.iloc[g.sindex.query(__import__("shapely").box(x0, y0, x1, y1), predicate="intersects")]
        idx, self.r, self.c, self.x, self.y, self.d = cells_of(list(g.geometry), t, H, W)
        if self.min_dist_edge > 0:            # inner buffer applied now (less data); points (NaN) kept
            keep = np.isnan(self.d) | (self.d >= self.min_dist_edge)
            idx, self.r, self.c, self.x, self.y, self.d = (v[keep] for v in (idx, self.r, self.c, self.x, self.y,
                                                                              self.d))
        self.ids = g["crown_id"].to_numpy()[idx]
        order = np.argsort(self.r, kind="stable")
        for k in ("r", "c", "x", "y", "d", "ids"):
            setattr(self, k, getattr(self, k)[order])
        self.names = [f"f{i:03d}" for i in range(grid["count"])]
        self.n_crowns_in = len(g)
        self.grid = grid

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

    def _write(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        if not self.pending:
            return
        sel = np.concatenate([s for s, _ in self.pending])
        f = np.concatenate([v for _, v in self.pending])
        self.pending = []
        cols = {"crown_id": pa.array(self.ids[sel]),
                "date": pa.array(np.full(len(sel), self.date or ""), pa.string()).dictionary_encode(),
                "mosaic": pa.array(np.full(len(sel), self.mosaic), pa.string()).dictionary_encode(),
                "row": pa.array(self.r[sel]), "col": pa.array(self.c[sel]),
                "x": pa.array(self.x[sel]), "y": pa.array(self.y[sel]), "dist_edge": pa.array(self.d[sel])}
        for i, n in enumerate(self.names):
            cols[n] = pa.array(f[:, i])
        table = pa.table(cols)
        if self.writer is None:
            meta = dict(table.schema.metadata or {})
            meta[b"canobsia"] = json.dumps(self.metadata, default=str).encode()
            self.writer = pq.ParquetWriter(self.out_file, table.schema.with_metadata(meta), compression="zstd",
                                           compression_level=3)
        self.writer.write_table(table.cast(self.writer.schema))
        self.n_cells += len(sel)

    def close(self):
        self._write()
        if self.writer is None:       # no cell: an empty file with the schema, so that the mosaic counts as done
            import pyarrow as pa
            import pyarrow.parquet as pq
            fields = [("crown_id", pa.array(self.ids[:0]).type), ("date", pa.string()), ("mosaic", pa.string()),
                      ("row", pa.int32()), ("col", pa.int32()), ("x", pa.float64()), ("y", pa.float64()),
                      ("dist_edge", pa.float32())]
            ft = pa.int16() if self.dtype == "int16" else pa.float32()
            schema = pa.schema(fields + [(n, ft) for n in self.names],
                               metadata={b"canobsia": json.dumps(self.metadata, default=str).encode()})
            pq.write_table(schema.empty_table(), self.out_file)
        else:
            self.writer.close()
        self.n_crowns = int(len(np.unique(self.ids))) if self.n_cells else 0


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

    def __call__(self, msg):
        line = f"{_dt.datetime.now().isoformat(timespec='seconds')} {msg}"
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


def run(mosaics, crowns, out_dir, backbones=("dinov2_vits14",), layer=None, id_col=None, weights=None,
        weights_dir=None, device="auto", stride=None, tile_size=None, resolution=None, resampling=None,
        precision="auto", dtype="int16", batch_size=8, keep_features=False, pattern=None, shard=None,
        overwrite=False, sigma_frac=0.5, min_valid=0.5, min_dist_edge=0.0):
    """
    Features of the cells of the crowns `crowns` (GeoPackage / shapefile of polygons or points) for every
    orthomosaic of `mosaics` (files and/or folders) and every backbone of `backbones`. See the module docstring.

    weights: None, a file (one backbone), or a dict {backbone: file}.
    min_dist_edge: only the cells at least this far (m) from the edge of their crown are written (0 = all the cells,
        the inner buffer is then chosen when the data are read). Returns the list of the status of the mosaics.
    """
    from canobsia import backbones as _bb
    from canobsia import device as _device
    from canobsia import provenance
    from canobsia.features import v2

    if isinstance(backbones, str):
        backbones = [backbones]
    if dtype not in ("int16", "float32"):
        raise ValueError("dtype must be 'int16' or 'float32'")
    found = _mosaics.find(mosaics, pattern=pattern)
    if not found:
        raise FileNotFoundError(f"no orthomosaic (.tif) found in {mosaics}")
    found = _shard(found, shard)
    dev = _device.resolve(device)
    if precision == "auto":
        precision = "fp16" if dev.startswith("cuda") else "fp32"
    g = read_crowns(crowns, layer=layer, id_col=id_col)
    crowns_sha = sha256_file(crowns)
    results = []
    for bb in backbones:
        rdir = os.path.join(out_dir, bb)
        for sub in ("status", "crowns") + (("features",) if keep_features else ()):
            os.makedirs(os.path.join(rdir, sub), exist_ok=True)
        log = _Log(os.path.join(rdir, "log.txt"))
        try:
            w = weights.get(bb) if isinstance(weights, dict) else weights
            if w is not None and len(backbones) > 1 and not isinstance(weights, dict):
                raise ValueError("several backbones: give weights as a dict {backbone: file}")
            log(f"start on {socket.gethostname()}, device {dev}, {len(found)} mosaic(s)"
                + (f" (shard {shard})" if shard else "") + f", backbone {bb}")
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
                "id_col": id_col, "min_dist_edge": float(min_dist_edge or 0),
                "n_crowns": len(g), "crowns_crs": str(g.crs),
                "cell_rule": "centre of the cell inside the polygon; cell containing the point",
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
                                        "host": socket.gethostname(), "versions": provenance.versions()})
            log(f"parameters: tile {spec.tile_size}, stride {st}, resolution {resolution or 'native'}, "
                f"{precision}, {dtype}, weights {wsrc['sha256'][:12]}")
            meta = dict(params, versions=provenance.versions())
            for i, m in enumerate(found, 1):
                stem = os.path.splitext(os.path.basename(m["path"]))[0]
                pq_file = os.path.join(rdir, "crowns", stem + ".parquet")
                status_file = os.path.join(rdir, "status", stem + ".json")
                r = {"backbone": bb, "mosaic": m["path"], "date": m["date"], "output": pq_file.replace("\\", "/")}
                if not overwrite and os.path.exists(status_file) and os.path.exists(pq_file):
                    with open(status_file, encoding="utf-8") as f:
                        if json.load(f).get("status") == "done":
                            r["status"] = "exists"
                            log(f"{i}/{len(found)} {stem}: done before, skipped")
                            results.append(r)
                            continue
                log(f"{i}/{len(found)} {stem}")
                t0 = time.time()
                part = pq_file + ".part"
                feat = os.path.join(rdir, "features", stem + "_feat_v2.tif") if keep_features else None
                info, tags = {}, {}
                try:
                    tags, info = _source_tags(m["path"])
                    sink = CrownSink(g, part, m["date"], stem, dtype=dtype,
                                     metadata=dict(meta, mosaic=m["path"], date=m["date"], source_tags=tags),
                                     min_dist_edge=min_dist_edge)
                    stats = {}
                    v2.compute(m["path"], feat, model, spec, device=dev, stride=st, batch_size=batch_size,
                               dtype=dtype, backbone_name=bb, precision=precision, stats=stats,
                               resolution=resolution, resampling=resampling, sinks=[sink],
                               sigma_frac=sigma_frac, min_valid=min_valid)
                    os.replace(part, pq_file)
                    if feat:
                        provenance.stamp(feat, "FEATURES", {k: params[k] for k in _FROZEN if k in params}
                                         | {"source": m["path"], "versions": provenance.versions()},
                                         inherit_from=m["path"])
                    r.update(status="done", seconds=round(time.time() - t0, 1), n_cells=sink.n_cells,
                             n_crowns=sink.n_crowns, n_crowns_in_mosaic=sink.n_crowns_in,
                             parquet_mb=round(os.path.getsize(pq_file) / 2 ** 20, 1), stats=stats)
                    log(f"  done in {r['seconds']} s: {sink.n_crowns} crowns, {sink.n_cells} cells, "
                        f"{r['parquet_mb']} MB")
                except Exception as e:  # noqa: BLE001 - one bad mosaic does not stop the series
                    r.update(status="error", seconds=round(time.time() - t0, 1), error=f"{type(e).__name__}: {e}")
                    log(f"  error: {r['error']}")
                    for p in (part, feat):
                        if p and os.path.exists(p):
                            os.remove(p)
                _atomic_json(status_file, dict(r, host=socket.gethostname(), device=dev, batch_size=batch_size,
                                               finished=_dt.datetime.now().isoformat(timespec="seconds"),
                                               source=info, source_tags=tags, versions=provenance.versions()))
                results.append(r)
            n = {s: sum(1 for x in results if x["backbone"] == bb and x["status"] == s)
                 for s in ("done", "exists", "error")}
            log(f"end: {n['done']} done, {n['exists']} done before, {n['error']} error(s)")
        finally:
            log.close()
        del model
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return results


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
