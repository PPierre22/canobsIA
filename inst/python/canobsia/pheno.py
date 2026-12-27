"""
Phenophases of tree crowns (leafy L, leafless D, flush F, partly leafless D-L) from series of orthomosaics.

Two trained models are stored in canobsia/models/ (pheno_<name>.json for the description, pheno_<name>.npz for the
weights, read with numpy without pickle):

  - tempcnn_couronne: one prediction per crown and date. For every image of a crown, the model reads the mean
    DINOv3 features and the mean colour (gcc, rcc, brightness) of the crown on that image and on the 2 images before
    and the 2 images after (about +-1 month), plus the number of days since the previous image (TempCNN).
    Neither the date, the species, the site nor the temperament is an input.
  - tempcnn_pixel: one prediction per cell of the DINOv3 grid (16 x 16 pixels, 0.8 m at 5 cm), same window, inputs
    reduced to 64 principal axes of the features plus the colour of the cell. Used for the maps; crown labels can be
    derived from the maps by the shares of D, F and L cells in the crown (crowns_from_maps).

The order of the images is the order of the dates read in the names of the mosaics (YYYYMMDD, see mosaics.find):
every date must be readable, unique per site, and a site needs at least 5 dates (the image predicted, 2 before and
2 after).
"""
import datetime as _dt
import glob
import json
import os
import re
import time

import numpy as np

from canobsia import mosaics as _mosaics

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MIN_DATES = 5
NODATA_U8 = 255


# ── models ────────────────────────────────────────────────────────────────────────────────────────────────────────
def available():
    """The phenophase models stored in the package: name, scale, backbone, inputs, validation F1."""
    out = []
    for f in sorted(glob.glob(os.path.join(MODELS_DIR, "pheno_*.json"))):
        with open(f, encoding="utf-8") as h:
            m = json.load(h)
        cv = m.get("apprentissage", {}).get("F1_validation_croisee") or {}
        out.append({"model": m["nom"], "scale": m["echelle"], "backbone": m["backbone"],
                    "classes": "/".join(m["architecture"]["sorties"]), "description": m.get("description", ""),
                    "F1_D": cv.get("D"), "F1_F": cv.get("F"), "F1_DL": cv.get("DL"), "version": m.get("version")})
    return out


def _model_files(name):
    j = os.path.join(MODELS_DIR, f"pheno_{name}.json")
    if not os.path.exists(j):
        known = ", ".join(m["model"] for m in available())
        raise ValueError(f"unknown phenophase model {name!r} (available: {known})")
    return j, os.path.join(MODELS_DIR, f"pheno_{name}.npz")


def _split(n, k=3):
    return [n // k + (i < n % k) for i in range(k)]


def _tempcnn(n_in, before, after, h=64, n_out=4):
    """The TempCNN of the training (3 convolutions; the window is exactly `before` images before, `after` after)."""
    import torch.nn as nn

    class TempCNN(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            for i, (b, a) in enumerate(zip(_split(before), _split(after))):
                layers += [nn.ConstantPad1d((b, a), 0.), nn.Conv1d(n_in if i == 0 else h, h, b + a + 1),
                           nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3)]
            self.conv = nn.Sequential(*layers)
            self.out = nn.Conv1d(h, n_out, 1)

        def forward(self, x):                       # x: (batch, time, inputs) -> (batch, time, classes)
            return self.out(self.conv(x.transpose(1, 2))).transpose(1, 2)

    return TempCNN()


def load(name, device="cpu"):
    """(torch model in eval mode, description dict, arrays dict) of a stored phenophase model."""
    import torch
    jf, nf = _model_files(name)
    with open(jf, encoding="utf-8") as h:
        meta = json.load(h)
    arr = dict(np.load(nf, allow_pickle=False))
    a = meta["architecture"]
    m = _tempcnn(a["n_in"], a["avant"], a["apres"], a.get("h", 64), len(a["sorties"]))
    state = {k[2:].replace("__", "."): torch.from_numpy(v) for k, v in arr.items() if k.startswith("w_")}
    m.load_state_dict(state)
    m.eval().requires_grad_(False).to(device)
    return m, meta, arr


def gap_input(dates):
    """Input 'days since the previous image' of a sorted series of ISO dates (first image: 60 days, max 120)."""
    d = np.array([_dt.date.fromisoformat(x).toordinal() for x in dates], dtype=float)
    g = np.diff(d, prepend=d[0] - 60) if len(d) else d
    return (np.log1p(np.clip(g, 0, 120)) / np.log1p(120)).astype(np.float32)


def _predict_series(model, series, device="cpu", batch=256):
    """Probabilities for a list of (time, inputs) float32 arrays; returns a list of (time, classes) arrays."""
    import torch
    out = [None] * len(series)
    order = np.argsort([len(s) for s in series])
    with torch.no_grad():
        for b in range(0, len(order), batch):
            ids = order[b:b + batch]
            T = max(len(series[i]) for i in ids)
            x = np.zeros((len(ids), T, series[ids[0]].shape[1]), np.float32)
            for j, i in enumerate(ids):
                x[j, :len(series[i])] = series[i]
            p = torch.softmax(model(torch.from_numpy(x).to(device)), -1).cpu().numpy()
            for j, i in enumerate(ids):
                out[i] = p[j, :len(series[i])]
    return out


def decide(P, meta):
    """Labels from the probabilities, by the thresholds of the model (tuned for the best F1 of each class)."""
    s = meta["seuils"]
    o = np.full(len(P), "L", dtype=object)
    if P.shape[1] == 4:                          # L, D, F, DL
        o[P[:, 3] / np.maximum(P[:, 0] + P[:, 3], 1e-9) > s["DL_parmi_L_DL"]] = "DL"
    o[P[:, 2] / np.maximum(1 - P[:, 1], 1e-9) > s["F_parmi_nonD"]] = "F"
    o[P[:, 1] > s["D"]] = "D"
    return o


def crown_rule(share_D, share_F, share_L, meta):
    """Crown label from the shares of cells predicted D, F and L (rule of the pixel model)."""
    r = meta["regle_couronne"]
    o = np.full(len(share_D), "L", dtype=object)
    D = share_D >= r["part_D"]
    o[D & (share_L >= r["part_L"])] = "DL"
    o[D & (share_L < r["part_L"])] = "D"
    o[share_F >= r["part_F"]] = "F"
    return o


# ── mosaics: dates and sites ──────────────────────────────────────────────────────────────────────────────────────
def site_of(name):
    """Site in a canobsR name <YYYYMMDD>_<site>_ORTHO...: the part after the date, else ''."""
    m = re.match(r"^\d{8}_([^_]+)", os.path.basename(name))
    return m.group(1) if m else ""


def check_series(mosaics, pattern=None, min_dates=MIN_DATES):
    """
    The mosaics of `mosaics` (files and/or folders) sorted by site and date, after the checks that the models need:
    a readable date in every name, one mosaic per site and date, at least `min_dates` dates per site.
    Returns a list of dicts {path, name, date, site}.
    """
    found = _mosaics.find(mosaics, pattern=pattern)
    if not found:
        raise FileNotFoundError(f"no orthomosaic (.tif) found in {mosaics}")
    bad = [m["name"] for m in found if not m["date"]]
    if bad:
        raise ValueError(f"no date YYYYMMDD in the name of {len(bad)} mosaic(s), the order of the images cannot be "
                         f"checked: {bad[:5]}")
    for m in found:
        m["site"] = site_of(m["name"])
    seen, dup = {}, []
    for m in found:
        k = (m["site"], m["date"])
        if k in seen:
            dup.append(f"{seen[k]} / {m['name']}")
        seen[k] = m["name"]
    if dup:
        raise ValueError(f"several mosaics for one site and date (keep one, or use pattern=): {dup[:5]}")
    for s in sorted({m["site"] for m in found}):
        n = sum(m["site"] == s for m in found)
        if n < min_dates:
            raise ValueError(f"site {s or '?'}: {n} date(s); the model needs at least {min_dates} (the image "
                             f"predicted, 2 before and 2 after)")
    found.sort(key=lambda m: (m["site"], m["date"]))
    return found


# ── crowns ────────────────────────────────────────────────────────────────────────────────────────────────────────
def crown_means(parquet, id_col, keep_cols=(), min_cells=3, n_features=384):
    """
    Mean features and colour of every crown on one mosaic, from a Parquet file of extract.run, as in the training:
    cells entirely inside the mosaic (valid_frac >= 1), at least `min_cells` per crown, colour of a cell
    s = max(R+G+B, 1), gcc = G/s, rcc = R/s, bri = s/3.
    """
    from canobsia import extract as _ex
    fc = [f"f{i:03d}" for i in range(n_features)]
    t = _ex.read(parquet, columns=[id_col, *keep_cols, "R", "G", "B", "valid_frac", *fc])
    t = t[t["valid_frac"] >= 1].copy()         # copy: one block (the reader builds the columns one by one)
    if not len(t):
        return t.iloc[:0]
    R, G, B = (t[c].astype(np.float32).values for c in "RGB")
    s = np.maximum(R + G + B, 1)
    t = t.assign(gcc=G / s, rcc=R / s, bri=s / 3)
    import pandas as pd
    g = t.groupby(id_col, sort=False)
    out = pd.concat([g[fc + ["gcc", "rcc", "bri"]].mean(), g.size().rename("n_cells")]
                    + [g[c].first() for c in keep_cols], axis=1)
    return out[out["n_cells"] >= min_cells].reset_index()


def predict_crowns(means, model="tempcnn_couronne", device="cpu", id_col="crown_id"):
    """
    Phenophase of every crown x date of `means` (DataFrame: site, date, id_col, inputs of the model). Each crown is a
    series of its images sorted by date (per site). Adds P_L, P_D, P_F, P_DL, label, n_before, n_after (images of
    the crown in the window before / after, at most 2).
    """
    m, meta, arr = load(model, device)
    cols = meta["entrees"]
    d = means.sort_values(["site", id_col, "date"]).reset_index(drop=True)
    X = (np.nan_to_num(d[cols].values.astype(np.float32)) - arr["mu"]) / arr["sd"]
    keys = d["site"].astype(str) + "\x00" + d[id_col].astype(str)
    cut = np.r_[0, np.where(keys.values[1:] != keys.values[:-1])[0] + 1, len(d)]
    series, rows = [], []
    before, after = meta["architecture"]["avant"], meta["architecture"]["apres"]
    nb, na = np.zeros(len(d), int), np.zeros(len(d), int)
    for a, b in zip(cut[:-1], cut[1:]):
        series.append(np.c_[X[a:b], gap_input(d["date"].values[a:b])])
        rows.append((a, b))
        k = np.arange(b - a)
        nb[a:b], na[a:b] = np.minimum(k, before), np.minimum(b - a - 1 - k, after)
    P = np.zeros((len(d), len(meta["architecture"]["sorties"])), np.float32)
    for (a, b), p in zip(rows, _predict_series(m, series, device)):
        P[a:b] = p
    out = d.drop(columns=[c for c in cols if c not in ("gcc", "rcc", "bri")])
    for i, c in enumerate(meta["architecture"]["sorties"]):
        out["P_" + c] = np.round(P[:, i], 4)
    out["label"] = decide(P, meta)
    out["n_before"], out["n_after"] = nb, na
    return out


def crowns(mosaics, crowns, out_file, model="tempcnn_couronne", work_dir=None, id_col=None, keep_cols=None,
           layer=None, device="auto", batch_size=8, weights=None, weights_dir=None, pattern=None, cache_dir=None,
           shard=None, overwrite=False):
    """
    Phenophase of every crown of `crowns` (GeoPackage) on every mosaic of `mosaics`, written to `out_file` (CSV:
    one row per crown and date). The features of the crowns are extracted first by extract.run in
    `work_dir` (default: <out_file without extension>_features), with the settings of the training; this is the
    heavy step (GPU advised). It restarts where it stopped, and an existing extraction is reused.
    """
    import pandas as pd
    from canobsia import extract as _ex
    from canobsia import device as _device

    t0 = time.time()
    if os.path.exists(out_file) and not overwrite:
        raise ValueError(f"{out_file} exists (overwrite=True to replace it)")
    _, meta, _ = load(model)
    if meta["echelle"] != "couronne":
        raise ValueError(f"model {model!r} works on {meta['echelle']}s, not on crowns: see crowns_from_maps")
    found = check_series(mosaics, pattern=pattern)
    work_dir = work_dir or os.path.splitext(out_file)[0] + "_features"
    ext = meta["extraction"]
    status = _ex.run([m["path"] for m in found], crowns, work_dir, backbones=(meta["backbone"],), layer=layer,
                     id_col=id_col, keep_cols=keep_cols, weights=weights, weights_dir=weights_dir, device=device,
                     resolution=ext["resolution"], precision=ext["precision"], dtype="int16", batch_size=batch_size,
                     cache_dir=cache_dir, shard=shard)
    err = [s for s in status if s.get("status") == "error"]
    if err:
        raise RuntimeError(f"extraction failed for {len(err)} mosaic(s), see {work_dir}/{meta['backbone']}/log.txt: "
                           f"{err[0].get('error')}")
    if shard:
        return {"output": None, "status": "extraction done for this shard; run again without shard to predict",
                "seconds": round(time.time() - t0, 1)}
    g = _ex.read_crowns(crowns, layer=layer, id_col=id_col, keep_cols=keep_cols)
    idc, kc = g.attrs["id_col"], g.attrs["keep_cols"]
    parts = []
    for m in found:
        f = os.path.join(work_dir, meta["backbone"], "crowns", os.path.splitext(m["name"])[0] + ".parquet")
        if not os.path.exists(f):
            raise FileNotFoundError(f"no extraction for {m['name']} ({f})")
        cm = crown_means(f, idc, kc, min_cells=ext["min_cellules"])
        if len(cm):
            parts.append(cm.assign(site=m["site"], date=m["date"], mosaic=m["name"]))
    if not parts:
        raise ValueError("no crown has 3 cells entirely inside a mosaic: are the crowns on these mosaics?")
    res = predict_crowns(pd.concat(parts, ignore_index=True), model, _device.resolve("cpu"), id_col=idc)
    first = ["site", idc, *kc, "date", "mosaic", "n_cells"]
    res = res[first + [c for c in res.columns if c not in first]]
    os.makedirs(os.path.dirname(os.path.abspath(out_file)) or ".", exist_ok=True)
    res.to_csv(out_file, index=False)
    n_cr = res.groupby("site")[idc].nunique().sum()
    return {"output": os.path.abspath(out_file).replace("\\", "/"), "status": "done", "model": model,
            "n_crowns": int(n_cr), "n_rows": int(len(res)), "n_dates": len(found),
            "sites": sorted(res["site"].unique().tolist()), "id_col": idc, "keep_cols": kc,
            "seconds": round(time.time() - t0, 1)}


# ── maps ──────────────────────────────────────────────────────────────────────────────────────────────────────────
class CellSink:
    """
    Receives the rows of a feature map (features.v2.compute) and writes, for every cell, the inputs of the pixel
    model: the 64 principal axes of the features and the colour (gcc, rcc, bri), int16 with one scale per band.
    Cells with less than `min_valid` of their pixels inside the mosaic are nodata.
    """
    SCALES = None

    def __init__(self, out_file, pca_mu, pca_W, min_valid=0.5):
        self.out_file, self.mu, self.W, self.min_valid = out_file, pca_mu, pca_W, min_valid
        k = pca_W.shape[1]
        self.scales = [1 / 5000] * k + [1 / 20000, 1 / 20000, 1 / 100]

    def start(self, grid):
        import rasterio
        self.H, self.W_ = grid["height"], grid["width"]
        self.col = np.zeros((3, self.H, self.W_), np.float32)
        self.vf = np.zeros((self.H, self.W_), np.float32)
        prof = {"driver": "GTiff", "width": self.W_, "height": self.H, "count": len(self.scales), "crs": grid["crs"],
                "transform": grid["transform"], "dtype": "int16", "nodata": -32768, "tiled": True,
                "blockxsize": 256, "blockysize": 256, "compress": "deflate", "predictor": 2, "interleave": "pixel",
                "BIGTIFF": "IF_SAFER"}
        self.dst = rasterio.open(self.out_file + ".part", "w+", **prof)
        self.valid = np.zeros((self.H, self.W_), bool)

    def rgb(self, r0, means, vfrac):
        n = means.shape[1]
        self.col[:, r0:r0 + n] = means
        self.vf[r0:r0 + n] = vfrac

    def rows(self, r0, feats, valid):
        from rasterio.windows import Window
        D, n, Wc = feats.shape
        f = feats.reshape(D, -1).T
        z = ((np.nan_to_num(f) - self.mu) @ self.W).T.reshape(-1, n, Wc)
        q = np.round(z / np.array(self.scales[:z.shape[0]], np.float32)[:, None, None])
        q = np.clip(q, -32767, 32767).astype(np.int16)
        self.valid[r0:r0 + n] = valid
        q[:, ~valid] = -32768
        self.dst.write(q, indexes=list(range(1, z.shape[0] + 1)), window=Window(0, r0, Wc, n))

    def close(self):
        R, G, B = self.col[0], self.col[1], self.col[2]
        s = np.maximum(R + G + B, 1)
        c = np.stack([G / s, R / s, s / 3])
        ok = self.valid & (self.vf >= self.min_valid)
        q = np.clip(np.round(c / np.array(self.scales[-3:], np.float32)[:, None, None]), -32767, 32767).astype(np.int16)
        q[:, ~ok] = -32768
        k = len(self.scales)
        self.dst.write(q, indexes=[k - 2, k - 1, k])
        if not ok.all():              # cells of the features valid but with too few pixels inside: nodata
            from rasterio.windows import Window
            for r in range(0, self.H, 512):
                blk = self.dst.read(list(range(1, k - 2)), window=Window(0, r, self.W_, min(512, self.H - r)))
                blk[:, ~ok[r:r + 512]] = -32768
                self.dst.write(blk, indexes=list(range(1, k - 2)), window=Window(0, r, self.W_, min(512, self.H - r)))
        self.dst.scales = self.scales
        self.dst.close()
        os.replace(self.out_file + ".part", self.out_file)


def _cells_pass(m, out_file, net, spec, arr, device, stride, batch_size, precision, resolution, shift, verbose):
    """Pass 1 for one mosaic and one grid shift: inputs of the pixel model on the DINOv3 grid, written to out_file."""
    from canobsia.features import v2
    sink = CellSink(out_file, arr["pca_mu"], arr["pca_W"])
    v2.compute(m["path"], None, net, spec, device=device, stride=stride, batch_size=batch_size, precision=precision,
               resolution=resolution, sinks=[sink], verbose=verbose, shift=shift if any(shift) else None)


def maps(mosaics, out_dir, model="tempcnn_pixel", work_dir=None, fine=False, device="auto", batch_size=8,
         weights=None, weights_dir=None, pattern=None, block=128, keep_work=False, dtype="uint8", shard=None,
         step="all", overwrite=False, verbose=True, mask=None, mask_value=None):
    """
    Maps of phenophase probabilities, one GeoTIFF per mosaic: 3 bands P(L), P(D), P(F) on the DINOv3 grid
    (one cell = 16 x 16 pixels of the mosaic, 0.8 m at 5 cm), covering the whole mosaic (overlapping tiles with
    Gaussian weights, no gap between tiles).

    Two passes, so that each can be split over GPUs or the nodes of a cluster (`shard` "i/n"):
      1. step "cells": every mosaic alone (GPU): DINOv3, then the 64 principal axes and the colour of every cell,
         written to work_dir (int16, about 6 times smaller than the 384 features).
      2. step "maps": the site by blocks of `block` x `block` cells: the series of every cell, the TempCNN, the
         probabilities of every date.
    step "all" runs both. fine=True: grid of half a cell (0.4 m at 5 cm), from 4 grids moved by half a cell:
    4 times the computation of pass 1, and maps 4 times larger. shard: pass 1 shares the mosaics, pass 2 the sites.

    mask: raster (any grid, resolution or CRS) of the areas to leave out of the maps (river, rock...), as in
    terra::mask: a map cell is set to nodata where the mask, at the centre of the cell, equals one of `mask_value`
    (a number or a list), or is nodata when `mask_value` is None. Masked cells are not computed in pass 2. A mask
    of another site (no overlap with the maps) is refused.
    """
    from canobsia import backbones as _bb
    from canobsia import device as _device
    from canobsia.extract import _shard

    t0 = time.time()
    _, meta, arr = load(model)
    if meta["echelle"] != "pixel":
        raise ValueError(f"model {model!r} works on {meta['echelle']}s: use a pixel model for the maps")
    if dtype not in ("uint8", "float32"):
        raise ValueError("dtype must be 'uint8' or 'float32'")
    found = check_series(mosaics, pattern=pattern)
    work_dir = work_dir or os.path.join(out_dir, "_work")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    ext = meta["extraction"]
    dev = _device.resolve(device)
    precision = ext["precision"] if dev.startswith("cuda") else "fp32"
    shifts = [(0, 0)]
    report = {"pass1": [], "pass2": []}
    # 1. cells ----------------------------------------------------------------------------------------------------
    if step in ("all", "cells"):
        net, spec, _ = _bb.load(meta["backbone"], weights=weights, device=dev, weights_dir=weights_dir)
        p = spec.patch_size
        if fine:
            shifts = [(0, 0), (p // 2, 0), (0, p // 2), (p // 2, p // 2)]
            print(f"[canobsia] fine grid: {len(shifts)} passes of DINOv3 per mosaic (4 times the time)", flush=True)
        todo = _shard(found, shard)
        for i, m in enumerate(todo):
            for sh in shifts:
                f = _cell_file(work_dir, m, sh)
                if os.path.exists(f) and not overwrite:
                    report["pass1"].append({"mosaic": m["name"], "shift": list(sh), "status": "exists"})
                    continue
                t = time.time()
                if verbose:
                    print(f"[canobsia] cells {i + 1}/{len(todo)} {m['name']}" + (f" shift {sh}" if fine else ""),
                          flush=True)
                _cells_pass(m, f, net, spec, arr, dev, spec.stride, batch_size, precision, ext["resolution"], sh,
                            verbose)
                report["pass1"].append({"mosaic": m["name"], "shift": list(sh), "status": "done",
                                        "seconds": round(time.time() - t, 1)})
        del net
    elif fine:
        shifts = [(0, 0), (8, 0), (0, 8), (8, 8)]
    # 2. maps -----------------------------------------------------------------------------------------------------
    if step in ("all", "maps"):
        for site in _shard(sorted({m["site"] for m in found}), shard):
            ms = [m for m in found if m["site"] == site]
            report["pass2"] += _maps_pass(ms, out_dir, work_dir, model, shifts, block, dtype, overwrite,
                                          _device.resolve(device), verbose, mask, mask_value)
        if not keep_work and not shard:
            for m in found:
                for sh in shifts:
                    f = _cell_file(work_dir, m, sh)
                    if os.path.exists(f):
                        os.remove(f)
    report["seconds"] = round(time.time() - t0, 1)
    report["out_dir"] = os.path.abspath(out_dir).replace("\\", "/")
    return report


def _cell_file(work_dir, m, shift):
    s = "" if shift == (0, 0) else f"_s{shift[0]}_{shift[1]}"
    return os.path.join(work_dir, os.path.splitext(m["name"])[0] + f"_cells{s}.tif")


def _map_file(out_dir, m, fine):
    return os.path.join(out_dir, os.path.splitext(m["name"])[0] + ("_pheno_fine.tif" if fine else "_pheno.tif"))


def _union_grid(files):
    """Common grid (transform, height, width, crs) of rasters of the same pixel size, aligned on the first one."""
    import rasterio
    tr, crs, ext = None, None, [np.inf, -np.inf, -np.inf, np.inf]
    shifted = []
    for f in files:
        with rasterio.open(f) as s:
            t = s.transform
            if tr is None:
                tr, crs = t, s.crs
            # canobsR's aligned mosaics share a grid up to rounding of the pixel size (about 1e-7 relative):
            # accepted up to 1e-5 relative, i.e. less than 1/16 of a cell over 100 000 pixels
            elif abs(t.a - tr.a) > 1e-5 * abs(tr.a) or abs(t.e - tr.e) > 1e-5 * abs(tr.e) or s.crs != crs:
                raise ValueError(f"{os.path.basename(f)}: other pixel size or CRS than the first mosaic: the "
                                 "mosaics of a site must share one grid (ORTHO_aligned of canobsR)")
            # the cell grid of a mosaic starts at its own corner: two mosaics whose corners differ by a number of
            # pixels that is not a multiple of the patch size have cell grids shifted by a fraction of a cell. Such a
            # mosaic is read at the nearest cell of the common grid (error at most half a cell, 0.4 m at 0.8 m).
            ox, oy = (t.c - tr.c) / tr.a, (t.f - tr.f) / tr.e
            frac = max(abs(ox - round(ox)), abs(oy - round(oy)))
            if frac > 0.05:
                shifted.append((os.path.basename(f), round(frac, 2)))
            ext = [min(ext[0], t.c), max(ext[1], t.f), max(ext[2], t.c + s.width * t.a), min(ext[3], t.f + s.height * t.e)]
    if shifted:
        print(f"[canobsia] {len(shifted)} mosaic(s) with a cell grid shifted by a fraction of a cell from the first one "
              f"(up to {max(v for _, v in shifted):.2f} cell): read at the nearest cell of the first grid", flush=True)
    import rasterio as _r
    # common grid aligned on the first mosaic's cells
    x0 = tr.c + np.floor((ext[0] - tr.c) / tr.a + 0.5) * tr.a
    y0 = tr.f + np.floor((ext[1] - tr.f) / tr.e + 0.5) * tr.e
    T = _r.Affine(tr.a, 0, x0, 0, tr.e, y0)
    return T, int(round((ext[3] - y0) / tr.e)), int(round((ext[2] - x0) / tr.a)), crs


def _read_cells(f, T, r0, c0, h, w):
    """Inputs of the pixel model (bands, h, w) float32 for the window of the common grid, NaN where nodata."""
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(f) as s:
        t = s.transform
        dr, dc = int(round((t.f - T.f) / T.e)), int(round((t.c - T.c) / T.a))
        q = s.read(window=Window(c0 - dc, r0 - dr, w, h), boundless=True, fill_value=-32768)
        sc = np.array(s.scales, np.float32)[:, None, None]
    x = q.astype(np.float32) * sc
    x[q == -32768] = np.nan
    return x


def _mask_on_grid(mask, mask_value, T, H, W, crs):
    """Boolean (H, W) of the cells of the grid (T, crs) to leave out: value of the mask at the cell centre (nearest
    pixel) in mask_value, or nodata of the mask if mask_value is None. Outside the mask: not masked."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    with rasterio.open(mask) as s:
        src, nod = s.read(1), s.nodata
        dst = np.zeros((H, W), np.float64)
        cov = np.zeros((H, W), np.uint8)
        reproject(src.astype(np.float64), dst, src_transform=s.transform, src_crs=s.crs, dst_transform=T,
                  dst_crs=crs, resampling=Resampling.nearest, src_nodata=nod, dst_nodata=np.nan)
        reproject(np.ones(src.shape, np.uint8), cov, src_transform=s.transform, src_crs=s.crs, dst_transform=T,
                  dst_crs=crs, resampling=Resampling.nearest, dst_nodata=0)
    if not cov.any():
        raise ValueError(f"the mask {os.path.basename(mask)} does not overlap the maps (another site, CRS?)")
    if mask_value is None:
        return (cov == 1) & np.isnan(dst)
    vals = np.atleast_1d(np.asarray(mask_value, np.float64))
    return (cov == 1) & np.isin(dst, vals)


def _maps_pass(ms, out_dir, work_dir, model, shifts, block, dtype, overwrite, device, verbose, mask=None,
               mask_value=None):
    import rasterio
    from rasterio.windows import Window
    net, meta, arr = load(model, device)
    fine = len(shifts) > 1
    files = [[_cell_file(work_dir, m, sh) for sh in shifts] for m in ms]
    miss = [f for fs in files for f in fs if not os.path.exists(f)]
    if miss:
        raise FileNotFoundError(f"{len(miss)} file(s) of pass 1 missing (run step 'cells' first): {miss[:3]}")
    outs = [_map_file(out_dir, m, fine) for m in ms]
    if all(os.path.exists(o) for o in outs) and not overwrite:
        return [{"mosaic": m["name"], "output": o, "status": "exists"} for m, o in zip(ms, outs)]
    T, H, W, crs = _union_grid([fs[0] for fs in files])
    k = 2 if fine else 1
    Tout = rasterio.Affine(T.a / k, 0, T.c, 0, T.e / k, T.f) if fine else T
    M = _mask_on_grid(mask, mask_value, Tout, H * k, W * k, crs) if mask else None
    if M is not None and verbose:
        print(f"[canobsia] mask: {M.mean():.1%} of the map cells left out", flush=True)
    prof = {"driver": "GTiff", "width": W * k, "height": H * k, "count": 3, "crs": crs, "transform": Tout,
            "dtype": dtype, "nodata": NODATA_U8 if dtype == "uint8" else np.nan, "tiled": True, "blockxsize": 256,
            "blockysize": 256, "compress": "deflate", "predictor": 2 if dtype == "uint8" else 3,
            "interleave": "pixel", "BIGTIFF": "IF_SAFER"}
    dsts = [rasterio.open(o + ".part", "w+", **prof) for o in outs]
    blocks = [(r, c) for r in range(0, H, block) for c in range(0, W, block)]
    nT = len(ms)
    try:
        for bi, (r0, c0) in enumerate(blocks):
            h, w = min(block, H - r0), min(block, W - c0)
            for si, sh in enumerate(shifts):
                X = np.stack([_read_cells(fs[si], T, r0, c0, h, w) for fs in files])      # (T, bands, h, w)
                X = X.reshape(nT, X.shape[1], -1).transpose(2, 0, 1)                     # (cells, T, bands)
                ok = ~np.isnan(X).any(axis=2)                                            # (cells, T)
                if M is not None:          # cells wholly masked are not computed
                    mb = M[k * r0:k * (r0 + h), k * c0:k * (c0 + w)]
                    mb = mb.reshape(h, k, w, k).all(axis=(1, 3)) if fine else mb
                    ok &= ~mb.reshape(-1, 1)
                P = np.full((X.shape[0], nT, 3), np.nan, np.float32)
                Xs = (np.nan_to_num(X) - arr["mu"]) / arr["sd"]
                pats, inv = np.unique(np.packbits(ok, axis=1), axis=0, return_inverse=True)
                inv = inv.ravel()
                for pi in range(len(pats)):
                    cells = np.where(inv == pi)[0]
                    tt = np.where(ok[cells[0]])[0]
                    if not len(tt):
                        continue
                    g = gap_input([ms[j]["date"] for j in tt])
                    ser = np.concatenate([Xs[cells][:, tt], np.broadcast_to(g[None, :, None], (len(cells), len(tt), 1))], 2)
                    for b in range(0, len(cells), 4096):
                        pr = _predict_series(net, list(ser[b:b + 4096]), device, batch=4096)
                        P[cells[b:b + 4096][:, None], tt[None, :]] = np.stack(pr)
                P = P.reshape(h, w, nT, 3)
                dy, dx = (sh[1] // 8, sh[0] // 8) if fine else (0, 0)
                for j, dst in enumerate(dsts):
                    q = P[:, :, j, :].transpose(2, 0, 1)                                 # (3: L, D, F, h, w)
                    if dtype == "uint8":
                        q = np.where(np.isnan(q), NODATA_U8, np.round(np.nan_to_num(q) * 254)).astype(np.uint8)
                    if fine:     # cell (r, c) of phase (dy, dx) -> fine cell (2r + dy, 2c + dx)
                        win = Window(2 * c0, 2 * r0, 2 * w, 2 * h)
                        cur = dst.read(window=win) if si else np.full((3, 2 * h, 2 * w), NODATA_U8 if dtype == "uint8" else np.nan, q.dtype)
                        cur[:, dy::2, dx::2] = q
                        if M is not None and si == len(shifts) - 1:
                            cur[:, M[2 * r0:2 * (r0 + h), 2 * c0:2 * (c0 + w)]] = NODATA_U8 if dtype == "uint8" else np.nan
                        dst.write(cur, window=win)
                    else:
                        dst.write(q, window=Window(c0, r0, w, h))
            if verbose and (bi + 1) % max(1, len(blocks) // 10) == 0:
                print(f"[canobsia]   maps: block {bi + 1}/{len(blocks)}", flush=True)
        for dst in dsts:
            dst.descriptions = ("P_L", "P_D", "P_F")
            dst.update_tags(CANOBSIA_MODEL=model, CANOBSIA_SCALE="probability x 254, 255 = nodata"
                            if dtype == "uint8" else "probability", CANOBSIA_AUTHOR="PPierre22")
    finally:
        for dst in dsts:
            dst.close()
    res = []
    for m, o in zip(ms, outs):
        os.replace(o + ".part", o)
        with rasterio.open(o, "r+") as d:
            d.build_overviews([2, 4, 8, 16], rasterio.enums.Resampling.average)
        res.append({"mosaic": m["name"], "output": os.path.abspath(o).replace("\\", "/"), "status": "done"})
    return res


# ── crowns from maps ──────────────────────────────────────────────────────────────────────────────────────────────
def crowns_from_maps(maps, crowns, out_file, model="tempcnn_pixel", id_col=None, keep_cols=None, layer=None,
                     overwrite=False):
    """
    Phenophase of every crown on every map of `maps` (files and/or folders of cia_pheno_maps): the cells whose
    centre is inside the crown get a label by the thresholds of the pixel model, then the crown is labelled by the
    shares of D, F and L cells (rule tuned on the training data, which also gives the class D-L). Same table as
    crowns(), with share_D, share_F, share_L and the mean probabilities in place of the crown model probabilities.
    """
    import pandas as pd
    import rasterio
    from canobsia import extract as _ex
    if os.path.exists(out_file) and not overwrite:
        raise ValueError(f"{out_file} exists (overwrite=True to replace it)")
    _, meta, _ = load(model)
    found = [m for m in _mosaics.find(maps) if m["name"].endswith(("_pheno.tif", "_pheno_fine.tif"))]
    if not found:
        raise FileNotFoundError(f"no map *_pheno.tif in {maps}")
    g = _ex.read_crowns(crowns, layer=layer, id_col=id_col, keep_cols=keep_cols)
    idc, kc = g.attrs["id_col"], g.attrs["keep_cols"]
    parts = []
    for m in found:
        with rasterio.open(m["path"]) as s:
            gg = g.to_crs(s.crs) if g.crs != s.crs else g
            gi, rr, cc, *_ = _ex.cells_of(gg.geometry.values, s.transform, s.height, s.width)
            if not len(gi):
                continue
            a = s.read()
        P = a[:, rr, cc].T.astype(np.float32)
        nod = (P == NODATA_U8).any(1) if a.dtype == np.uint8 else np.isnan(P).any(1)
        if a.dtype == np.uint8:
            P = P / 254
        gi, P = gi[~nod], P[~nod]
        lab = decide(P, meta)
        d = pd.DataFrame({"i": gi, "D": lab == "D", "F": lab == "F", "L": lab == "L",
                          "P_L": P[:, 0], "P_D": P[:, 1], "P_F": P[:, 2]})
        agg = d.groupby("i").agg(n_cells=("D", "size"), share_D=("D", "mean"), share_F=("F", "mean"),
                                 share_L=("L", "mean"), P_L=("P_L", "mean"), P_D=("P_D", "mean"), P_F=("P_F", "mean"))
        agg = agg[agg.n_cells >= 3]
        agg["label"] = crown_rule(agg.share_D.values, agg.share_F.values, agg.share_L.values, meta)
        base = g.iloc[agg.index.values][[idc, *kc]].reset_index(drop=True)
        parts.append(pd.concat([base, agg.reset_index(drop=True).round(4)], axis=1)
                     .assign(site=site_of(m["name"]), date=m["date"], map=m["name"]))
    if not parts:
        raise ValueError("no crown has 3 cells on the maps")
    res = pd.concat(parts, ignore_index=True)
    first = ["site", idc, *kc, "date", "map", "n_cells"]
    res = res[first + [c for c in res.columns if c not in first]].sort_values(["site", idc, "date"])
    res.to_csv(out_file, index=False)
    return {"output": os.path.abspath(out_file).replace("\\", "/"), "status": "done", "model": model,
            "n_crowns": int(res.groupby("site")[idc].nunique().sum()), "n_rows": int(len(res)), "id_col": idc,
            "keep_cols": kc, "sites": sorted(res["site"].unique().tolist())}
