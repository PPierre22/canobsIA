"""
Test bench of the feature maps on a real orthomosaic, in one run (about 15-45 min on a laptop GPU):

  1. speed: reading of the mosaic (LZW decoding) and computation for several batch sizes and precisions (fp32,
     fp16, bf16), with the extrapolation to the whole mosaic;
  2. checks, in real conditions, of the defects noted in feature_maps_gen.py of DL_pheno (mode legacy) against the
     mode v2: grid pattern, position of the tokens (shift to the north), comparability of the values between two
     files that overlap, and difference due to the normalisation of the inputs.

Writes in out_dir: rapport_benchmark.md (in French), results.json, and images (PCA of the features).
"""
import json
import os
import time

import numpy as np

from canobsia import backbones, device as _device, mosaics
from canobsia.features import v2
from canobsia.tiling import starts


def _say(*a):
    print("[canobsia bench]", *a, flush=True)


# ---------------------------------------------------------------------------------------------------------------
# reading and loading
# ---------------------------------------------------------------------------------------------------------------
def _io_test(mosaic, T=518, stride=126, n=3):
    import rasterio
    with rasterio.open(mosaic) as src:
        H, W = src.height, src.width
        ys, xs = starts(H, T, stride), starts(W, T, stride)
        times, valid = [], []
        for k in range(1, n + 1):
            y0 = ys[int(len(ys) * k / (n + 1))]
            t = time.perf_counter()
            _, v = v2._read_strip(src, y0, T, xs[-1] + T)
            times.append(time.perf_counter() - t)
            valid.append(float(v[:, :W].mean()))
    return {"width": W, "height": H, "strips": len(ys), "tiles_per_strip": len(xs), "tiles": len(ys) * len(xs),
            "read_s_per_strip": round(float(np.median(times)), 2), "valid_fraction_sample": round(float(np.mean(valid)), 3)}


def _load(path):
    import rasterio
    with rasterio.open(path) as f:
        a = f.read(masked=True).astype(np.float32)
        scale = f.scales[0] if f.dtypes[0] == "int16" else 1.0
        return np.ma.filled(a * scale, np.nan), f.transform


def _rgb_cells(path, p=14):
    """Brightness of the mosaic averaged over cells of p x p pixels (grid of the feature maps)."""
    import rasterio
    with rasterio.open(path) as f:
        a = f.read([1, 2, 3]).astype(np.float32).mean(0)
        nod = f.nodata
        if nod is not None:
            a[np.all(f.read([1, 2, 3]) == nod, axis=0)] = np.nan
    h, w = a.shape[0] // p, a.shape[1] // p
    return a[:h * p, :w * p].reshape(h, p, w, p).mean(axis=(1, 3))


def _pc1(F):
    """First principal component of the features (D, H, W) -> (H, W)."""
    D, H, W = F.shape
    X = F.reshape(D, -1).T
    ok = np.isfinite(X).all(1)
    Xv = X[ok] - X[ok].mean(0)
    _, _, vt = np.linalg.svd(Xv[:: max(1, len(Xv) // 20000)], full_matrices=False)
    out = np.full(H * W, np.nan, np.float32)
    out[ok] = Xv @ vt[0]
    return out.reshape(H, W)


def _pca_png(F, path):
    from PIL import Image
    D, H, W = F.shape
    X = F.reshape(D, -1).T
    ok = np.isfinite(X).all(1)
    Xv = X[ok] - X[ok].mean(0)
    _, _, vt = np.linalg.svd(Xv[:: max(1, len(Xv) // 20000)], full_matrices=False)
    P = Xv @ vt[:3].T
    lo, hi = np.percentile(P, 2, 0), np.percentile(P, 98, 0)
    img = np.zeros((H * W, 3), np.float32)
    img[ok] = np.clip((P - lo) / (hi - lo), 0, 1)
    Image.fromarray((img.reshape(H, W, 3) * 255).astype(np.uint8)).save(path)


# ---------------------------------------------------------------------------------------------------------------
# checks of the defects of the legacy mode
# ---------------------------------------------------------------------------------------------------------------
def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 100:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _shift(F, B, rng=2):
    """Offset (dy, dx) such that the feature of cell (r, c) best matches the image of cell (r + dy, c + dx)."""
    p = _pc1(F)
    h, w = min(p.shape[0], B.shape[0]), min(p.shape[1], B.shape[1])
    m = rng + 2
    res = {}
    for dy in range(-rng, rng + 1):
        for dx in range(-rng, rng + 1):
            a = p[m:h - m, m:w - m]
            b = B[m + dy:h - m + dy, m + dx:w - m + dx]
            res[(dy, dx)] = abs(_corr(a, b))
    best = max(res, key=res.get)
    return {"dy": best[0], "dx": best[1], "corr_best": round(res[best], 3), "corr_at_0": round(res[(0, 0)], 3)}


def _shift_vs(F, G, rng=2, bands=range(0, 384, 6)):
    """Offset (dy, dx) such that F at cell (r, c) best matches G at (r + dy, c + dx), mean |corr| over bands."""
    h, w = min(F.shape[1], G.shape[1]), min(F.shape[2], G.shape[2])
    m = rng + 2
    res = {}
    for dy in range(-rng, rng + 1):
        for dx in range(-rng, rng + 1):
            res[(dy, dx)] = float(np.nanmean([abs(_corr(F[d, m:h - m, m:w - m],
                                                         G[d, m + dy:h - m + dy, m + dx:w - m + dx]))
                                              for d in bands if d < F.shape[0]]))
    best = max(res, key=res.get)
    return {"dy": best[0], "dx": best[1], "corr_best": round(res[best], 3), "corr_at_0": round(res[(0, 0)], 3)}


def _grid_pattern(F, period):
    """
    Strength of a periodic pattern of period `period` cells across the columns: power of the column profile of the
    feature norm at that frequency, divided by the median power of the spectrum (1 = no pattern).
    """
    Fc = F - np.nanmean(F, axis=(1, 2), keepdims=True)
    n = np.sqrt(np.nansum(Fc ** 2, axis=0))
    prof = np.nanmean(n[5:-5, 5:-5], axis=0)
    prof = prof - np.convolve(prof, np.ones(15) / 15, mode="same")
    prof = prof[10:-10]
    spec = np.abs(np.fft.rfft(prof * np.hanning(len(prof)))) ** 2
    freqs = np.fft.rfftfreq(len(prof))
    i = int(np.argmin(np.abs(freqs - 1 / period)))
    peak = spec[max(i - 1, 1):i + 2].max()
    return round(float(peak / np.median(spec[1:])), 1)


def _overlap(Fa, Fb, shift_cells, margin=4):
    """Same ground in two files that overlap (b = a shifted east by shift_cells): agreement of their values."""
    h = min(Fa.shape[1], Fb.shape[1])
    w = min(Fa.shape[2] - shift_cells, Fb.shape[2])
    a = Fa[:, margin:h - margin, shift_cells + margin:shift_cells + w - margin]
    b = Fb[:, margin:h - margin, margin:w - margin]
    ok = np.isfinite(a) & np.isfinite(b)
    x, y = a[ok], b[ok]
    slope, intercept = np.polyfit(x, y, 1)
    return {"corr": round(float(np.corrcoef(x, y)[0, 1]), 4), "slope": round(float(slope), 3),
            "intercept": round(float(intercept), 3), "mean_abs_diff": round(float(np.mean(np.abs(x - y))), 4),
            "value_range": [round(float(np.percentile(x, 1)), 3), round(float(np.percentile(x, 99)), 3)]}


# ---------------------------------------------------------------------------------------------------------------
def run(mosaic, out_dir, size=5000, device="auto", weights=None, batch_sizes=(8, 16, 32, 64),
        precisions=("fp32", "fp16", "bf16"), legacy=True, x=None, y=None):
    """Runs the bench and writes rapport_benchmark.md + results.json in out_dir. Returns the results (dict)."""
    import torch

    os.makedirs(out_dir, exist_ok=True)
    t_all = time.time()
    dev = _device.resolve(device)
    R = {"mosaic": mosaic.replace("\\", "/"), "device": dev, "size": size}
    if dev == "cuda":
        p = torch.cuda.get_device_properties(0)
        R["gpu"] = {"name": p.name, "memory_gb": round(p.total_memory / 1024 ** 3, 1)}
    from canobsia.__main__ import _versions
    R["versions"] = {k: v for k, v in _versions().items() if not k.endswith("_error")}

    # crops: A at the centre (or x, y), B = A shifted east by 20 strides of v2 (2520 px), so that they overlap
    _say("crops of", size, "px")
    crops = os.path.join(out_dir, "crops")
    shift_px = 126 * 20 if size > 2 * 126 * 20 else 126 * (size // 252)
    cA = mosaics.crop(mosaic, os.path.join(crops, "A.tif"), size=size, x=x, y=y, overwrite=True)
    import rasterio
    with rasterio.open(cA["output"]) as f:
        tA = f.transform
    cx = tA.c + (size / 2 + shift_px) * tA.a
    cy_ = tA.f + (size / 2) * tA.e
    cB = mosaics.crop(mosaic, os.path.join(crops, "B.tif"), size=size, x=cx, y=cy_, overwrite=True)
    shift_px = cB["col_off"] - cA["col_off"]
    R["crops"] = {"A": cA, "B": cB, "shift_px": shift_px}

    _say("reading speed of the whole mosaic")
    R["io"] = _io_test(mosaic)

    _say("loading of DINOv2 ViT-S/14")
    model, spec, _ = backbones.load("dinov2_vits14", weights=weights, device=dev)

    # 1. speed --------------------------------------------------------------------------------------------------
    perf = []
    ref = os.path.join(out_dir, "v2_A_fp32.tif")
    for prec in precisions:
        if prec != "fp32" and dev == "cpu":
            continue
        if prec == "bf16" and dev == "cuda" and not torch.cuda.is_bf16_supported():
            continue
        for bs in batch_sizes:
            out = ref if (prec == "fp32" and bs == batch_sizes[0]) else os.path.join(out_dir, "tmp_perf.tif")
            st = {}
            _say(f"speed: {prec}, batch {bs}")
            t = time.time()
            try:
                v2.compute(cA["output"], out, model, spec, device=dev, batch_size=bs, dtype="float32",
                           precision=prec, stats=st, verbose=False)
                st["total_s"] = round(time.time() - t, 1)
                st["tiles_per_s"] = round(st["tiles"] / max(st["model_s"], 1e-6), 1)
                if out != ref:
                    Fa, _ = _load(ref)
                    Fb, _ = _load(out)
                    ok = np.isfinite(Fa) & np.isfinite(Fb)
                    st["diff_vs_fp32"] = {"max_abs": round(float(np.max(np.abs(Fa[ok] - Fb[ok]))), 4),
                                          "corr": round(float(np.corrcoef(Fa[ok], Fb[ok])[0, 1]), 6)}
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                st = {"precision": prec, "batch_size": bs, "error": "GPU out of memory"}
                torch.cuda.empty_cache()
            perf.append(st)
            _say("  ", {k: st.get(k) for k in ("total_s", "model_s", "read_s", "blend_s", "gpu_peak_gb", "error")})
    if os.path.exists(os.path.join(out_dir, "tmp_perf.tif")):
        os.remove(os.path.join(out_dir, "tmp_perf.tif"))
    R["perf"] = perf
    good = [p for p in perf if "error" not in p]
    best = min(good, key=lambda p: p["total_s"])
    best32 = min([p for p in good if p["precision"] == "fp32"], key=lambda p: p["total_s"])
    io = R["io"]

    def extrapolate(p):
        tiles = io["tiles"] * io["valid_fraction_sample"]
        return round((tiles * (p["model_s"] + p["blend_s"]) / p["tiles"] + io["strips"] * io["read_s_per_strip"])
                     / 3600, 2)
    R["best"] = {k: best[k] for k in ("precision", "batch_size", "total_s")}
    R["whole_mosaic_hours"] = {"best": extrapolate(best), "best_fp32": extrapolate(best32),
                               "reading_only": round(io["strips"] * io["read_s_per_strip"] / 3600, 2)}

    # 2. checks of the legacy mode --------------------------------------------------------------------------------
    F2a, _ = _load(ref)
    _say("v2 on crop B")
    refB = os.path.join(out_dir, "v2_B_fp32.tif")
    v2.compute(cB["output"], refB, model, spec, device=dev, batch_size=best32["batch_size"], dtype="float32",
               verbose=False)
    F2b, _ = _load(refB)
    B = _rgb_cells(cA["output"])
    sc = shift_px // 14
    checks = {"v2": {"grid_pattern_period_9": _grid_pattern(F2a, 126 / 14), "shift": _shift(F2a, B),
                     "overlap_A_B": _overlap(F2a, F2b, sc)}}
    _pca_png(F2a, os.path.join(out_dir, "pca_v2_A.png"))
    if legacy:
        try:
            from canobsia.features import legacy as leg
            _say("legacy on crop A (slow: Python loop over the tokens)")
            t = time.time()
            la = os.path.join(out_dir, "legacy_A_feat.tif")
            leg.compute(cA["output"], la, model, device=dev, stride=130, batch_size=16, num_workers=0)
            t_leg = round(time.time() - t, 1)
            _say("legacy on crop B")
            lb = os.path.join(out_dir, "legacy_B_feat.tif")
            leg.compute(cB["output"], lb, model, device=dev, stride=130, batch_size=16, num_workers=0)
            FLa, _ = _load(la)
            FLb, _ = _load(lb)
            FLa, FLb = FLa[:, :, :FLa.shape[2] - 56], FLb[:, :, :FLb.shape[2] - 56]   # the 56 extra columns
            h, w = min(FLa.shape[1], F2a.shape[1]), min(FLa.shape[2], F2a.shape[2])
            per_band = [_corr(FLa[d, :h, :w], F2a[d, :h, :w]) for d in range(0, FLa.shape[0], 8)]
            checks["legacy"] = {"seconds_crop_A": t_leg, "grid_pattern_period_9.3": _grid_pattern(FLa, 130 / 14),
                                "shift": _shift(FLa, B), "shift_vs_v2": _shift_vs(FLa, F2a),
                                "overlap_A_B": _overlap(FLa, FLb, sc),
                                "corr_with_v2_median_band": round(float(np.nanmedian(per_band)), 3)}
            _pca_png(FLa, os.path.join(out_dir, "pca_legacy_A.png"))
        except ImportError as e:
            checks["legacy"] = {"error": str(e)}
    R["checks"] = checks
    from canobsia import openmp
    R["openmp"] = {"runtimes": openmp.loaded(), "conflict": openmp.conflict(),
                   "KMP_DUPLICATE_LIB_OK": os.environ.get("KMP_DUPLICATE_LIB_OK", "")}
    R["seconds"] = round(time.time() - t_all, 1)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=str)
    with open(os.path.join(out_dir, "rapport_benchmark.md"), "w", encoding="utf-8") as f:
        f.write(_report(R))
    _say("done in", R["seconds"], "s:", os.path.join(out_dir, "rapport_benchmark.md"))
    return {"report": os.path.join(out_dir, "rapport_benchmark.md").replace("\\", "/"), "seconds": R["seconds"]}


def _report(R):
    io, ck = R["io"], R["checks"]
    L = ["# Banc d'essai canobsIA : cartes de features DINOv2", "",
         f"Mosaïque : `{R['mosaic']}` ({io['width']} × {io['height']} px).  ",
         f"Matériel : {R.get('gpu', {}).get('name', R['device'])}"
         + (f" ({R['gpu']['memory_gb']} Go)" if "gpu" in R else "") + f", torch {R['versions'].get('torch')}.  ",
         f"Zones testées : 2 découpes de {R['size']} px qui se chevauchent (décalage de {R['crops']['shift_px']} px "
         "vers l'est).  ", f"Durée du banc : {R['seconds'] / 60:.0f} min.  ",
         "Runtimes OpenMP chargés : " + ", ".join(os.path.basename(p) for p in R["openmp"]["runtimes"])
         + (" (deux runtimes autorisés : KMP_DUPLICATE_LIB_OK)" if R["openmp"]["KMP_DUPLICATE_LIB_OK"] else ""), "",
         "## 1. Vitesse", "",
         "| Précision | Lot | Total (s) | Modèle (s) | Lecture (s) | Assemblage (s) | Mémoire GPU (Go) | Écart à fp32 (max / corr.) |",
         "|---|---|---|---|---|---|---|---|"]
    for p in R["perf"]:
        if "error" in p:
            L.append(f"| {p['precision']} | {p['batch_size']} | {p['error']} | | | | | |")
            continue
        d = p.get("diff_vs_fp32")
        dtxt = "référence" if not d else "{} / {}".format(d["max_abs"], d["corr"])
        L.append(f"| {p['precision']} | {p['batch_size']} | {p['total_s']} | {p['model_s']} | {p['read_s']} | "
                 f"{p['blend_s']} | {p.get('gpu_peak_gb')} | {dtxt} |")
    wm = R["whole_mosaic_hours"]
    L += ["", f"Meilleure configuration : **{R['best']['precision']}, lot de {R['best']['batch_size']}**.  ",
          f"Mosaïque entière ({io['tiles']} tuiles, {io['valid_fraction_sample']:.0%} de pixels valides dans "
          f"l'échantillon) : environ **{wm['best']} h** avec cette configuration, {wm['best_fp32']} h en fp32, dont "
          f"{wm['reading_only']} h de lecture seule ({io['read_s_per_strip']} s par bande de 518 px, "
          "décompression LZW sur un cœur).", "",
          "## 2. Vérification des défauts du mode legacy (code d'origine)", ""]
    v, lg = ck["v2"], ck.get("legacy", {})
    if "error" in lg:
        L += [f"Mode legacy non testé : {lg['error']}", ""]
    else:
        L += ["| Contrôle | legacy | v2 | Attendu |", "|---|---|---|---|",
              f"| Motif de grille (pic spectral / bruit, 1 = aucun) | {lg['grid_pattern_period_9.3']} | "
              f"{v['grid_pattern_period_9']} | élevé en legacy si la somme pondérée laisse un motif |",
              f"| Décalage feature → image (lignes dy, colonnes dx) | dy={lg['shift']['dy']}, dx={lg['shift']['dx']} "
              f"(corr. {lg['shift']['corr_best']} vs {lg['shift']['corr_at_0']} à 0) | dy={v['shift']['dy']}, "
              f"dx={v['shift']['dx']} (corr. {v['shift']['corr_best']}) | legacy dy=+1 (feature placée une cellule "
              "trop au nord), v2 dy=0 |",
              f"| Décalage legacy → v2 (moyenne des bandes) | dy={lg['shift_vs_v2']['dy']}, dx={lg['shift_vs_v2']['dx']} "
              f"(corr. {lg['shift_vs_v2']['corr_best']} vs {lg['shift_vs_v2']['corr_at_0']} à 0) | | dy=+1 si le "
              "décalage nord est confirmé |",
              f"| Même sol dans 2 fichiers : corrélation | {lg['overlap_A_B']['corr']} | {v['overlap_A_B']['corr']} | "
              "≈ 1 |",
              f"| Même sol dans 2 fichiers : pente / ordonnée | {lg['overlap_A_B']['slope']} / "
              f"{lg['overlap_A_B']['intercept']} | {v['overlap_A_B']['slope']} / {v['overlap_A_B']['intercept']} | "
              "1 / 0 si les valeurs sont comparables d'un fichier à l'autre |",
              f"| Corrélation legacy / v2 (médiane par bande) | {lg['corr_with_v2_median_band']} | | effet de la "
              "normalisation des entrées et de la mise à l'échelle |",
              f"| Durée sur la découpe A | {lg['seconds_crop_A']} s | voir tableau 1 | |", ""]
    L += ["Images : `pca_v2_A.png`, `pca_legacy_A.png` (3 premières composantes des features en RVB).", "",
          "Détail complet : `results.json`."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# comparison of configurations (backbone, stride, tile size, resolution) before the big computation
# ---------------------------------------------------------------------------------------------------------------
DEFAULT_CONFIGS = (
    {"backbone": "dinov2_vits14", "stride": 126},          # reference (article, DL_pheno)
    {"backbone": "dinov2_vits14", "stride": 98},
    {"backbone": "dinov2_vits14", "stride": 70},
    {"backbone": "dinov2_vits14_reg4", "stride": 126},
    {"backbone": "dinov2_vitb14", "stride": 126},
    {"backbone": "dinov3_vits16", "stride": 128},
    {"backbone": "dinov3_vitl16_sat", "stride": 128},
)


def _grid_amplitude(F, period):
    """Periodic variation of the feature norm across the columns, folded on `period` cells: (max - min) / mean, %."""
    n = np.sqrt(np.nansum(F ** 2, axis=0))
    prof = np.nanmean(n[5:-5, 5:-5], axis=0)
    P = int(round(period))
    win = 2 * P + 1 if 2 * P + 1 < 31 else 31
    if len(prof) < 3 * P + 2 * win:
        return None                                  # crop too small for this stride
    trend = np.convolve(prof, np.ones(win) / win, mode="same")
    r = (prof / trend)[win:-win]
    k = np.arange(len(r)) % P
    folded = np.array([np.nanmean(r[k == i]) for i in range(int(round(period)))])
    return round(float((folded.max() - folded.min()) * 100), 2)


def _label(c):
    s = f"{c['backbone']}, pas {c.get('stride') or 'défaut'}"
    if c.get("tile_size"):
        s += f", tuile {c['tile_size']}"
    if c.get("resolution"):
        s += f", {c['resolution'] * 100:g} cm"
    return s


def compare(mosaic, out_dir, configs=None, size=5000, device="auto", weights=None, precision="auto", x=None,
            y=None):
    """
    Compares feature configurations on two overlapping crops of `mosaic`: speed (extrapolated to the whole mosaic),
    periodic pattern at the stride, agreement of the two crops on the same ground, size of the data.
    weights: dict {backbone: file} for backbones without public weights. Writes rapport_configurations.md.
    """
    import rasterio
    import torch

    configs = [dict(c) for c in (configs or DEFAULT_CONFIGS)]
    weights = weights or {}
    os.makedirs(out_dir, exist_ok=True)
    dev = _device.resolve(device)
    if precision == "auto":
        precision = "fp16" if dev.startswith("cuda") else "fp32"
    crops = os.path.join(out_dir, "crops")
    shift_px = 112 * max(1, size // 2 // 112)            # multiple of the patches of 14 and 16 px (2464 for 5000)
    cA = mosaics.crop(mosaic, os.path.join(crops, "A.tif"), size=size, x=x, y=y, overwrite=True)
    with rasterio.open(cA["output"]) as f:
        tA = f.transform
    cB = mosaics.crop(mosaic, os.path.join(crops, "B.tif"), size=size, x=tA.c + (size / 2 + shift_px) * tA.a,
                      y=tA.f + (size / 2) * tA.e, overwrite=True)
    shift_px = cB["col_off"] - cA["col_off"]
    with rasterio.open(mosaic) as src:
        H, W, res0 = src.height, src.width, abs(src.transform.a)
    io = _io_test(mosaic)
    rows = []
    for c in configs:
        bb = c["backbone"]
        _say("configuration:", _label(c))
        r = dict(c, label=_label(c))
        try:
            model, spec, src_w = backbones.load(bb, weights=weights.get(bb), device=dev, tile_size=c.get("tile_size"))
            st = c.get("stride") or spec.stride
            res = c.get("resolution")
            outs = []
            for name, crop in (("A", cA), ("B", cB)):
                out = os.path.join(out_dir, f"{bb}_s{st}_t{spec.tile_size}_{name}.tif")
                stats = {}
                t = time.time()
                v2.compute(crop["output"], out, model, spec, device=dev, stride=st, batch_size=8, dtype="float32",
                           precision=precision, stats=stats, verbose=False, resolution=res)
                stats["total_s"] = round(time.time() - t, 1)
                outs.append((out, stats))
            Fa, _ = _load(outs[0][0])
            Fb, _ = _load(outs[1][0])
            st_a = outs[0][1]
            per = st / spec.patch_size
            r.update(stride=st, tile_size=spec.tile_size, patch=spec.patch_size, dim=spec.embed_dim,
                     cell_m=round((res or res0) * spec.patch_size, 3), seconds_crop=st_a["total_s"],
                     tiles_crop=st_a["tiles"], grid_amplitude_pct=_grid_amplitude(Fa, per),
                     weights_sha256=src_w["sha256"][:12], max_abs=round(float(np.nanmax(np.abs(Fa))), 1),
                     int16_ok=bool(np.nanmax(np.abs(Fa)) < 65))
            cells = shift_px / spec.patch_size
            h = min(Fa.shape[1], Fb.shape[1])
            w = min(Fa.shape[2], Fb.shape[2])
            # the two crops overlap on the same cells: compared only at native resolution
            r["overlap_A_B"] = (_overlap(Fa[:, :h, :w], Fb[:, :h, :w], int(cells))
                                if not res and cells == int(cells) and w - cells > 20 else None)
            # whole mosaic: tiles scale with the area seen by the model and 1 / stride^2
            f = (res0 / res) ** 2 if res else 1.0
            tiles_whole = len(starts(int(H * f ** .5), spec.tile_size, st)) * len(starts(int(W * f ** .5),
                                                                                      spec.tile_size, st))
            per_tile = (st_a["model_s"] + st_a["blend_s"]) / max(st_a["tiles"], 1)
            r["whole_mosaic_h"] = round((tiles_whole * io["valid_fraction_sample"] * per_tile
                                         + io["strips"] * io["read_s_per_strip"]) / 3600, 2)
            cells_whole = H * W * f / spec.patch_size ** 2 * io["valid_fraction_sample"]
            r["features_tif_gb"] = round(cells_whole * spec.embed_dim * 2 * 0.75 / 1e9, 1)   # int16, deflate ~0.75
            _pca_png(Fa, os.path.join(out_dir, f"pca_{bb}_s{st}_t{spec.tile_size}.png"))
            del model
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001 - one configuration that fails does not stop the comparison
            r["error"] = f"{type(e).__name__}: {e}"
            _say("  error:", r["error"])
        rows.append(r)
    R = {"mosaic": mosaic, "device": dev, "precision": precision, "size": size, "shift_px": shift_px, "io": io,
         "configs": rows}
    from canobsia import provenance
    R["versions"] = provenance.versions()
    with open(os.path.join(out_dir, "results_configurations.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=str)
    rep = os.path.join(out_dir, "rapport_configurations.md")
    with open(rep, "w", encoding="utf-8") as f:
        f.write(_report_compare(R))
    _say("report:", rep)
    return {"report": rep.replace("\\", "/"), "configs": rows}


def _report_compare(R):
    L = ["# Comparaison de configurations de features", "",
         f"Mosaïque : `{R['mosaic']}`, 2 découpes de {R['size']} px décalées de {R['shift_px']} px, {R['device']}, "
         f"{R['precision']}.", "",
         "| Configuration | Cellule (m) | Dim. | Découpe (s) | Mosaïque entière (h) | Features tif (Go) | "
         "Motif de grille (%) | Même sol A/B (corr.) | Max. abs. (int16 si < 65) | Erreur |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["configs"]:
        if "error" in r:
            L.append(f"| {r['label']} | | | | | | | | | {r['error'][:120]} |")
            continue
        ov = r.get("overlap_A_B")
        L.append(f"| {r['label']} | {r['cell_m']} | {r['dim']} | {r['seconds_crop']} | {r['whole_mosaic_h']} | "
                 f"{r['features_tif_gb']} | {r['grid_amplitude_pct'] if r['grid_amplitude_pct'] is not None else 'n.d.'} | {ov['corr'] if ov else 'n.d.'} | {r['max_abs']} | |")
    L += ["", "Lecture :", "",
          "- *Motif de grille* : variation périodique de la norme des features au pas des tuiles, en % "
          "(0 = aucun motif). Sur Bouamir, v2 au pas 126 donnait environ 3 %.",
          "- *Même sol A/B* : corrélation des features d'un même sol calculées dans deux découpes dont les tuiles "
          "tombent différemment ; elle mesure la sensibilité à la position des tuiles (1 = aucune).",
          "- *Mosaïque entière* : extrapolation à toute la mosaïque, lecture comprise, sur cette machine.",
          "- *Features tif* : taille d'une carte de features en int16 compressée (ordre de grandeur), à supprimer "
          "après extraction des couronnes.", ""]
    return "\n".join(L) + "\n"
