"""
Maps of deciduousness predicted from feature maps with a logistic regression whose coefficients are stored in the
package (canobsia/models/deciduousness_<name>.json), not in a pickle: no dependency on the version of
scikit-learn, no code run when a model is read.

Available coefficient sets (`coefs=`):
  - "HT": regression of Hadrien Tulet (DL_pheno, log_regression_model_LD_overlap126_BouamPix.pkl), on the legacy
    feature maps of mode "legacy_norm" (cia_features(mode = "legacy_norm")). Output: probability of its class 0
    = leafy, i.e. P(leaf), as his logistic_regression.py wrote it (x 254 in uint8, 255 = nodata).
Other sets can be added as new JSON files (same fields), e.g. after a new training.

The prediction is p = 1 / (1 + exp(-(X . coef + intercept))) for class 1, and 1 - p for class 0, computed in
float64 on the feature values as stored in the file (uint8 0-255 for the legacy maps): the same numbers as
sklearn's predict_proba.
"""
import json
import os

import numpy as np

_MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
NODATA_U8 = 255


def available():
    """Coefficient sets stored in the package: list of {name, description, features}."""
    out = []
    for f in sorted(os.listdir(_MODELS)):
        if f.startswith("deciduousness_") and f.endswith(".json"):
            m = load(f[len("deciduousness_"):-5])
            out.append({"coefs": m["name"], "description": m["description"], "features_mode": m["features"]["mode"],
                        "output": m["output"], "class_meaning": m["class_meaning"]})
    return out


def load(coefs="HT"):
    path = os.path.join(_MODELS, f"deciduousness_{coefs}.json")
    if not os.path.exists(path):
        names = [f[14:-5] for f in os.listdir(_MODELS) if f.startswith("deciduousness_")]
        raise ValueError(f"unknown coefficient set {coefs!r}; available: {', '.join(sorted(names))}")
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    m["coef"] = np.asarray(m["coef"], dtype=np.float64)
    return m


def proba(X, model):
    """Probability of model["output_class"] for the rows of X (n, n_features), float64."""
    z = np.asarray(X, dtype=np.float64) @ model["coef"] + model["intercept"]
    with np.errstate(over="ignore"):
        p1 = 1.0 / (1.0 + np.exp(-z))
    return p1 if model["output_class"] == model["classes"][1] else 1.0 - p1


def _check_features(src, model, path, force):
    tags = src.tags()
    need = model["features"]
    if src.count != need["n"]:
        raise ValueError(f"{path}: {src.count} bands, the coefficients {model['name']!r} need {need['n']}")
    mode = tags.get("CANOBS_FEATURES_MODE")
    if mode is None:
        # maps of DL_pheno itself (no tags): legacy, version unknown, if uint8
        mode = "legacy_unknown_version" if src.dtypes[0] == "uint8" else "unknown"
    if mode == "legacy" and need["mode"] == "legacy_norm" and not force:
        raise ValueError(f"{path}: feature maps of mode 'legacy' (raw tiles, 383 of the 384 bands are 0): the "
                         f"coefficients {model['name']!r} need mode 'legacy_norm' (force=True to do it anyway)")
    family = {"legacy": "legacy", "legacy_norm": "legacy", "legacy_unknown_version": "legacy"}
    if family.get(mode, mode) != family.get(need["mode"], need["mode"]) and not force:
        raise ValueError(f"{path}: feature maps of mode {mode!r}, the coefficients {model['name']!r} were trained on "
                         f"mode {need['mode']!r}: the prediction would be meaningless (force=True to do it anyway)")
    return mode


def _valid_cells(feat, mosaic, H, W, min_valid=0.5):
    """Cells of the feature map (H, W) with at least min_valid of their 14 x 14 pixels valid in the mosaic."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    with rasterio.open(mosaic) as m:
        p = round(abs(feat.transform.a) / abs(m.transform.a))
        hc, wc = min(H, m.height // p), min(W, m.width // p)
        valid = np.zeros((H, W), dtype=bool)
        if m.count >= 4:
            band = 4
        else:
            band = None
        step = 64                                   # cell rows per read
        for r in range(0, hc, step):
            n = min(step, hc - r)
            win = Window(0, r * p, wc * p, n * p)
            if band:
                v = m.read(band, window=win) > 0
            elif m.nodata is not None:
                v = ~np.all(m.read([1, 2, 3], window=win) == m.nodata, axis=0)
            else:
                v = np.any(m.read([1, 2, 3], window=win) > 0, axis=0)
            valid[r:r + n, :wc] = v.reshape(n, p, wc, p).mean(axis=(1, 3)) >= min_valid
    return valid


def run(features, out_dir, coefs="HT", mosaics=None, dtype="uint8", overwrite=False, pattern=None, force=False):
    """
    Maps of probability for the feature maps `features` (files and/or folders), written to out_dir as
    <name of the feature map without _feat...>_pred_<coefs>.tif.

    mosaics: optional orthomosaics (files / folders) matched by date to the feature maps, to set to nodata the cells
        outside the mosaic (the legacy maps have no nodata: their outside cells get a prediction too). By default
        the source written by canobsIA in the feature map (CANOBS_FEATURES_SOURCE) is used if it exists.
    dtype: "uint8" (p x 254 truncated, 255 = nodata: the format of H. Tulet's maps) or "float32" (p, NaN = nodata).
    Returns a list of dicts {features, output, status, seconds, error, mean_p, frac_above_0.5}.
    """
    import time

    import rasterio
    from rasterio.windows import Window

    from canobsia import mosaics as _mosaics
    from canobsia import provenance

    if dtype not in ("uint8", "float32"):
        raise ValueError("dtype must be 'uint8' or 'float32'")
    model = load(coefs)
    found = _mosaics.find(features, pattern=pattern)
    if not found:
        raise FileNotFoundError(f"no feature map (.tif) found in {features}")
    by_date = {}
    if mosaics:
        for m in _mosaics.find(mosaics):
            by_date.setdefault(m["date"], m["path"])
    os.makedirs(out_dir, exist_ok=True)
    print(f"[canobsia] {len(found)} feature map(s), coefficients {coefs}", flush=True)
    results = []
    for i, f in enumerate(found, 1):
        stem = os.path.splitext(f["name"])[0]
        for suffix in ("_feat_v2", "_feat"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
        out = os.path.join(out_dir, f"{stem}_pred_{coefs}.tif")
        r = {"features": f["path"], "date": f["date"], "output": out.replace("\\", "/")}
        if os.path.exists(out) and not overwrite:
            r["status"] = "exists"
            results.append(r)
            print(f"[canobsia] {i}/{len(found)} {f['name']}: exists, skipped", flush=True)
            continue
        print(f"[canobsia] {i}/{len(found)} {f['name']}", flush=True)
        t0 = time.time()
        try:
            with rasterio.open(f["path"]) as src:
                mode = _check_features(src, model, f["path"], force)
                H, W = src.height, src.width
                mosaic = by_date.get(f["date"]) or src.tags().get("CANOBS_FEATURES_SOURCE")
                if mosaic and not os.path.exists(mosaic):
                    mosaic = None
                valid = _valid_cells(src, mosaic, H, W) if mosaic else None
                scale = src.scales[0] if src.dtypes[0] == "int16" else 1.0
                prof = src.profile.copy()
                prof.update(count=1, dtype=dtype, nodata=NODATA_U8 if dtype == "uint8" else np.nan, compress="deflate",
                            tiled=True, blockxsize=256, blockysize=256, interleave="band", BIGTIFF="IF_SAFER")
                prof.pop("photometric", None)
                s_sum = s_n = s_hi = 0
                with rasterio.open(out, "w", **prof) as dst:
                    for r0 in range(0, H, 256):
                        n = min(256, H - r0)
                        X = src.read(window=Window(0, r0, W, n))              # (384, n, W)
                        Xf = X.reshape(X.shape[0], -1).T
                        if scale != 1.0:
                            Xf = Xf * scale
                        p = proba(Xf, model).reshape(n, W)
                        ok = np.ones((n, W), bool) if valid is None else valid[r0:r0 + n]
                        if src.nodata is not None and src.dtypes[0] != "uint8":
                            ok &= ~np.all(X == src.nodata, axis=0)
                        s_sum += float(p[ok].sum())
                        s_n += int(ok.sum())
                        s_hi += int((p[ok] > 0.5).sum())
                        if dtype == "uint8":
                            o = (254 * p).astype(np.uint8)                       # as logistic_regression.py
                            o[~ok] = NODATA_U8
                        else:
                            o = p.astype(np.float32)
                            o[~ok] = np.nan
                        dst.write(o, 1, window=Window(0, r0, W, n))
                    dst.set_band_description(1, f"P(class {model['output_class']}) {coefs}")
            provenance.stamp(out, "PREDICT", {
                "coefs": coefs, "coefs_source": model["source_file"], "coefs_sha256": model["source_sha256"],
                "output": model["output"], "class_meaning": model["class_meaning"], "features": f["path"],
                "features_mode": mode, "mosaic_for_nodata": mosaic, "dtype": dtype,
                "versions": provenance.versions()}, inherit_from=f["path"])
            r.update(status="done", mean_p=round(s_sum / max(s_n, 1), 4), frac_above_0_5=round(s_hi / max(s_n, 1), 4),
                     n_cells=s_n, nodata_from=mosaic)
        except Exception as e:  # noqa: BLE001 - one bad file does not stop the series
            r.update(status="error", error=f"{type(e).__name__}: {e}")
            print(f"[canobsia]   error: {r['error']}", flush=True)
            if os.path.exists(out):
                os.remove(out)
        r["seconds"] = round(time.time() - t0, 1)
        if r["status"] == "done":
            print(f"[canobsia]   done in {r['seconds']} s: mean P = {r['mean_p']}, "
                  f"{100 * r['frac_above_0_5']:.1f} % of cells above 0.5", flush=True)
        results.append(r)
    return results
