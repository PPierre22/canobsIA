"""
Feature maps of orthomosaics: every patch of 14 x 14 pixels of the mosaic gets the vector of its DINOv2 token
(384 values for ViT-S/14), written as a GeoTIFF with one band per dimension, at 1/14 of the resolution of the mosaic.

Three modes:
  - "v2" (default): weighted mean of the overlapping tiles, inputs normalised as DINOv2 expects, nodata handled,
    values kept in physical units (int16 with a scale factor, or float32), memory bounded (rolling buffer).
  - "legacy": exact port of feature_maps_gen.py of DL_pheno (H. Tulet), kept to reproduce the feature maps on which
    the existing deciduousness regression was trained. Needs torchgeo < 0.8. Its known defects are kept on purpose
    (see canobsia/features/legacy.py and the README). Version of 2026-11-30: tiles given raw (0-255) to DINOv2.
  - "legacy_norm": the same, current version (2026-12-15, same values as 2026-11-26 except a band
    along the east edge): tiles normalised (ImageNet
    mean / std) before DINOv2, output W/14 + 1 columns wide, backbones dinov2_vits14 (default, the one of the
    regression of H. Tulet), dinov2_vitb14 or dinov2_vitl14.
"""
import os
import time

from canobsia import mosaics as _mosaics


# models that feature_maps_gen.py (version of 2026-12-15) handles: timm DINOv2 without register tokens (it drops only
# the CLS token)
LEGACY_NORM_BACKBONES = ("dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14")


def output_path(mosaic, out_dir, mode):
    name = os.path.basename(mosaic)
    if mode in ("legacy", "legacy_norm"):
        return os.path.join(out_dir, name.split(".")[0] + "_feat.tif")   # same name as DL_pheno
    return os.path.join(out_dir, os.path.splitext(name)[0] + "_feat_v2.tif")


def run(inputs, out_dir, mode="v2", backbone="dinov2_vits14", weights=None, device="auto", stride=None,
        batch_size=8, num_workers=0, dtype="int16", overwrite=False, pattern=None, precision="auto", tile_size=None,
        resolution=None, resampling=None, weights_dir=None):
    """
    Feature maps of the orthomosaics `inputs` (files and/or folders) written in `out_dir`.

    tile_size: pixels of the tiles given to the model (default of the backbone: 518 for DINOv2, 512 for DINOv3).
    stride: pixels between tiles (default of the backbone: 126 for DINOv2, 128 for DINOv3; legacy: 130).
    resolution: pixel size (m) at which the model sees the mosaics (resampled on the fly), None = native.
    Returns a list of dicts {mosaic, date, output, status ("done" | "exists" | "error"), seconds, error}.
    """
    from canobsia import backbones, device as _device

    if mode not in ("v2", "legacy", "legacy_norm"):
        raise ValueError("mode must be 'v2', 'legacy' or 'legacy_norm'")
    leg = mode in ("legacy", "legacy_norm")
    if mode == "legacy" and backbone != "dinov2_vits14":
        raise ValueError("mode='legacy' only exists for backbone='dinov2_vits14'")
    if mode == "legacy_norm" and backbone not in LEGACY_NORM_BACKBONES:
        raise ValueError(f"mode='legacy_norm' only exists for backbone in {LEGACY_NORM_BACKBONES} (the timm models "
                         "that feature_maps_gen.py of DL_pheno can load, without register tokens)")
    if leg and (tile_size not in (None, 518) or resolution):
        raise ValueError("the legacy modes only exist for tiles of 518 px at the native resolution")
    found = _mosaics.find(inputs, pattern=pattern)
    if not found:
        raise FileNotFoundError(f"no orthomosaic (.tif) found in {inputs}")
    os.makedirs(out_dir, exist_ok=True)
    dev = _device.resolve(device)
    # fp16 on CUDA GPUs: 2.2 x faster, features within 0.1 of fp32 (correlation 0.999998; bench of 2026-12-15 on
    # Bouamir, RTX 2000 Ada). fp32 elsewhere (no gain on CPU).
    if precision == "auto":
        precision = "fp16" if dev.startswith("cuda") else "fp32"
    print(f"[canobsia] {len(found)} orthomosaic(s), mode {mode}, backbone {backbone}, device {dev}"
          + (f", {precision}" if mode == "v2" else ""), flush=True)
    model, spec, wsrc = backbones.load(backbone, weights=weights, device=dev, tile_size=tile_size,
                                       weights_dir=weights_dir)
    stride = stride or (130 if leg else spec.stride)

    results = []
    for i, m in enumerate(found, 1):
        out = output_path(m["path"], out_dir, mode)
        r = {"mosaic": m["path"], "date": m["date"], "output": out.replace("\\", "/"), "status": None,
             "seconds": None, "error": None}
        if os.path.exists(out) and not overwrite:
            r["status"] = "exists"
            print(f"[canobsia] {i}/{len(found)} {m['name']}: exists, skipped (overwrite=True to redo)", flush=True)
            results.append(r)
            continue
        print(f"[canobsia] {i}/{len(found)} {m['name']}", flush=True)
        t0 = time.time()
        try:
            if leg:
                from canobsia.features import legacy
                legacy.compute(m["path"], out, model, device=dev, stride=stride, batch_size=batch_size,
                               num_workers=num_workers,
                               version="2026-12-15" if mode == "legacy_norm" else "2026-11-30")
            else:
                from canobsia.features import v2
                st = {}
                v2.compute(m["path"], out, model, spec, device=dev, stride=stride, batch_size=batch_size,
                           dtype=dtype, backbone_name=backbone, precision=precision, stats=st,
                           resolution=resolution, resampling=resampling)
                r["stats"] = st
            from canobsia import provenance
            provenance.stamp(out, "FEATURES", {
                "mode": mode, "backbone": backbone, "timm_name": spec.timm_name, "weights": wsrc,
                "tile_size": spec.tile_size, "stride": stride, "resolution": resolution or "native",
                "resampling": st.get("resampled") if mode == "v2" else None,
                "precision": precision if mode == "v2" else "fp32", "dtype": dtype if mode == "v2" else "uint8",
                "source": m["path"], "versions": provenance.versions()}, inherit_from=m["path"])
            r["status"] = "done"
        except Exception as e:  # noqa: BLE001 - one bad mosaic does not stop the series
            r["status"] = "error"
            r["error"] = f"{type(e).__name__}: {e}"
            print(f"[canobsia]   error: {r['error']}", flush=True)
            if os.path.exists(out):
                os.remove(out)
        r["seconds"] = round(time.time() - t0, 1)
        if r["status"] == "done":
            print(f"[canobsia]   done in {r['seconds']} s: {r['output']}", flush=True)
        results.append(r)
    return results
