"""
Self-test of the environment: feature map (mode v2) of a small synthetic mosaic, through exactly the code that
cia_features() runs (canobsia.features.run), with an untrained DINOv2 ViT-S/14 whose weights are given as a local
file (no download). Checks that torch, timm, torchvision, Pillow and rasterio load together in the same order as in
a real computation, on the default device.
"""
import os
import tempfile
import time

import numpy as np


def run(device="auto"):
    t0 = time.time()
    try:
        import rasterio
        from rasterio.transform import from_origin

        from canobsia import backbones, device as _device, features
        dev = _device.resolve(device)
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "20260101_Test_ORTHO.tif")
            rng = np.random.default_rng(1)
            img = rng.integers(1, 255, size=(3, 600, 700), dtype=np.uint8)
            big = os.path.join(d, "20260101_Big_ORTHO.tif")      # striped LZW, like the canobsR mosaics
            with rasterio.open(big, "w", driver="GTiff", width=900, height=800, count=3, dtype="uint8", nodata=255,
                               compress="lzw", crs="EPSG:32632",
                               transform=from_origin(500000, 400000, 0.05, 0.05)) as f:
                f.write(rng.integers(1, 255, size=(3, 800, 900), dtype=np.uint8))
            import timm
            import torch
            torch.ones(8, device=dev).sum().item()               # torch (and its OpenMP) initialised first,
            from canobsia import mosaics                          # then the steps of cia_crop_mosaic / bench:
            mosaics.crop(big, src, size=700)                      # GDAL reading LZW + writing deflate
            with rasterio.open(src) as f:
                img = f.read()
            np.linalg.svd(rng.random((300, 50)), full_matrices=False)   # numpy BLAS (PCA of the bench)
            spec = backbones.spec("dinov2_vits14")
            weights = os.path.join(d, "untrained.pth")
            torch.save(timm.create_model(spec.timm_name, pretrained=False, img_size=spec.tile_size).state_dict(),
                       weights)
            res = features.run([src], os.path.join(d, "out"), mode="v2", weights=weights, device=dev,
                               batch_size=4, dtype="float32")
            if res[0]["status"] != "done":
                return {"ok": False, "device": dev, "error": res[0]["error"], "seconds": round(time.time() - t0, 1)}
            with rasterio.open(res[0]["output"]) as f:
                a = f.read()
                ok = (f.count == 384 and f.width == 50 and f.height == 50 and bool(np.isfinite(a).all())
                      and abs(f.transform.a - 0.7) < 1e-9)
        # exact values: tokens = mean colour of their patch, the features must reproduce the image at 1/14
        exact = _exact_check(dev)
    except Exception as e:  # noqa: BLE001 - reported to R
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 1)}
    from canobsia import openmp
    out = {"ok": ok and exact, "device": dev, "seconds": round(time.time() - t0, 1),
           "openmp_runtimes": openmp.loaded(), "openmp_conflict": openmp.conflict(),
           "kmp_duplicate_lib_ok": os.environ.get("KMP_DUPLICATE_LIB_OK", "")}
    if not ok:
        out["error"] = "unexpected feature map (size, transform or values)"
    elif not exact:
        out["error"] = "the feature map of a known image is wrong (blending or numerical problem)"
    return out


def _exact_check(dev):
    import rasterio
    import torch
    from rasterio.transform import from_origin

    from canobsia.backbones import BackboneSpec
    from canobsia.features import v2

    class MeanColour(torch.nn.Module):
        num_prefix_tokens = 1

        def forward_features(self, x):
            t = torch.nn.functional.avg_pool2d(x, 14).flatten(2).transpose(1, 2)
            return torch.cat([torch.zeros(x.shape[0], 1, 3, device=x.device), t], dim=1)

    spec = BackboneSpec("fake", 14, 518, 3, "none", mean=(0, 0, 0), std=(1, 1, 1))
    rng = np.random.default_rng(0)
    cells = rng.integers(1, 255, size=(3, 61, 83)).astype(np.uint8)
    img = np.repeat(np.repeat(cells, 14, axis=1), 14, axis=2)
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "20260101_E_ORTHO.tif")
        with rasterio.open(src, "w", driver="GTiff", width=img.shape[2], height=img.shape[1], count=3,
                           dtype="uint8", crs="EPSG:32632", transform=from_origin(500000, 400000, 0.05, 0.05)) as f:
            f.write(img)
        out = os.path.join(d, "e.tif")
        v2.compute(src, out, MeanColour(), spec, device=dev, batch_size=3, dtype="float32", verbose=False)
        with rasterio.open(out) as f:
            a = f.read()
    return bool(np.allclose(a, cells / 255.0, atol=1e-4))
