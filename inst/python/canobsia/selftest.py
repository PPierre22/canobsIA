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
            with rasterio.open(src, "w", driver="GTiff", width=700, height=600, count=3, dtype="uint8",
                               crs="EPSG:32632", transform=from_origin(500000, 400000, 0.05, 0.05)) as f:
                f.write(img)
            import timm
            import torch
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
                ok = (f.count == 384 and f.width == 50 and f.height == 43 and bool(np.isfinite(a).all())
                      and abs(f.transform.a - 0.7) < 1e-9)
    except Exception as e:  # noqa: BLE001 - reported to R
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 1)}
    return {"ok": ok, "device": dev, "seconds": round(time.time() - t0, 1),
            **({} if ok else {"error": "unexpected feature map (size, transform or values)"})}
