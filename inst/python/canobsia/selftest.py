"""
Self-test of the environment: feature map (mode v2) of a small synthetic mosaic with an untrained DINOv2 ViT-S/14
(no download), on the default device. Checks that torch, timm and rasterio work together.
"""
import importlib
import os
import tempfile
import time

import numpy as np


def run(device="auto"):
    import rasterio
    import timm
    from rasterio.transform import from_origin

    from canobsia import backbones, device as _device
    from canobsia.features import v2

    t0 = time.time()
    # the imports that the feature maps need, one by one, so that a broken one is named (e.g. a DLL of Pillow)
    for mod in ("numpy", "PIL.Image", "torch", "torchvision", "timm", "rasterio"):
        try:
            importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001 - reported to R
            return {"ok": False, "error": f"import of {mod} failed: {type(e).__name__}: {e}",
                    "seconds": round(time.time() - t0, 1)}
    dev = _device.resolve(device)
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "20260101_Test_ORTHO.tif")
        rng = np.random.default_rng(1)
        img = rng.integers(1, 255, size=(3, 600, 700), dtype=np.uint8)
        with rasterio.open(src, "w", driver="GTiff", width=700, height=600, count=3, dtype="uint8",
                           crs="EPSG:32632", transform=from_origin(500000, 400000, 0.05, 0.05)) as f:
            f.write(img)
        spec = backbones.spec("dinov2_vits14")
        model = timm.create_model(spec.timm_name, pretrained=False, img_size=spec.tile_size).eval().to(dev)
        out = os.path.join(d, "feat.tif")
        v2.compute(src, out, model, spec, device=dev, stride=126, batch_size=4, dtype="float32")
        with rasterio.open(out) as f:
            a = f.read()
            ok = (f.count == 384 and f.width == 50 and f.height == 43 and bool(np.isfinite(a).all())
                  and abs(f.transform.a - 0.7) < 1e-9)
    return {"ok": ok, "device": dev, "seconds": round(time.time() - t0, 1)}
