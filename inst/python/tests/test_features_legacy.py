"""
The port of feature_maps_gen.py (modes legacy and legacy_norm) must give exactly the same files as the original
scripts of DL_pheno: the current one (legacy/DL_pheno, 2026-12-15) and the older ones (legacy/DL_pheno_versions,
2026-11-26 and 2026-11-30). The originals are run with their paths replaced, on CPU, with a fake backbone.
"""
import os
import re
import types

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
torch = pytest.importorskip("torch")
pytest.importorskip("torchgeo")

from rasterio.transform import from_origin  # noqa: E402

from canobsia.features import legacy  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "legacy")
ORIGINAL = os.path.join(ROOT, "DL_pheno", "feature_maps_gen.py")                       # 2026-12-15, f9a9f43
ORIGINAL_1130 = os.path.join(ROOT, "DL_pheno_versions", "feature_maps_gen_bddf8b1_2026-11-30.py")
ORIGINAL_1126 = os.path.join(ROOT, "DL_pheno_versions", "feature_maps_gen_7cb3ae8_2026-11-26.py")


class Fake384(torch.nn.Module):
    """Deterministic 384-dim tokens from the patch means (with a CLS token), like a ViT-S/14 at 518 px."""
    embed_dim = 384
    patch_embed = types.SimpleNamespace(img_size=(518, 518), patch_size=(14, 14))   # read by the version of 15/12

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.proj = torch.randn(3, 384, generator=g) / 50

    def forward_features(self, x):
        t = torch.nn.functional.avg_pool2d(x, 14).flatten(2).transpose(1, 2) @ self.proj
        return torch.cat([torch.zeros(x.shape[0], 1, 384), t], dim=1)

    def cuda(self):
        return self


def _mosaic(path, seed):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, size=(3, 1300, 1100), dtype=np.uint8)
    with rasterio.open(path, "w", driver="GTiff", width=1100, height=1300, count=3, dtype="uint8",
                       crs="EPSG:32632", transform=from_origin(500000, 400000, 0.05, 0.05)) as f:
        f.write(img)


@pytest.mark.skipif(not os.path.exists(ORIGINAL_1130), reason="legacy/DL_pheno_versions not present")
def test_legacy_port_identical_to_version_of_2026_11_30(tmp_path):
    img_dir, out_orig, out_port = tmp_path / "img", tmp_path / "orig", tmp_path / "port"
    for d in (img_dir, out_orig, out_port):
        d.mkdir()
    _mosaic(str(img_dir / "20260101_A.tif"), 1)     # skipped by the original ([1:])
    _mosaic(str(img_dir / "20260201_B.tif"), 2)

    src = open(ORIGINAL_1130, encoding="utf-8").read()
    src = re.sub(r'img_dir = "[^"]*"', f'img_dir = r"{img_dir}"', src)
    src = re.sub(r'out_dir = "[^"]*"', f'out_dir = r"{out_orig}"', src)
    src = src.replace("images = images.cuda()", "images = images.to('cpu')")
    src = src.replace("batch['bbox']", "(batch['bbox'] if 'bbox' in batch else batch['bounds'])")  # torchgeo 0.7
    src = src.replace("num_workers = 4", "num_workers = 0").replace("pin_memory = True", "pin_memory = False")
    mod = types.ModuleType("feature_maps_gen_original")
    exec(compile(src, ORIGINAL_1130, "exec"), mod.__dict__)
    mod.timm = types.SimpleNamespace(create_model=lambda *a, **k: Fake384())
    mod.print = lambda *a, **k: None
    mod.main()

    out = str(out_port / "20260201_B_feat.tif")
    legacy.compute(str(img_dir / "20260201_B.tif"), out, Fake384(), device="cpu", stride=130, batch_size=16,
                   num_workers=0, version="2026-11-30")
    with rasterio.open(out_orig / "20260201_B_feat.tif") as a, rasterio.open(out) as b:
        assert a.profile == b.profile
        np.testing.assert_array_equal(a.read(), b.read())


@pytest.mark.skipif(not os.path.exists(ORIGINAL_1126), reason="legacy/DL_pheno_versions not present")
def test_legacy_port_identical_to_version_of_2026_11_26(tmp_path):
    """version 2026-11-26: tiles normalised by transforms=AugmentationSequential(...)."""
    img_dir, out_orig, out_port = tmp_path / "img", tmp_path / "orig", tmp_path / "port"
    for d in (img_dir, out_orig, out_port):
        d.mkdir()
    _mosaic(str(img_dir / "20260201_B.tif"), 2)
    _run_original(ORIGINAL_1126, img_dir, out_orig)
    out = str(out_port / "20260201_B_feat.tif")
    legacy.compute(str(img_dir / "20260201_B.tif"), out, Fake384(), device="cpu", stride=130, batch_size=4,
                   num_workers=0, version="2026-11-26")
    with rasterio.open(out_orig / "20260201_B_feat.tif") as a, rasterio.open(out) as b:
        assert a.profile == b.profile
        np.testing.assert_array_equal(a.read(), b.read())


@pytest.mark.skipif(not (os.path.exists(ORIGINAL) and os.path.exists(ORIGINAL_1126)), reason="legacy not present")
def test_legacy_norm_identical_to_current_version_of_2026_12_15(tmp_path):
    """version 2026-12-15 (mode legacy_norm) = current script. Same values as 2026-11-26 except in the band covered by
    the last column of tiles, which crosses the east edge of the mosaic: its tiles are now skipped (try / except)."""
    img_dir, out_orig, out_port = tmp_path / "img", tmp_path / "orig", tmp_path / "port"
    for d in (img_dir, out_orig, out_port):
        d.mkdir()
    _mosaic(str(img_dir / "20260201_B.tif"), 2)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"img_dir: '{img_dir.as_posix()}'\nout_dir: '{out_orig.as_posix()}'\n"
                   "model_name: 'vit_small_patch14_dinov2'\nckpt_path: null\nbatch_size: 8\nstride: 130\n"
                   "use_gaussian_window: true\nnum_workers: 0\nuse_chunks: true\nN_chunks: 16\n")
    _run_original(ORIGINAL, img_dir, out_orig, argv=["feature_maps_gen.py", "--config", str(cfg)])
    out = str(out_port / "20260201_B_feat.tif")
    legacy.compute(str(img_dir / "20260201_B.tif"), out, Fake384(), device="cpu", stride=130, batch_size=8,
                   num_workers=0, version="2026-12-15")
    with rasterio.open(out_orig / "20260201_B_feat.tif") as a, rasterio.open(out) as b:
        assert a.profile == b.profile
        np.testing.assert_array_equal(a.read(), b.read())
        cur = b.read()
    old = str(out_port / "old.tif")
    legacy.compute(str(img_dir / "20260201_B.tif"), old, Fake384(), device="cpu", stride=130, batch_size=8,
                   num_workers=0, version="2026-11-26")
    with rasterio.open(old) as c:
        assert c.width == cur.shape[2] + 55
        prev = c.read()[:, :, :cur.shape[2]]
    last_tile = int(np.ceil((1100 - 518) / 130)) * 130      # x of the last column of tiles (GridGeoSampler)
    band = last_tile // 14
    np.testing.assert_array_equal(prev[:, :, :band], cur[:, :, :band])
    assert (prev[:, :, band:] != cur[:, :, band:]).any()


def _run_original(path, img_dir, out_orig, argv=None):
    """Runs an original script of DL_pheno as __main__, on CPU, with the fake backbone."""
    import sys
    src = open(path, encoding="utf-8").read()
    src = re.sub(r'img_dir = "[^"]*"', f'img_dir = r"{img_dir}"', src)
    src = re.sub(r'out_dir = "[^"]*"', f'out_dir = r"{out_orig}"', src)
    src = src.replace("model.cuda()", "model")
    src = src.replace("images = images.cuda()", "images = images.to('cpu')")
    src = src.replace("num_workers = 4", "num_workers = 0").replace("pin_memory = True", "pin_memory = False")
    src = src.replace("batch['bbox']", "(batch['bbox'] if 'bbox' in batch else batch['bounds'])")  # torchgeo 0.7
    # AugmentationSequential of torchgeo < 0.6 applied its torchvision transforms to sample["image"]; newer
    # versions changed the API: the same torchvision transforms are applied here to sample["image"]
    src = src.replace('transforms = AugmentationSequential(T.Resize((targSize, targSize)), T.Normalize(mean=mean, '
                      'std=std), data_keys=["image"])',
                      'transforms = _Aug(T.Resize((targSize, targSize)), T.Normalize(mean=mean, std=std))')
    assert "_Aug(" in src

    class _Aug:
        def __init__(self, *ts):
            self.ts = ts

        def __call__(self, sample):
            x = sample["image"]
            for t in self.ts:
                x = t(x)
            sample["image"] = x
            return sample
    ns = {"__name__": "__main__", "__file__": path, "_Aug": _Aug}
    import builtins
    import timm
    real_create, real_print, real_argv = timm.create_model, builtins.print, sys.argv
    timm.create_model = lambda *a, **k: Fake384()
    try:
        builtins.print = lambda *a, **k: None
        sys.argv = argv or [path]
        exec(compile(src, path, "exec"), ns)
    finally:
        timm.create_model, builtins.print, sys.argv = real_create, real_print, real_argv
