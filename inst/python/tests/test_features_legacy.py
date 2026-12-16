"""
The port of feature_maps_gen.py (mode legacy) must give exactly the same file as the original script of DL_pheno.
The original is run from legacy/DL_pheno with its hard-coded paths replaced, on CPU, with a fake backbone.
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

ORIGINAL = os.path.join(os.path.dirname(__file__), "..", "..", "..", "legacy", "DL_pheno", "feature_maps_gen.py")


class Fake384(torch.nn.Module):
    """Deterministic 384-dim tokens from the patch means (with a CLS token), like a ViT-S/14 at 518 px."""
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


@pytest.mark.skipif(not os.path.exists(ORIGINAL), reason="legacy/DL_pheno not present")
def test_legacy_port_identical_to_original(tmp_path, monkeypatch):
    img_dir, out_orig, out_port = tmp_path / "img", tmp_path / "orig", tmp_path / "port"
    for d in (img_dir, out_orig, out_port):
        d.mkdir()
    _mosaic(str(img_dir / "20260101_A.tif"), 1)     # skipped by the original ([1:])
    _mosaic(str(img_dir / "20260201_B.tif"), 2)

    src = open(ORIGINAL, encoding="utf-8").read()
    src = re.sub(r'img_dir = "[^"]*"', f'img_dir = r"{img_dir}"', src)
    src = re.sub(r'out_dir = "[^"]*"', f'out_dir = r"{out_orig}"', src)
    src = src.replace("images = images.cuda()", "images = images.to('cpu')")
    src = src.replace("batch['bbox']", "(batch['bbox'] if 'bbox' in batch else batch['bounds'])")  # torchgeo 0.7
    src = src.replace("num_workers = 4", "num_workers = 0").replace("pin_memory = True", "pin_memory = False")
    mod = types.ModuleType("feature_maps_gen_original")
    exec(compile(src, ORIGINAL, "exec"), mod.__dict__)
    mod.timm = types.SimpleNamespace(create_model=lambda *a, **k: Fake384())
    mod.print = lambda *a, **k: None
    mod.main()

    out = str(out_port / "20260201_B_feat.tif")
    legacy.compute(str(img_dir / "20260201_B.tif"), out, Fake384(), device="cpu", stride=130, batch_size=16,
                   num_workers=0)
    with rasterio.open(out_orig / "20260201_B_feat.tif") as a, rasterio.open(out) as b:
        assert a.profile == b.profile
        np.testing.assert_array_equal(a.read(), b.read())


ORIGINAL_1126 = os.path.join(os.path.dirname(__file__), "..", "..", "..", "legacy", "DL_pheno_versions",
                             "feature_maps_gen_4b6612e_2026-11-26.py")


@pytest.mark.skipif(not os.path.exists(ORIGINAL_1126), reason="legacy/DL_pheno_versions not present")
def test_legacy_normalize_identical_to_version_of_2026_11_26(tmp_path):
    """normalize=True reproduces the version of 26/11 (tiles normalised by transforms=AugmentationSequential(...))."""
    img_dir, out_orig, out_port = tmp_path / "img", tmp_path / "orig", tmp_path / "port"
    for d in (img_dir, out_orig, out_port):
        d.mkdir()
    _mosaic(str(img_dir / "20260201_B.tif"), 2)
    src = open(ORIGINAL_1126, encoding="utf-8").read()
    src = re.sub(r'img_dir = "[^"]*"', f'img_dir = r"{img_dir}"', src)
    src = re.sub(r'out_dir = "[^"]*"', f'out_dir = r"{out_orig}"', src)
    src = src.replace("images = images.cuda()", "images = images.to('cpu')")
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
    ns = {"__name__": "__main__", "__file__": ORIGINAL_1126, "_Aug": _Aug}
    import builtins
    import timm
    real_create = timm.create_model
    timm.create_model = lambda *a, **k: Fake384()
    real_print = builtins.print
    try:
        builtins.print = lambda *a, **k: None
        exec(compile(src, ORIGINAL_1126, "exec"), ns)
    finally:
        timm.create_model = real_create
        builtins.print = real_print
    out = str(out_port / "20260201_B_feat.tif")
    legacy.compute(str(img_dir / "20260201_B.tif"), out, Fake384(), device="cpu", stride=130, batch_size=4,
                   num_workers=0, normalize=True)
    with rasterio.open(out_orig / "20260201_B_feat.tif") as a, rasterio.open(out) as b:
        assert a.profile == b.profile
        np.testing.assert_array_equal(a.read(), b.read())
