"""Feature maps v2 with a fake backbone whose tokens are the mean colour of their patch: checks geometry and blending."""
import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
torch = pytest.importorskip("torch")

from rasterio.transform import from_origin  # noqa: E402

from canobsia.backbones import BackboneSpec  # noqa: E402
from canobsia.features import v2  # noqa: E402


class MeanColour(torch.nn.Module):
    """Token of a patch = its mean (normalised) R, G, B: the features must reproduce the image at 1/14."""
    num_prefix_tokens = 1

    def forward_features(self, x):
        b, c, h, w = x.shape
        t = torch.nn.functional.avg_pool2d(x, 14).flatten(2).transpose(1, 2)       # (b, n, 3)
        return torch.cat([torch.zeros(b, 1, c), t], dim=1)


SPEC = BackboneSpec("fake", 14, 518, 3, "none", mean=(0, 0, 0), std=(1, 1, 1))


def _mosaic(path, img, alpha=None):
    count = 3 if alpha is None else 4
    with rasterio.open(path, "w", driver="GTiff", width=img.shape[2], height=img.shape[1], count=count,
                       dtype="uint8", crs="EPSG:32632", transform=from_origin(500000, 400000, 0.05, 0.05)) as f:
        f.write(img, indexes=[1, 2, 3])
        if alpha is not None:
            f.write(alpha, 4)


@pytest.mark.parametrize("dtype", ["float32", "int16"])
def test_features_reproduce_patch_means(tmp_path, dtype):
    H, W = 14 * 61, 14 * 83                      # several tiles and strips, partial last tiles
    rng = np.random.default_rng(0)
    cells = rng.integers(1, 255, size=(3, H // 14, W // 14)).astype(np.uint8)
    img = np.repeat(np.repeat(cells, 14, axis=1), 14, axis=2)
    src = str(tmp_path / "20260101_T_ORTHO.tif")
    _mosaic(src, img)
    out = str(tmp_path / "feat.tif")
    v2.compute(src, out, MeanColour(), SPEC, stride=126, batch_size=3, dtype=dtype, backbone_name="fake")
    with rasterio.open(out) as f:
        a = f.read(masked=True).astype(np.float64) * (f.scales[0] if dtype == "int16" else 1)
        assert (f.height, f.width) == (H // 14, W // 14)
        assert f.transform.a == pytest.approx(0.7) and f.transform.c == 500000
        assert not np.ma.getmaskarray(a).any()
    np.testing.assert_allclose(a.filled(), cells / 255.0, atol=2e-3)


def test_nodata_outside_alpha(tmp_path):
    H, W = 14 * 40, 14 * 40
    img = np.full((3, H, W), 120, dtype=np.uint8)
    alpha = np.full((H, W), 255, dtype=np.uint8)
    alpha[:, : 14 * 10] = 0                       # left quarter outside the mosaic
    src = str(tmp_path / "20260101_T_ORTHO.tif")
    _mosaic(src, img, alpha)
    out = str(tmp_path / "feat.tif")
    v2.compute(src, out, MeanColour(), SPEC, stride=126, dtype="float32")
    with rasterio.open(out) as f:
        a = f.read(1)
    assert np.isnan(a[:, :10]).all()
    np.testing.assert_allclose(a[:, 10:], 120 / 255, atol=1e-5)


def test_impulse_lands_on_its_cell(tmp_path):
    """A bright 14 x 14 px cell gives its feature exactly at the same cell (the legacy code puts it 1-2 cells north)."""
    H = W = 14 * 100
    img = np.full((3, H, W), 10, dtype=np.uint8)
    r0, c0 = 50, 47
    img[:, r0 * 14:r0 * 14 + 14, c0 * 14:c0 * 14 + 14] = 250
    src = str(tmp_path / "20260101_T_ORTHO.tif")
    _mosaic(src, img)
    out = str(tmp_path / "feat.tif")
    v2.compute(src, out, MeanColour(), SPEC, stride=126, dtype="float32")
    with rasterio.open(out) as f:
        a = f.read(1)
    assert np.unravel_index(np.argmax(a), a.shape) == (r0, c0)
    assert np.sum(a > 0.5) == 1
