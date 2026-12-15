import numpy as np

from canobsia import mosaics, tiling


def test_starts_cover_and_stay_on_grid():
    for length in (100, 518, 519, 1000, 5000):
        s = tiling.starts(length, 518, 126)
        assert s[0] == 0
        assert all(x % 126 == 0 for x in s)
        assert s[-1] + 518 >= length
        assert len(s) == 1 or s[-2] + 518 < length


def test_gaussian_window_max_at_centre():
    w = tiling.gaussian_window(37)
    assert w.shape == (37, 37)
    assert w[18, 18] == w.max() == 1.0


def test_dates_and_discovery(tmp_path):
    for n in ("20261015_Bouamir_ORTHO.tif", "20240111_Mbalmayo_ORTHO_aligned_local.tif", "x_mask.tif", "a.txt"):
        (tmp_path / n).write_bytes(b"")
    found = mosaics.find(str(tmp_path))
    assert [f["date"] for f in found] == ["2024-01-11", "2026-10-15"]
    assert mosaics.date_of("Site_20231399_ORTHO.tif") is None


def test_crop(tmp_path):
    import pytest
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    src = str(tmp_path / "20260105_Bouamir_ORTHO.tif")
    img = np.full((3, 300, 400), 255, dtype=np.uint8)
    img[:, 100:200, 150:250] = 50
    with rasterio.open(src, "w", driver="GTiff", width=400, height=300, count=3, dtype="uint8", nodata=255,
                       crs="EPSG:32633", transform=from_origin(255000, 354000, 0.05, 0.05)) as f:
        f.write(img)
    r = mosaics.crop(src, size=100)
    assert r["output"].endswith("20260105_Bouamir_ORTHO_crop100.tif")
    assert (r["col_off"], r["row_off"], r["valid_fraction"]) == (150, 100, 1.0)
    assert mosaics.date_of(r["output"]) == "2026-01-05"
    with rasterio.open(r["output"]) as c:
        assert (c.width, c.height, c.nodata, c.crs.to_epsg()) == (100, 100, 255, 32633)
        assert c.transform.c == pytest.approx(255000 + 150 * 0.05)
        assert (c.read() == 50).all()
    # centre given in map coordinates, clamped at the edge of the mosaic
    r = mosaics.crop(src, str(tmp_path / "c2.tif"), size=100, x=255000.5, y=354000 - 0.5)
    assert (r["col_off"], r["row_off"]) == (0, 0)
    with pytest.raises(ValueError):
        mosaics.crop(src, str(tmp_path / "c2.tif"), size=100)
