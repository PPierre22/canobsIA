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
