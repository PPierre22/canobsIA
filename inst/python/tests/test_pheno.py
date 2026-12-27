"""Phenophase models: stored files, checks of the series, crowns, maps (normal and fine) and crowns from maps."""
import os

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
torch = pytest.importorskip("torch")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")

from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import box  # noqa: E402

from canobsia import backbones, pheno  # noqa: E402
from canobsia.backbones import BackboneSpec  # noqa: E402

X0, Y0, RES = 500000.0, 400000.0, 0.05
P = 16
DATES = ("20250101", "20250115", "20250201", "20250215", "20250301", "20250315")


class FakeDino(torch.nn.Module):
    """384 'features' made from the mean colour of each 16 x 16 patch (deterministic)."""
    num_prefix_tokens = 1

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.w = torch.randn(3, 384, generator=g)

    def forward_features(self, x):
        t = torch.nn.functional.avg_pool2d(x, P).flatten(2).transpose(1, 2)        # (B, tokens, 3)
        f = torch.tanh(t @ self.w)
        return torch.cat([torch.zeros(x.shape[0], 1, 384), f], dim=1)


SPEC = BackboneSpec("fake", P, 64, 384, "none", mean=(0, 0, 0), std=(1, 1, 1))


def _mosaic(path, cells, res=RES, x0=X0):
    img = np.repeat(np.repeat(cells, P, axis=1), P, axis=2)
    with rasterio.open(path, "w", driver="GTiff", width=img.shape[2], height=img.shape[1], count=3, dtype="uint8",
                       crs="EPSG:32632", transform=from_origin(x0, Y0, res, res)) as f:
        f.write(img)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    d = tmp_path / "mosaics"
    d.mkdir()
    for k, date in enumerate(DATES):
        cells = rng.integers(20, 235, size=(3, 10, 12)).astype(np.uint8)
        _mosaic(str(d / f"{date}_Site_ORTHO_aligned.tif"), cells)
    c = P * RES                                            # 0.8 m
    crowns = gpd.GeoDataFrame({"tree": [1, 2, 3], "sp": ["a", "b", "c"]},
                              geometry=[box(X0 + 1 * c, Y0 - 5 * c, X0 + 5 * c, Y0 - 1 * c),
                                        box(X0 + 6 * c, Y0 - 9 * c, X0 + 11 * c, Y0 - 5 * c),
                                        box(X0 + 500, Y0 - 500, X0 + 510, Y0 - 490)],      # outside
                              crs="EPSG:32632")
    gp = str(tmp_path / "crowns.gpkg")
    crowns.to_file(gp)

    def fake_load(name, weights=None, device="cpu", tile_size=None, weights_dir=None):
        return FakeDino(), SPEC, {"source": "test", "sha256": "0" * 64}
    monkeypatch.setattr(backbones, "load", fake_load)
    return d, gp, tmp_path


def test_models_stored_and_loaded():
    av = {m["model"]: m for m in pheno.available()}
    assert set(av) >= {"tempcnn_couronne", "tempcnn_pixel"}
    for name, n_out in (("tempcnn_couronne", 4), ("tempcnn_pixel", 3)):
        m, meta, arr = pheno.load(name)
        x = torch.zeros(2, 7, meta["architecture"]["n_in"])
        assert tuple(m(x).shape) == (2, 7, n_out)
        assert meta["auteur"] == "PPierre22"
    assert not any(m.startswith("deciduousness") for m in av)


def test_window_is_two_before_two_after():
    """The prediction of a date depends on the 2 images before and after, not on the others."""
    m, meta, _ = pheno.load("tempcnn_couronne")
    rng = np.random.default_rng(2)
    x = torch.from_numpy(rng.normal(size=(1, 12, meta["architecture"]["n_in"])).astype(np.float32))
    y0 = m(x)[0, 6]
    for t in (4, 5, 7, 8):
        x2 = x.clone(); x2[0, t] += 5
        assert not torch.allclose(m(x2)[0, 6], y0)
    for t in (0, 1, 2, 3, 9, 10, 11):
        x2 = x.clone(); x2[0, t] += 5
        assert torch.allclose(m(x2)[0, 6], y0, atol=1e-6)


def test_gap_input():
    g = pheno.gap_input(["2025-01-01", "2025-01-15", "2025-08-01"])
    np.testing.assert_allclose(g, np.log1p([60, 14, 120]) / np.log1p(120), rtol=1e-6)


def test_series_checks(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    for date in DATES[:4]:
        _mosaic(str(d / f"{date}_Site_ORTHO.tif"), np.ones((3, 2, 2), np.uint8))
    with pytest.raises(ValueError, match="at least 5"):
        pheno.check_series(str(d))
    _mosaic(str(d / f"{DATES[4]}_Site_ORTHO.tif"), np.ones((3, 2, 2), np.uint8))
    assert [m["date"] for m in pheno.check_series(str(d))] == sorted(m["date"] for m in pheno.check_series(str(d)))
    _mosaic(str(d / f"{DATES[4]}_Site_ORTHO_v2.tif"), np.ones((3, 2, 2), np.uint8))
    with pytest.raises(ValueError, match="several mosaics"):
        pheno.check_series(str(d))
    os.remove(d / f"{DATES[4]}_Site_ORTHO_v2.tif")
    _mosaic(str(d / "Site_ORTHO_sans_date.tif"), np.ones((3, 2, 2), np.uint8))
    with pytest.raises(ValueError, match="no date"):
        pheno.check_series(str(d))


def test_decide_and_crown_rule():
    _, meta, _ = pheno.load("tempcnn_couronne")
    P_ = np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    assert list(pheno.decide(P_, meta)) == ["D", "L", "F", "DL"]
    _, mp, _ = pheno.load("tempcnn_pixel")
    r = mp["regle_couronne"]
    lab = pheno.crown_rule(np.array([0, r["part_D"], r["part_D"], 0]), np.array([0, 0, 0, r["part_F"]]),
                           np.array([1, r["part_L"], 0, 0]), mp)
    assert list(lab) == ["L", "DL", "D", "F"]


def test_crowns(setup):
    d, gp, tmp = setup
    out = str(tmp / "pheno.csv")
    res = pheno.crowns(str(d), gp, out, id_col="tree", keep_cols=["sp"], device="cpu")
    t = pd.read_csv(out)
    assert res["n_crowns"] == 2 and len(t) == 2 * len(DATES)                   # crown 3 is outside the mosaics
    assert {"P_L", "P_D", "P_F", "P_DL", "label", "n_before", "n_after", "sp", "site"} <= set(t.columns)
    np.testing.assert_allclose(t[["P_L", "P_D", "P_F", "P_DL"]].sum(axis=1), 1, atol=1e-3)
    assert set(t.label) <= {"L", "D", "F", "DL"}
    t1 = t[t.tree == 1].sort_values("date")
    assert list(t1.n_before) == [0, 1, 2, 2, 2, 2] and list(t1.n_after) == [2, 2, 2, 2, 1, 0]
    # the extraction is reused: a second run does not compute the features again
    res2 = pheno.crowns(str(d), gp, out, id_col="tree", keep_cols=["sp"], device="cpu", overwrite=True)
    pd.testing.assert_series_equal(pd.read_csv(out).P_D, t.P_D)
    assert res2["n_rows"] == res["n_rows"]


@pytest.mark.parametrize("fine", [False, True])
def test_maps_and_crowns_from_maps(setup, fine):
    d, gp, tmp = setup
    od = str(tmp / ("maps_fine" if fine else "maps"))
    rep = pheno.maps(str(d), od, device="cpu", fine=fine, block=4, verbose=False)
    outs = [r["output"] for r in rep["pass2"]]
    assert len(outs) == len(DATES) and all(r["status"] == "done" for r in rep["pass2"])
    assert not [f for f in os.listdir(os.path.join(od, "_work")) if f.endswith(".tif")]     # pass 1 deleted
    with rasterio.open(outs[0]) as s:
        a = s.read()
        assert s.count == 3 and s.dtypes[0] == "uint8"
        assert abs(s.transform.a - (0.4 if fine else 0.8)) < 1e-9
        assert (s.width, s.height) == ((24, 20) if fine else (12, 10))
    v = a[0] != 255
    assert v.mean() > 0.9
    np.testing.assert_allclose(a[:, v].astype(int).sum(0), 254, atol=3)
    if not fine:
        out = str(tmp / "from_maps.csv")
        res = pheno.crowns_from_maps(od, gp, out, id_col="tree")
        t = pd.read_csv(out)
        assert res["n_crowns"] == 2 and len(t) == 2 * len(DATES)
        assert set(t.label) <= {"L", "D", "F", "DL"}
        np.testing.assert_allclose(t[["share_D", "share_F", "share_L"]].sum(axis=1), 1, atol=1e-6)


def test_maps_sharded_passes(setup):
    """Pass 1 split in 2 shards, then pass 2 alone: same maps as in one go."""
    d, gp, tmp = setup
    a, b = str(tmp / "one"), str(tmp / "two")
    pheno.maps(str(d), a, device="cpu", block=4, verbose=False)
    for s in ("0/2", "1/2"):
        pheno.maps(str(d), b, device="cpu", step="cells", shard=s, verbose=False)
    pheno.maps(str(d), b, device="cpu", step="maps", block=5, verbose=False)
    for f in sorted(os.listdir(a)):
        if f.endswith("_pheno.tif"):
            with rasterio.open(os.path.join(a, f)) as x, rasterio.open(os.path.join(b, f)) as y:
                np.testing.assert_array_equal(x.read(), y.read())


def test_maps_pixel_size_rounding(setup, tmp_path):
    """Aligned mosaics whose pixel size differs by rounding (1e-6 relative, as seen in canobsR's outputs) are
    accepted; a grid shifted by half a cell is refused."""
    d, gp, tmp = setup
    rng = np.random.default_rng(3)
    e = tmp_path / "arrondi"
    e.mkdir()
    for k, date in enumerate(DATES):
        _mosaic(str(e / f"{date}_Site_ORTHO.tif"), rng.integers(20, 235, size=(3, 10, 12)).astype(np.uint8),
                res=RES * (1 + (k % 3) * 1e-6))
    rep = pheno.maps(str(e), str(tmp / "m_arrondi"), device="cpu", verbose=False)
    assert all(r["status"] == "done" for r in rep["pass2"])
    f = tmp_path / "autre"
    f.mkdir()
    for k, date in enumerate(DATES):
        _mosaic(str(f / f"{date}_Site_ORTHO.tif"), rng.integers(20, 235, size=(3, 10, 12)).astype(np.uint8),
                x0=X0 + (P * RES / 2 if k == 3 else 0))
    with pytest.raises(ValueError, match="shifted"):
        pheno.maps(str(f), str(tmp / "m_autre"), device="cpu", verbose=False)


@pytest.mark.parametrize("fine", [False, True])
def test_maps_mask(setup, fine):
    """Cells whose centre falls on mask_value (here 1, left half of the area, mask at 0.3 m) are nodata; the
    others are computed; mask_value None masks the nodata of the mask; a mask elsewhere is refused."""
    d, gp, tmp = setup
    mk = str(tmp / "masque.tif")
    xm = X0 + 6 * P * RES                       # boundary: 6 cells from the west edge
    a = np.zeros((40, 40), np.uint8); a[:, :20] = 1      # 40 x 0.3 m = 12 m; 20 x 0.3 = 6 m = 7.5 cells
    with rasterio.open(mk, "w", driver="GTiff", width=40, height=40, count=1, dtype="uint8", crs="EPSG:32632",
                       transform=from_origin(xm - 6, Y0 + 1, 0.3, 0.3), nodata=None) as f:
        f.write(a[None])
    rep = pheno.maps(str(d), str(tmp / f"m_mask_{fine}"), device="cpu", fine=fine, mask=mk, mask_value=1,
                     verbose=False, keep_work=True)
    with rasterio.open(rep["pass2"][2]["output"]) as s:
        v, t = s.read(1), s.transform
    xc = t.c + (np.arange(v.shape[1]) + 0.5) * t.a
    west = xc < xm
    ref = pheno.maps(str(d), str(tmp / f"m_ref_{fine}"), device="cpu", fine=fine, step="maps", verbose=False,
                     work_dir=str(tmp / f"m_mask_{fine}" / "_work"), keep_work=True)
    with rasterio.open(ref["pass2"][2]["output"]) as s:
        v0 = s.read(1)
    assert (v[:, west] == 255).all() and (v0[:, west] != 255).mean() > 0.8
    assert (v[:, ~west] == v0[:, ~west]).all()
    a2 = np.where(a == 1, 255, 0).astype(np.uint8)
    with rasterio.open(mk, "w", driver="GTiff", width=40, height=40, count=1, dtype="uint8", crs="EPSG:32632",
                       transform=from_origin(xm - 6, Y0 + 1, 0.3, 0.3), nodata=255) as f:
        f.write(a2[None])
    rep = pheno.maps(str(d), str(tmp / f"m_mask_na_{fine}"), device="cpu", fine=fine, mask=mk, verbose=False)
    with rasterio.open(rep["pass2"][2]["output"]) as s:
        assert (s.read(1) == v).all()
    with rasterio.open(mk, "w", driver="GTiff", width=40, height=40, count=1, dtype="uint8", crs="EPSG:32632",
                       transform=from_origin(X0 + 5000, Y0, 0.3, 0.3)) as f:
        f.write(a[None])
    with pytest.raises(ValueError, match="does not overlap"):
        pheno.maps(str(d), str(tmp / f"m_mask_ailleurs_{fine}"), device="cpu", fine=fine, mask=mk, mask_value=1,
                   verbose=False, step="maps", work_dir=str(tmp / f"m_mask_{fine}" / "_work"))
