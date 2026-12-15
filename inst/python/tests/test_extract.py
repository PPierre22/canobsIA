"""Extraction of the cells of crowns to Parquet, restart, frozen parameters, backbones from local files."""
import json
import os

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
torch = pytest.importorskip("torch")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyarrow")

from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402

from canobsia import backbones, extract  # noqa: E402
from canobsia.backbones import BackboneSpec  # noqa: E402
from canobsia.features import v2  # noqa: E402

X0, Y0, RES = 500000.0, 400000.0, 0.05


class MeanColour(torch.nn.Module):
    num_prefix_tokens = 1

    def forward_features(self, x):
        t = torch.nn.functional.avg_pool2d(x, 14).flatten(2).transpose(1, 2)
        return torch.cat([torch.zeros(x.shape[0], 1, 3), t], dim=1)


SPEC = BackboneSpec("fake", 14, 518, 3, "none", mean=(0, 0, 0), std=(1, 1, 1))


def _mosaic(path, cells):
    img = np.repeat(np.repeat(cells, 14, axis=1), 14, axis=2)
    with rasterio.open(path, "w", driver="GTiff", width=img.shape[2], height=img.shape[1], count=3, dtype="uint8",
                       crs="EPSG:32632", transform=from_origin(X0, Y0, RES, RES)) as f:
        f.write(img)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    cells = rng.integers(1, 255, size=(3, 70, 90)).astype(np.uint8)
    d = tmp_path / "mosaics"
    d.mkdir()
    for date in ("20250101", "20250201"):
        _mosaic(str(d / f"{date}_Site_ORTHO.tif"), cells)
    c = 0.7                                           # cell size (m)
    crowns = gpd.GeoDataFrame(
        {"tree": [10, 20, 30, 40]},
        geometry=[box(X0 + 5 * c, Y0 - 15 * c, X0 + 15 * c, Y0 - 5 * c),           # 10 x 10 cells
                  box(X0 + 12 * c, Y0 - 12 * c, X0 + 20 * c, Y0 - 8 * c),          # overlaps the first one
                  box(X0 + 500, Y0 - 500, X0 + 510, Y0 - 490),                     # outside the mosaics
                  Point(X0 + 40.5 * c, Y0 - 30.5 * c)],                            # a point (cell 30, 40)
        crs="EPSG:32632").to_crs("EPSG:4326")         # another CRS: reprojected to the one of the mosaics
    gp = str(tmp_path / "crowns.gpkg")
    crowns.to_file(gp)

    def fake_load(name, weights=None, device="cpu", tile_size=None, weights_dir=None):
        return MeanColour(), SPEC, {"source": "test", "sha256": "0" * 64}
    monkeypatch.setattr(backbones, "load", fake_load)
    return d, gp, cells, tmp_path / "out"


@pytest.mark.parametrize("dtype", ["int16", "float32"])
def test_extract_values_and_layout(setup, dtype):
    d, gp, cells, out = setup
    res = extract.run([str(d)], gp, str(out), backbones=["fake"], id_col="tree", dtype=dtype, device="cpu",
                      stride=126)
    assert [r["status"] for r in res] == ["done", "done"]
    run = json.load(open(out / "fake" / "run.json"))
    assert run["params"]["stride"] == 126 and run["params"]["dtype"] == dtype
    df = extract.read(str(out / "fake" / "crowns"))
    assert set(df["date"]) == {"2025-01-01", "2025-02-01"}
    one = df[df["date"] == "2025-01-01"]
    assert sorted(one.groupby("tree").size().to_dict().items()) == [(10, 100), (20, 32), (40, 1)]
    # features = colour of the cell
    exp = cells[:, one["row"].to_numpy(), one["col"].to_numpy()].T / 255.0
    got = one[["f000", "f001", "f002"]].to_numpy()
    assert np.allclose(got, exp, atol=2e-3 if dtype == "int16" else 1e-5)
    # cell centres and distance to the edge of the crown
    a = one[one["tree"] == 10]
    assert np.allclose(a["x"], X0 + (a["col"] + 0.5) * 0.7) and np.allclose(a["y"], Y0 - (a["row"] + 0.5) * 0.7)
    assert np.isclose(a["dist_edge"].min(), 0.35, atol=1e-3) and np.isclose(a["dist_edge"].max(), 3.15, atol=1e-3)
    # colour of the cells (R, G, B): the colour of the mosaic, all pixels valid
    assert np.array_equal(one[["R", "G", "B"]].to_numpy(), cells[:, one["row"], one["col"]].T)
    assert (one["valid_frac"] == 1).all()
    p = one[one["tree"] == 40]
    assert (p["row"].item(), p["col"].item()) == (30, 40) and np.isnan(p["dist_edge"].item())
    st = json.load(open(out / "fake" / "status" / "20250101_Site_ORTHO.json"))
    assert st["status"] == "done" and st["n_crowns"] == 3 and st["n_cells"] == 133
    assert not list((out / "fake").glob("features/*.tif"))
    assert "end: 2 done" in open(out / "fake" / "log.txt").read()


def test_restart_and_frozen_parameters(setup):
    d, gp, _, out = setup
    extract.run([str(d)], gp, str(out), backbones=["fake"], device="cpu", stride=126, keep_features=True)
    assert len(list((out / "fake" / "features").glob("*.tif"))) == 2
    os.remove(out / "fake" / "crowns" / "20250201_Site_ORTHO.parquet")          # as if interrupted
    res = extract.run([str(d)], gp, str(out), backbones=["fake"], device="cpu", stride=126)
    assert [r["status"] for r in res] == ["exists", "done"]
    with pytest.raises(ValueError, match="other parameters"):
        extract.run([str(d)], gp, str(out), backbones=["fake"], device="cpu", stride=70)
    rows = extract.summary(str(out))
    assert len(rows) == 2 and all(r["status"] == "done" for r in rows)


def test_shard(setup):
    d, gp, _, out = setup
    r0 = extract.run([str(d)], gp, str(out), backbones=["fake"], device="cpu", shard="0/2")
    r1 = extract.run([str(d)], gp, str(out), backbones=["fake"], device="cpu", shard="1/2")
    assert len(r0) == len(r1) == 1 and r0[0]["mosaic"] != r1[0]["mosaic"]


def test_resolution_resampling(tmp_path):
    rng = np.random.default_rng(2)
    cells = rng.integers(1, 255, size=(3, 40, 50)).astype(np.uint8)
    src = str(tmp_path / "20250101_S_ORTHO.tif")
    _mosaic(src, cells)
    out = str(tmp_path / "f.tif")
    st = {}
    v2.compute(src, out, MeanColour(), SPEC, device="cpu", stride=126, dtype="float32", verbose=False,
               resolution=0.10, stats=st)
    with rasterio.open(out) as f:
        assert abs(f.transform.a - 1.4) < 1e-9 and f.width == 25 and f.height == 20
        a = f.read()
    assert st["resampled"]["resampling"] == "average"
    # each cell of 1.4 m = mean of 2 x 2 cells of 0.7 m
    exp = cells.reshape(3, 20, 2, 25, 2).mean(axis=(2, 4)) / 255.0
    assert np.allclose(a, exp, atol=2e-3)


@pytest.mark.parametrize("name", ["dinov3_vits16", "dinov2_vits14_reg4"])
def test_backbones_from_local_files(tmp_path, name):
    """Real timm architectures with weights from a file (as offline): tokens placed on the grid, prefix removed."""
    import timm
    s = backbones.spec(name)
    m = timm.create_model(s.timm_name, pretrained=False, img_size=s.tile_size, num_classes=0)
    # a training checkpoint like the one of Pl@ntNet: {"state_dict": {"module.xxx": ..., "head.weight": ...}}
    sd = {"module." + k: v for k, v in m.state_dict().items()}
    sd["module.head.weight"] = torch.zeros(10, s.embed_dim)
    wf = str(tmp_path / "ckpt.pth.tar")
    torch.save({"state_dict": sd, "epoch": 3}, wf)
    model, spec, src = backbones.load(name, weights=wf)
    assert src["source"] == "file" and src["checkpoint_key"] == "state_dict" and len(src["sha256"]) == 64
    assert src["sha256"] == backbones.fingerprint(m)
    rng = np.random.default_rng(3)
    cells = rng.integers(1, 255, size=(3, 40, 45)).astype(np.uint8)
    p = s.patch_size
    img = np.repeat(np.repeat(cells, p, axis=1), p, axis=2)
    mos = str(tmp_path / "20250101_S_ORTHO.tif")
    with rasterio.open(mos, "w", driver="GTiff", width=img.shape[2], height=img.shape[1], count=3, dtype="uint8",
                       crs="EPSG:32632", transform=from_origin(X0, Y0, RES, RES)) as f:
        f.write(img)
    out = str(tmp_path / "f.tif")
    v2.compute(mos, out, model, spec, stride=spec.stride, dtype="float32", verbose=False)
    with rasterio.open(out) as f:
        assert f.count == s.embed_dim and f.width == 45 and f.height == 40
        assert abs(f.transform.a - RES * p) < 1e-9
        assert np.isfinite(f.read()).all()
    # another tile size: position embeddings of the file resampled (DINOv2) / RoPE (DINOv3)
    model2, spec2, _ = backbones.load(name, weights=wf, tile_size=8 * p * 4)
    assert spec2.tile_size == 8 * p * 4


def test_backbone_table_and_errors():
    t = {r["backbone"]: r for r in backbones.table()}
    assert t["dinov2_vits14"]["stride"] == 126 and t["dinov3_vits16"]["stride"] == 128
    assert t["dinov2_vitb14_reg4_plantnet"]["weights"] == "local file"
    with pytest.raises(ValueError, match="no public weights"):
        backbones.load("dinov2_vitb14_reg4_plantnet")
    with pytest.raises(ValueError, match="multiple of the patch"):
        backbones.spec("dinov3_vits16", tile_size=518)


def test_min_dist_edge_at_extraction(setup):
    d, gp, _, out = setup
    extract.run([str(d)], gp, str(out), backbones=["fake"], id_col="tree", device="cpu", min_dist_edge=2.0,
                pattern="20250101")
    df = extract.read(str(out / "fake" / "crowns"))
    assert df.groupby("tree").size().to_dict() == {10: 16, 40: 1}


def test_fixed_pixels_then_extraction_with_cache(setup, tmp_path):
    """sample.pixels -> points with their crown; extract.run on the points: same points at every date."""
    from canobsia import sample
    d, gp, cells, out = setup
    g = gpd.read_file(gp).to_crs("EPSG:32632")
    poly = str(tmp_path / "crowns_utm.gpkg")
    g.to_file(poly)
    pts = str(tmp_path / "points.gpkg")
    r = sample.pixels(poly, pts, "tree", ids=[10, 20], spacing=1.0, min_dist_edge=1.0, n_per_crown=6,
                      min_points=8, seed=3)
    assert r["crowns_kept"] == 1 and r["crowns_too_small"] == 1       # 20: too thin for 8 points
    p = gpd.read_file(pts)
    assert len(p) == 6 and set(p["tree"]) == {10} and (p["dist_edge"] >= 1.0).all()
    again = str(tmp_path / "points2.gpkg")
    sample.pixels(poly, again, "tree", ids=[10], spacing=1.0, min_dist_edge=1.0, n_per_crown=6, min_points=8, seed=3)
    assert gpd.read_file(again).geometry.equals(p.geometry)          # same draw when the selection changes
    cache = tmp_path / "cache"
    res = extract.run([str(d)], pts, str(out), backbones=["fake", "fake2"], id_col="point_id", keep_cols=["tree"],
                      device="cpu", cache_dir=str(cache))
    assert [x["status"] for x in res] == ["done"] * 4 and not list(cache.iterdir())
    df = extract.read(str(out / "fake" / "crowns"))
    assert len(df) == 12 and df.groupby("point_id").size().eq(2).all()
    a = df[df["date"] == "2025-01-01"].set_index("point_id").sort_index()
    b = df[df["date"] == "2025-02-01"].set_index("point_id").sort_index()
    assert (a[["row", "col"]].to_numpy() == b[["row", "col"]].to_numpy()).all()
    assert np.allclose(a["dist_edge"], p.set_index("point_id").sort_index()["dist_edge"], atol=1e-4)
    exp = cells[:, a["row"], a["col"]].T / 255.0
    assert np.allclose(a[["f000", "f001", "f002"]].to_numpy(), exp, atol=2e-3)
