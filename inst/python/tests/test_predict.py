"""Prediction of deciduousness with the stored coefficients: same numbers as scikit-learn, maps, nodata."""
import os

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from canobsia import predict  # noqa: E402

HERE = os.path.dirname(__file__)


def test_coefficients_reproduce_sklearn_predict_proba():
    """Reference: predict_proba[:, 0] of the pickle of H. Tulet (scikit-learn 1.8) on 300 random uint8 rows."""
    d = np.load(os.path.join(HERE, "data_HT_reference.npz"))
    m = predict.load("HT")
    p = predict.proba(d["X"], m)
    assert np.max(np.abs(p - d["p0"])) < 1e-12
    assert np.array_equal((254 * p).astype(np.uint8), (254 * d["p0"]).astype(np.uint8))
    assert m["coef"].shape == (384,) and m["features"]["mode"] == "legacy_norm"


def test_map_with_nodata_from_the_mosaic(tmp_path):
    rng = np.random.default_rng(0)
    H, W = 20, 30
    X = rng.integers(0, 256, size=(384, H, W), dtype=np.uint8)
    feat = str(tmp_path / "20250101_Site_ORTHO_feat.tif")
    with rasterio.open(feat, "w", driver="GTiff", width=W, height=H, count=384, dtype="uint8", nodata=255,
                       crs="EPSG:32633", transform=from_origin(500000, 400000, 0.7, 0.7)) as f:
        f.write(X)
    mos = str(tmp_path / "20250101_Site_ORTHO.tif")
    img = np.full((3, H * 14, W * 14), 100, np.uint8)
    img[:, :, 20 * 14:] = 255                                      # right part outside the mosaic (nodata 255)
    with rasterio.open(mos, "w", driver="GTiff", width=W * 14, height=H * 14, count=3, dtype="uint8", nodata=255,
                       crs="EPSG:32633", transform=from_origin(500000, 400000, 0.05, 0.05)) as f:
        f.write(img)
    out = str(tmp_path / "pred")
    res = predict.run([feat], out, mosaics=[mos])
    assert res[0]["status"] == "done"
    with rasterio.open(res[0]["output"]) as f:
        a = f.read(1)
        assert f.nodata == 255 and f.tags()["CANOBS_PREDICT_COEFS"] == "HT"
    m = predict.load("HT")
    exp = (254 * predict.proba(X.reshape(384, -1).T, m)).astype(np.uint8).reshape(H, W)
    assert np.array_equal(a[:, :20], exp[:, :20]) and (a[:, 20:] == 255).all()
    # float32 output, no mosaic: every cell predicted
    res = predict.run([feat], str(tmp_path / "pf"), dtype="float32")
    with rasterio.open(res[0]["output"]) as f:
        assert np.isfinite(f.read(1)).all()


def test_refuses_v2_maps_and_unknown_coefs(tmp_path):
    feat = str(tmp_path / "20250101_S_ORTHO_feat_v2.tif")
    with rasterio.open(feat, "w", driver="GTiff", width=4, height=4, count=384, dtype="int16",
                       crs="EPSG:32633", transform=from_origin(0, 0, 0.7, 0.7)) as f:
        f.write(np.zeros((384, 4, 4), np.int16))
        f.update_tags(CANOBS_FEATURES_MODE="v2")
    res = predict.run([feat], str(tmp_path / "o"))
    assert res[0]["status"] == "error" and "legacy" in res[0]["error"]
    with pytest.raises(ValueError, match="unknown coefficient set"):
        predict.load("XX")
    assert [a["coefs"] for a in predict.available()] == ["HT"]


def test_refuses_legacy_maps_with_raw_tiles(tmp_path):
    feat = str(tmp_path / "20250101_S_ORTHO_feat.tif")
    with rasterio.open(feat, "w", driver="GTiff", width=4, height=4, count=384, dtype="uint8",
                       crs="EPSG:32633", transform=from_origin(0, 0, 0.7, 0.7)) as f:
        f.write(np.zeros((384, 4, 4), np.uint8))
        f.update_tags(CANOBS_FEATURES_MODE="legacy")
    res = predict.run([feat], str(tmp_path / "o"))
    assert res[0]["status"] == "error" and "legacy_norm" in res[0]["error"]
