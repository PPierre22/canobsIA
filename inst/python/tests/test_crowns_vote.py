"""Vote between dates: groups, outline, overlaps, choice of the dates, a date added later. Without GPU nor mosaic."""
import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import box  # noqa: E402

from canobsia.crowns_vote import vote, without_overlap  # noqa: E402

DATES = ("20250101", "20250115", "20250201", "20250215")


def _date(folder, date, crowns, crs="EPSG:32632"):
    f = folder / f"{date}_Site_ORTHO_crowns.gpkg"
    gpd.GeoDataFrame({"score": [s for _, s in crowns]}, geometry=[g for g, _ in crowns], crs=crs).to_file(f, driver="GPKG")
    return str(f)


def _series(folder):
    """A: 4 dates, outline wrong at the first one; B: dates 1 and 2; C: last date only."""
    a, b, c = box(0, 0, 10, 10), box(20, 0, 26, 6), box(40, 0, 46, 6)
    return [_date(folder, DATES[0], [(box(0, 0, 14, 10), .9), (b, .8)]), _date(folder, DATES[1], [(a, .8), (b, .6)]),
            _date(folder, DATES[2], [(a, .8)]), _date(folder, DATES[3], [(a, .7), (c, .9)])]


def test_vote_keeps_the_crowns_seen_again_with_their_common_outline(tmp_path):
    f, out = _series(tmp_path), tmp_path / "vote" / "v.gpkg"
    r = vote(f[::-1], str(out))                                        # any order of the files
    assert r["min_dates"] == 2 and r["dates"][-1] == "2025-02-15" and r["crowns"] == 2 and r["seen_last"] == 1
    g = gpd.read_file(out)
    assert list(g.n_dates) == [4, 2] and list(g.share) == [1, .5] and list(g.seen_last) == [1, 0]
    assert g.dates[1] == "20250101 20250115" and list(g.first_seen.astype(str))[1] == "2025-01-01"
    assert np.allclose(g.score, [.8, .7]) and g.crs.to_epsg() == 32632
    a = box(0, 0, 10, 10)
    assert g.geometry[0].intersection(a).area / g.geometry[0].union(a).area > .97
    assert [p.name for p in out.parent.iterdir()] == ["v.gpkg"]


def test_min_dates_and_last_dates(tmp_path):
    f, out = _series(tmp_path), str(tmp_path / "v.gpkg")
    assert vote(f, out, min_dates=1)["crowns"] == 3
    assert vote(f, out, min_dates=3)["crowns"] == 1
    r = vote(f, out, n_last=2)
    assert r["dates"] == ["2025-02-01", "2025-02-15"] and r["crowns"] == 1


def test_a_date_added_later_gives_the_same_as_all_the_dates_at_once(tmp_path):
    f = _series(tmp_path)
    before = vote(f[:3], str(tmp_path / "v3.gpkg"))
    vote(f, str(tmp_path / "v4.gpkg"))
    vote(f, str(tmp_path / "again.gpkg"))
    a, b = gpd.read_file(tmp_path / "v4.gpkg"), gpd.read_file(tmp_path / "again.gpkg")
    assert before["crowns"] == 2 and a.equals(b)


def test_no_crown_and_errors(tmp_path):
    f, out = _series(tmp_path), str(tmp_path / "v.gpkg")
    for bad, msg in ((f[:1], "at least 2 dates"), (f[:1] + [str(tmp_path / "x.gpkg")], "not found")):
        with pytest.raises((ValueError, FileNotFoundError), match=msg):
            vote(bad, out)
    for kw, msg in (({"min_dates": 5}, "min_dates"), ({"min_iou": 1}, "min_iou"), ({"n_last": 1}, "n_last")):
        with pytest.raises(ValueError, match=msg):
            vote(f, out, **kw)
    with pytest.raises(ValueError, match="one of the input"):
        vote(f, f[0])
    (tmp_path / "o").mkdir()
    with pytest.raises(ValueError, match="two files have the date"):
        vote([f[0], _date(tmp_path / "o", DATES[0], [(box(0, 0, 1, 1), .5)])], out)
    e = [_date(tmp_path / "o", d, []) for d in DATES[:2]]
    r = vote(e, out)
    assert r["crowns"] == 0 and "n_dates" in gpd.read_file(out)


def test_without_overlap():
    big, small, inside = box(0, 0, 10, 10), box(9, 0, 15, 6), box(1, 1, 3, 3)
    kept, g = without_overlap([small, inside, big], [1, 1, 3])
    assert kept == [2, 0] and g[1].area == 30 and g[0].intersection(g[1]).area == 0
