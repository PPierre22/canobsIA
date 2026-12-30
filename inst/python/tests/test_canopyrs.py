"""CanopyRS: download, replacements of the compiled code, workers, outputs. Without CanopyRS, weights nor GPU."""
import functools
import hashlib
import http.server
import json
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
gpd = pytest.importorskip("geopandas")
from canobsia import canopyrs as C  # noqa: E402


def test_deformable_attention_equals_the_direct_sum():
    """Bilinear reading of every sampled point, one by one, with zeros outside the map."""
    g = torch.Generator().manual_seed(0)
    shapes, heads, dim, n, pts = [(6, 5), (3, 4)], 2, 3, 7, 4
    value = torch.rand(1, sum(h * w for h, w in shapes), heads, dim, generator=g, dtype=torch.float64)
    loc = torch.rand(1, n, heads, 2, pts, 2, generator=g, dtype=torch.float64) * 1.2 - 0.1
    wgt = torch.rand(1, n, heads, 2, pts, generator=g, dtype=torch.float64)
    ref, start = torch.zeros(n, heads, dim, dtype=torch.float64), 0
    for lv, (h, w) in enumerate(shapes):
        v = value[0, start:start + h * w].reshape(h, w, heads, dim)
        start += h * w
        for q in range(n):
            for k in range(heads):
                for p in range(pts):
                    x, y = float(loc[0, q, k, lv, p, 0]) * w - 0.5, float(loc[0, q, k, lv, p, 1]) * h - 0.5
                    for i in (int(np.floor(y)), int(np.floor(y)) + 1):
                        for j in (int(np.floor(x)), int(np.floor(x)) + 1):
                            if 0 <= i < h and 0 <= j < w:
                                ref[q, k] += wgt[0, q, k, lv, p] * (1 - abs(y - i)) * (1 - abs(x - j)) * v[i, j, k]
    for block in (40000, 3):
        out = C.deformable_attention(value, torch.tensor(shapes), loc, wgt, block=block)
        assert torch.allclose(out[0], ref.reshape(n, -1), atol=1e-12)


@pytest.mark.parametrize("identity", [False, True])
def test_ffn_by_blocks(identity):
    f = torch.nn.Module()
    f.layers, f.add_identity = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4)), identity
    x = torch.rand(1, 11, 4)
    assert torch.allclose(C._ffn_by_blocks(f, x, block=3), f.layers(x) + (x if identity else 0), atol=1e-6)


def test_error_of_a_worker_does_not_block_the_queue():
    errors = []
    mp = C._threads(errors)
    q = mp.JoinableQueue()

    def target(q):
        while (i := q.get()) is not None:
            if i == 1:
                raise ValueError("mask")
            q.task_done()
    t = mp.Process(target=target, args=(q,))
    t.start()
    for i in range(40):                         # more than the size of the queue
        q.put(i, timeout=10)
    q.join()
    q.put(None)
    t.join(10)
    assert not t.is_alive() and str(errors[0]) == "mask"


class _Range(http.server.SimpleHTTPRequestHandler):
    asked = []

    def do_GET(self):
        data = (Path(self.directory) / self.path.strip("/")).read_bytes()
        r = self.headers.get("Range")
        self.asked.append(r)
        start = int(r[6:-1]) if r else 0
        self.send_response(206 if r else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        self.wfile.write(data[start:])

    def log_message(self, *a):
        pass


def test_download_resumes_and_is_checked(tmp_path):
    data = bytes(range(256)) * 40
    (tmp_path / "f.bin").write_bytes(data)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Range, directory=str(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url, sha = f"http://127.0.0.1:{srv.server_port}/f.bin", hashlib.sha256(data).hexdigest()
    try:
        out = tmp_path / "out.bin"
        (tmp_path / "out.bin.part").write_bytes(data[:1000])
        C._fetch(url, out, size=len(data), sha256=sha)
        assert out.read_bytes() == data and _Range.asked[-1] == "bytes=1000-"
        with pytest.raises(RuntimeError, match="SHA-256"):
            C._fetch(url, tmp_path / "bad.bin", size=len(data), sha256="0" * 64)
        assert not (tmp_path / "bad.bin").exists()
    finally:
        srv.shutdown()


def test_extract_keeps_only_the_folders_asked(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for n in ("top-1/pkg/a.py", "top-1/docs/b.md", "top-1/setup.py"):
            z.writestr(n, "x")
    C._extract(tmp_path / "a.zip", tmp_path / "src", ("pkg",))
    assert [p.relative_to(tmp_path / "src").as_posix() for p in (tmp_path / "src").rglob("*") if p.is_file()] == ["pkg/a.py"]


def test_install_refuses_a_folder_with_other_files(tmp_path):
    (tmp_path / "thesis.txt").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        C.install(str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == ["thesis.txt"]


def _fake_install(root, monkeypatch):
    monkeypatch.setattr(C, "WEIGHTS", {"w.pt": ("", 1, "")})
    (root / "weights").mkdir(parents=True)
    (root / "weights" / "w.pt").write_bytes(b"x")
    (root / "install.json").write_text(json.dumps({"version": C.VERSION}))


def test_crowns_outputs_errors_and_restart(tmp_path, monkeypatch):
    from shapely.geometry import box
    root, out = tmp_path / "canopyrs", tmp_path / "out"
    ms = [tmp_path / f"{n}.tif" for n in ("a", "b")]
    for m in ms:
        m.write_bytes(b"")
    with pytest.raises(ValueError, match="cia_canopyrs_setup"):
        C.crowns([str(ms[0])], str(out), str(root))
    _fake_install(root, monkeypatch)
    done = []

    def run(m, work, root, score):
        done.append(m.stem)
        if m.stem == "b":
            raise RuntimeError("broken")
        return gpd.GeoDataFrame({"detector_score": [.4, .9], "segmenter_score": [.9, .9], "aggregator_score": [.6, .9]},
                                geometry=[box(0, 0, 2, 2), box(5, 5, 8, 8)], crs="EPSG:32632")
    monkeypatch.setattr(C, "_load", lambda root: None)
    monkeypatch.setattr(C, "_run_one", run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    r = C.crowns([str(m) for m in ms], str(out), str(root), device="cpu")
    assert r[0]["status"] == "ok" and r[0]["crowns"] == 2 and "broken" in r[1]["status"]
    g = gpd.read_file(r[0]["output"])
    assert list(g.crown_id) == [1, 2] and list(g.score) == [.9, .6] and list(g.area_m2) == [9, 4] and g.crs.to_epsg() == 32632
    assert sorted(p.name for p in out.iterdir()) == ["a_crowns.gpkg"]
    r = C.crowns([str(m) for m in ms], str(out), str(root), device="cpu")
    assert r[0]["status"] == "already done" and done == ["a", "b", "b"]
