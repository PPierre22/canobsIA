"""
Delineation of tree crowns with CanopyRS (https://github.com/hugobaudchon/CanopyRS, Apache 2.0): boxes of the DINO
detector (detrex, Swin-L), then outlines of SAM 2, in the Python environment of canobsIA.

CanopyRS is not a dependency of canobsia. install() puts its code, the few packages that it needs in addition
and its weights in a folder of their own; nothing is added to the conda environment. The code of CanopyRS is used as
published: what does not work on Windows (compiled operation of detrex, worker processes) is replaced when it is
loaded, by _load(). This also avoids any compilation on Linux.
"""
import contextlib
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import io
import json
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import types
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VERSION = 1                                     # changes when install() must be run again
_GITHUB = "https://codeload.github.com/{}/zip/{}"
# code: name -> (URL, folder in src/, folders kept, None: all)
SOURCES = {
    "CanopyRS": (_GITHUB.format("hugobaudchon/CanopyRS", "86cf19ef3b5d8103e0d9d1c7cb03e9419b0abdea"),
                 "canopyrs", ("canopyrs", "LICENSE")),
    "detrex": (_GITHUB.format("hugobaudchon/detrex", "32774bb398f9ff3d65a36795ab41133c7d50166c"),
               "detrex", ("detrex", "projects", "configs", "LICENSE")),
    "detectron2": (_GITHUB.format("facebookresearch/detectron2", "70f454304e1a38378200459dd2dbca0f0f4a5ab4"),
                   "detectron2", ("detectron2", "projects", "configs", "LICENSE")),
    "geodataset": (_GITHUB.format("hugobaudchon/geodataset", "refs/tags/v0.6.5"), "geodataset", ("geodataset", "LICENSE")),
}
# pure Python packages published without wheel: archive of PyPI (URL, SHA-256, folders kept)
_PYPI = "https://files.pythonhosted.org/packages/"
ARCHIVES = {
    "fvcore": (_PYPI + "a5/93/d056a9c4efc6c79ba7b5159cc66bb436db93d2cc46dca18ed65c59cc8e4e/fvcore-0.1.5.post20221221.tar.gz",
               "f2fb0bb90572ae651c11c78e20493ed19b2240550a7e4bbb2d6de87bdd037860", ("fvcore",)),
    "iopath": (_PYPI + "72/73/b3d451dfc523756cf177d3ebb0af76dc7751b341c60e2a21871be400ae29/iopath-0.1.10.tar.gz",
               "3311c16a4d9137223e20f141655759933e1eda24f8bff166af834af3c645ef01", ("iopath",)),
    "sam2": (_PYPI + "88/22/9cf1ceea4b7bdec8fb0e70e7141ead5a3417ee06b97bee7f20df244adbb5/sam2-0.4.1.tar.gz",
             "13de5921730c5af784ac6e18f13bd114f7d71d9cceb0e7cc79786a96b0d0843b", ("sam2", "sam2_configs")),
}
# wheels missing in the environment of canobsIA; --no-deps: never a second torch, numpy, etc.
WHEELS = ("yacs==0.1.8", "termcolor==3.4.0", "tabulate==0.10.0", "portalocker==4.5.0", "pycocotools==2.0.11",
          "opencv-python-headless==5.1.0.95", "xmltodict==1.1.1", "psutil==7.2.2", "pydantic==2.14.4",
          "pydantic-core==2.50.5", "annotated-types==0.9.0", "typing-inspection==0.4.5")
WHEELS_WINDOWS = ("pywin32==312",)              # needed by portalocker
_HF = "https://huggingface.co/"
WEIGHTS = {
    "dino_swinL_multi_NQOS.pth": (
        _HF + "CanopyRS/dino-swin-l-384-multi-NQOS/resolve/b7fba7c6ccc150a26c4a0fbb8d7575939601b664/model_best.pth",
        2622868490, "84e8a6883f6fd7c68a0eec7fc5bd4f26810d860fa620858ad3b8d0e8d8c2a73f"),
    "sam2_hiera_large.pt": (
        _HF + "facebook/sam2-hiera-large/resolve/e6a8e8809b8f1bfa2238b6d080f3d05cc76bd251/sam2_hiera_large.pt",
        897952466, "7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b"),
}
# imported by CanopyRS, never used for a prediction (training, point clouds, online logs)
_UNUSED = {"wandb", "albumentations", "skimage", "laspy", "open3d", "pygbif", "largestinteriorrectangle",
           "fairscale", "tkinter"}
_MIN_GPU_GB = 6.5                               # 6.3 GB measured on an 8 GB laptop GPU


# ---- installation -----------------------------------------------------------------------------------------------
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _fetch(url, dest, size=None, sha256=None, tries=5):
    """Downloads url to dest, resuming an interrupted download; dest only exists once complete and checked."""
    import urllib.error
    import urllib.request
    part = str(dest) + ".part"
    for k in range(tries):
        have = os.path.getsize(part) if size and os.path.exists(part) else 0
        if size and have > size:
            os.remove(part)
            have = 0
        try:
            if not size or have < size:
                req = urllib.request.Request(url, headers={"User-Agent": "canobsia"})
                if have:
                    req.add_header("Range", f"bytes={have}-")
                with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                    shown = time.time()
                    while b := r.read(1 << 20):
                        f.write(b)
                        if size and time.time() - shown > 30:
                            shown = time.time()
                            print(f"  {f.tell() / 1e9:.1f} / {size / 1e9:.1f} GB", flush=True)
            if size and os.path.getsize(part) < size:
                raise OSError("connection closed before the end")
            break
        except (OSError, urllib.error.URLError) as e:
            if k == tries - 1:
                raise RuntimeError(f"download failed: {url}: {e}. Run the installation again: it resumes.") from e
            time.sleep(3 * (k + 1))
    if sha256 and _sha256(part) != sha256:
        os.remove(part)
        raise RuntimeError(f"unexpected content (SHA-256) of {url}: run the installation again.")
    os.replace(part, dest)


def _extract(archive, dest, keep):
    """Extracts the folders `keep` of the single top folder of a .zip or .tar.gz into dest."""
    tmp = Path(str(dest) + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    if str(archive).endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp, [n for n in z.namelist() if n.split("/")[1:2] and n.split("/")[1] in keep])
    else:
        with tarfile.open(archive) as t:
            t.extractall(tmp, [m for m in t.getmembers() if m.name.split("/")[1:2] and m.name.split("/")[1] in keep],
                         filter="data")
    top = next(tmp.iterdir())
    dest.mkdir(parents=True, exist_ok=True)
    for d in top.iterdir():
        target = dest / d.name
        if target.is_dir():
            shutil.rmtree(target)
        shutil.move(str(d), str(target))
    shutil.rmtree(tmp)


def _state(root):
    try:
        return json.loads((Path(root) / "install.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def install(dir, weights_from=None):  # noqa: A002 - name of the argument of the R function
    """Code, additional packages and weights of CanopyRS in `dir`. What is already there is not downloaded again."""
    root = Path(dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    others = [p.name for p in root.iterdir()]
    if others and not (root / "install.json").exists() and not (root / ".canopyrs").exists():
        raise ValueError(f"{root} is not empty and is not an installation of CanopyRS: give another folder.")
    (root / ".canopyrs").touch()
    weights = root / "weights"
    weights.mkdir(exist_ok=True)
    missing = [n for n in WEIGHTS if not (weights / n).exists()]
    need = sum(WEIGHTS[n][1] for n in missing) + 1e9
    if shutil.disk_usage(root).free < need:
        raise RuntimeError(f"{need / 1e9:.1f} GB needed in {root}, {shutil.disk_usage(root).free / 1e9:.1f} GB free.")

    if _state(root).get("version") != VERSION:
        dl = root / "download"
        dl.mkdir(exist_ok=True)
        print("[1/3] code of CanopyRS, detrex, detectron2, geodataset", flush=True)
        for name, (url, folder, keep) in SOURCES.items():
            _fetch(url, dl / f"{name}.zip")
            _extract(dl / f"{name}.zip", root / "src" / folder, keep)
        # done by the setup.py of detrex and detectron2
        for pkg, sub in (("detrex", "config"), ("detectron2", "model_zoo")):
            src = root / "src" / pkg
            shutil.copytree(src / "configs", src / pkg / sub / "configs", dirs_exist_ok=True)
        print("[2/3] additional packages, in a folder of their own", flush=True)
        deps = root / "deps"
        shutil.rmtree(deps, ignore_errors=True)
        wheels = WHEELS + (WHEELS_WINDOWS if os.name == "nt" else ())
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-deps",
                            "--only-binary", ":all:", "--target", str(deps), *wheels], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode:
            raise RuntimeError("pip could not install the additional packages:\n" + r.stderr[-1500:])
        for name, (url, sha, keep) in ARCHIVES.items():
            _fetch(url, dl / f"{name}.tar.gz", sha256=sha)
            _extract(dl / f"{name}.tar.gz", deps, keep)
        shutil.rmtree(dl)
        (root / "install.json").write_text(json.dumps({"version": VERSION}), encoding="utf-8")
    else:
        print("[1/3] [2/3] code and packages already there", flush=True)

    print("[3/3] weights of DINO and SAM 2 (3.5 GB)", flush=True)
    for n in missing:
        url, size, sha = WEIGHTS[n]
        local = Path(weights_from) / n if weights_from else None
        if local is not None and local.exists():
            print(f"  {n}: copied from {local.parent}", flush=True)
            shutil.copyfile(local, str(weights / n) + ".part")
        else:
            print(f"  {n}: {size / 1e9:.1f} GB", flush=True)
        _fetch(url, weights / n, size=size, sha256=sha)
    return status(str(root))


def status(dir):  # noqa: A002
    root = Path(dir)
    missing = [n for n, (_, size, _) in WEIGHTS.items()
               if not (root / "weights" / n).exists() or (root / "weights" / n).stat().st_size != size]
    code = _state(root).get("version") == VERSION
    return {"dir": str(root).replace("\\", "/"), "code": code, "missing_weights": missing, "ready": code and not missing}


# ---- loading of CanopyRS ----------------------------------------------------------------------------------------
class _StubMeta(type):
    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return cls

    def __call__(cls, *a, **k):
        raise ImportError("module not installed: not needed for a prediction")


class _Stub(metaclass=_StubMeta):
    pass


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Empty modules in place of the packages of _UNUSED that are not installed."""

    def find_spec(self, name, path=None, target=None):
        return importlib.machinery.ModuleSpec(name, self, is_package=True) if name.split(".")[0] in _UNUSED else None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        def attribute(name):
            if name.startswith("__"):
                raise AttributeError(name)
            return _Stub
        module.__getattr__ = attribute


def deformable_attention(value, spatial_shapes, sampling_locations, attention_weights, block=40000):
    """
    Multi-scale deformable attention, in place of the compiled operation of detrex: same result, summed level by
    level and by blocks of queries to use less memory.
    """
    import torch.nn.functional as F
    bs, _, heads, dim = value.shape
    n = sampling_locations.shape[1]
    sizes = [(int(h), int(w)) for h, w in spatial_shapes]
    out = value.new_zeros(bs * heads, dim, n)
    for lvl, (v, (h, w)) in enumerate(zip(value.split([h * w for h, w in sizes], dim=1), sizes)):
        v = v.flatten(2).transpose(1, 2).reshape(bs * heads, dim, h, w)
        for i in range(0, n, block):
            grid = (2 * sampling_locations[:, i:i + block, :, lvl] - 1).transpose(1, 2).flatten(0, 1)
            wgt = attention_weights[:, i:i + block, :, lvl].transpose(1, 2).flatten(0, 1).unsqueeze(1)
            s = F.grid_sample(v, grid.to(v.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)
            out[:, :, i:i + block] += (s * wgt).sum(-1)
    return out.view(bs, heads * dim, n).transpose(1, 2).contiguous()


def _ffn_by_blocks(self, x, identity=None, block=40000):
    """forward() of detrex.layers.FFN by blocks of positions: same result, lower peak of memory."""
    import torch
    d = max(range(x.dim() - 1), key=lambda i: x.shape[i])
    out = torch.cat([self.layers(b) for b in x.split(block, d)], d)
    return out + (x if identity is None else identity) if self.add_identity else out


# CanopyRS turns the masks into polygons in worker processes; here, in threads (starting Python again for each worker
# is slow on Windows, and would load CanopyRS without the replacements of this file)
class _Queue(queue.Queue):
    def __init__(self):
        super().__init__(maxsize=16)            # bounds the memory of the waiting masks

    def close(self):
        pass


class _Value:
    def __init__(self, _type, value):
        self.value, self._lock = value, threading.Lock()

    def get_lock(self):
        return self._lock


def _threads(errors):
    """Replacement of multiprocessing. An error of a worker is kept, and its queue emptied so that nothing waits."""
    def process(target, args):
        def work():
            try:
                target(*args)
            except BaseException as e:  # noqa: BLE001 - raised again in the main thread
                errors.append(e)
                args[0].task_done()
                while args[0].get() is not None:
                    args[0].task_done()
        return threading.Thread(target=work, daemon=True)
    return types.SimpleNamespace(JoinableQueue=_Queue, Value=_Value, Lock=threading.Lock, Process=process,
                                 Manager=lambda: types.SimpleNamespace(dict=dict))


def _load(root):
    """Makes CanopyRS importable from its folder and replaces what needs compilation or worker processes."""
    root = Path(root)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("GEODATASET_MAX_IN_MEM_GB", "3")    # above: temporary file on disk
    if any(isinstance(f, _StubFinder) for f in sys.meta_path):
        return
    # last in the path: the packages of the environment come first
    sys.path += [str(p) for p in (root / "deps", *(root / "src" / s[1] for s in SOURCES.values()))]
    sys.meta_path.append(_StubFinder())
    warnings.filterwarnings("ignore")
    for pkg in ("detectron2", "detrex"):
        m = types.ModuleType(pkg + "._C")
        if pkg == "detrex":
            m.ms_deform_attn_forward = lambda v, s, _start, loc, w, _step: deformable_attention(v, s, loc, w)
        sys.modules[pkg + "._C"] = m
        importlib.import_module(pkg)._C = m
    import detrex.layers.mlp as mlp
    import detrex.layers.multi_scale_deform_attn as msda
    msda.multi_scale_deformable_attn_pytorch = deformable_attention
    mlp.FFN.forward = _ffn_by_blocks

    messages = io.StringIO()                    # models of CanopyRS that are not used here cannot all be imported
    with contextlib.redirect_stdout(messages):
        from canopyrs.engine.models import DETECTOR_REGISTRY, SEGMENTER_REGISTRY
    if "dino_detrex" not in DETECTOR_REGISTRY or "sam2" not in SEGMENTER_REGISTRY:
        raise ImportError("CanopyRS could not be loaded:\n" + messages.getvalue())

    import torch
    from torch.utils.data import DataLoader
    import canopyrs.engine.models.detector.detector_base as det_base
    import canopyrs.engine.models.detector.detectron2_infer as det
    import canopyrs.engine.models.segmenter.sam2 as sam2_seg
    import canopyrs.engine.models.segmenter.segmenter_base as seg_base
    import canopyrs.engine.pipeline as pipeline
    from sam2.build_sam import build_sam2

    det_base.DataLoader = seg_base.DataLoader = \
        lambda *a, num_workers=0, persistent_workers=False, **k: DataLoader(*a, num_workers=0, **k)
    pipeline.ProcessPoolExecutor = ThreadPoolExecutor
    infer = seg_base.SegmenterWrapperBase._infer_on_dataset

    def infer_checked(self, *a, **k):
        errors = []
        seg_base.multiprocessing = _threads(errors)
        out = infer(self, *a, **k)
        if errors:
            raise errors[0]
        return out
    seg_base.SegmenterWrapperBase._infer_on_dataset = infer_checked

    read_cfg = det.get_base_detrex_model_cfg

    def cfg_on_device(config):
        cfg = read_cfg(config)
        if not torch.cuda.is_available():
            cfg.model.device = "cpu"            # "cuda" is written in the configuration of DINO
        return cfg
    det.get_base_detrex_model_cfg = cfg_on_device

    class Predictor(sam2_seg.SAM2ImagePredictor):
        @classmethod
        def from_pretrained(cls, name, **k):
            return cls(build_sam2("sam2_hiera_l.yaml", str(root / "weights" / "sam2_hiera_large.pt"),
                                  device="cuda" if torch.cuda.is_available() else "cpu"), **k)
    sam2_seg.SAM2ImagePredictor = Predictor


# ---- prediction -------------------------------------------------------------------------------------------------
def _pipeline_config(score):
    """Tiles of 80 m (1777 px of 4.5 cm) overlapping by half, boxes above `score`, SAM 2 large, removal of duplicates."""
    return f"""components_configs:
  - tilerizer: {{tile_type: tile, tile_size: 1777, tile_overlap: 0.5, ground_resolution: 0.045, coco_n_workers: 2}}
  - detector: detectors/dino_swinL_multi_NQOS.yaml
  - aggregator:
      nms_algorithm: iou
      score_threshold: {float(score)}
      nms_threshold: 0.7
      edge_band_buffer_percentage: 0.05
      scores_weights: {{detector_score: 1.0}}
  - segmenter: {{model: sam2, architecture: l, image_batch_size: 1, box_batch_size: 20, pp_n_workers: 2, pp_down_scale_masks_px: 512, pp_simplify_tolerance: 0.0, pp_remove_rings: true, pp_remove_small_geoms: 50}}
  - aggregator:
      nms_algorithm: ioa-disambiguate
      score_threshold: 0.05
      nms_threshold: 0.3
      edge_band_buffer_percentage: 0.03
      scores_weights: {{detector_score: 0.5, segmenter_score: 0.5}}
      scores_weighting_method: weighted_geometric_mean
"""


def _run_one(mosaic, work, root, score):
    from canopyrs.engine.config_parsers import InferIOConfig, PipelineConfig
    from canopyrs.engine.pipeline import Pipeline
    yaml = work / "config.yaml"
    yaml.write_text(_pipeline_config(score), encoding="utf-8")
    config = PipelineConfig.from_yaml(str(yaml))
    for name, c in config.components_configs:
        if name == "detector":
            c.checkpoint_path = str(root / "weights" / "dino_swinL_multi_NQOS.pth")
    here = os.getcwd()
    os.chdir(work)                              # geodataset writes its temporary files in the current folder
    try:
        return Pipeline.from_config(InferIOConfig(input_imagery=str(mosaic), output_folder=str(work)), config)().infer_gdf
    finally:
        os.chdir(here)


def _write(gdf, mosaic, out):
    """One row per crown, the best scores first; written under a temporary name so that `out` is always complete."""
    import geopandas as gpd
    import rasterio
    cols = {"detector_score": "score_detector", "segmenter_score": "score_segmenter", "aggregator_score": "score"}
    if gdf is None or not len(gdf) or "aggregator_score" not in gdf:
        with rasterio.open(mosaic) as src:
            res = gpd.GeoDataFrame({c: [] for c in ("crown_id", *cols.values(), "area_m2")}, geometry=[], crs=src.crs)
    else:
        res = gdf[[*cols, "geometry"]].rename(columns=cols).sort_values("score", ascending=False).reset_index(drop=True)
        res.insert(0, "crown_id", range(1, len(res) + 1))
        res.insert(4, "area_m2", res.geometry.area.round(2))
    tmp = out.with_name(out.stem + "_tmp.gpkg")
    res.to_file(tmp, driver="GPKG", layer="crowns")
    os.replace(tmp, out)
    return len(res)


def crowns(mosaics, out_dir, dir, score=0.3, device="auto", keep_work=False, overwrite=False):  # noqa: A002
    """Crowns of each mosaic, in out_dir/<mosaic>_crowns.gpkg. A file already there is kept unless overwrite."""
    st = status(dir)
    if not st["ready"]:
        raise ValueError(f"CanopyRS is not installed in {st['dir']} (or not completely): run cia_canopyrs_setup().")
    if not 0 < float(score) < 1:
        raise ValueError("score must be between 0 and 1.")
    mosaics = [Path(m).resolve() for m in ([mosaics] if isinstance(mosaics, str) else mosaics)]
    stems = [m.stem for m in mosaics]
    if len(set(stems)) < len(stems):
        raise ValueError("two mosaics have the same file name: their outputs would overwrite each other.")
    for m in mosaics:
        if not m.is_file():
            raise FileNotFoundError(f"mosaic not found: {m}")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = [out_dir / f"{s}_crowns.gpkg" for s in stems]
    todo = [overwrite or not o.exists() for o in outs]
    if any(todo):
        if device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"         # before torch starts CUDA
        import torch
        from canobsia.device import resolve
        device = resolve(device)
        if device == "cuda":
            free = torch.cuda.mem_get_info()[0] / 1024 ** 3
            if free < _MIN_GPU_GB:
                raise ValueError(f"CanopyRS needs about {_MIN_GPU_GB} GB of free GPU memory, {free:.1f} GB are free: close "
                                 "the other programs that use the GPU, or use device = 'cpu' (very slow).")
        else:
            print("no CUDA GPU used: more than one minute per tile of 40 m, and about 10 GB of memory", flush=True)
        _load(Path(dir).resolve())
    rows = []
    for m, out, do in zip(mosaics, outs, todo):
        row = {"mosaic": str(m).replace("\\", "/"), "output": str(out).replace("\\", "/"), "status": "already done",
               "crowns": None, "minutes": None}
        rows.append(row)
        if not do:
            continue
        print(f"== {m.name}", flush=True)
        t0, work = time.time(), out_dir / "_work" / m.stem
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        try:
            row["crowns"] = _write(_run_one(m, work, Path(dir).resolve(), score), m, out)
            row["status"] = "ok"
        except Exception as e:  # noqa: BLE001 - the other mosaics are still computed
            import traceback
            traceback.print_exc()
            row["status"] = f"error: {type(e).__name__}: {e}"
        row["minutes"] = round((time.time() - t0) / 60, 1)
        if not keep_work:
            shutil.rmtree(work, ignore_errors=True)
            with contextlib.suppress(OSError):
                work.parent.rmdir()
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"   {row['status']}, {row['crowns']} crowns, {row['minutes']} min", flush=True)
    return rows
