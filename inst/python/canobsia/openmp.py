"""
OpenMP runtimes loaded in the process, and which library brings each one.

On Windows, the torch wheels of pip ship the Intel runtime (libiomp5md.dll) while some conda-forge packages use the
LLVM one (libomp.dll). When both are initialised in the same process, the Intel runtime stops it with
"OMP: Error #15 ... libiomp5md.dll already initialized". report() imports the libraries one by one, runs a small
parallel computation with each, and lists the runtimes that appear at each step.
"""
import os
import re
import sys

def loaded():
    """Paths of the OpenMP runtimes (libomp, libiomp5md, vcomp, libgomp) loaded in this process."""
    paths = []
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        psapi, k32 = ctypes.WinDLL("psapi"), ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        hproc = k32.GetCurrentProcess()
        arr = (wintypes.HMODULE * 4096)()
        needed = wintypes.DWORD()
        psapi.EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                             ctypes.POINTER(wintypes.DWORD)]
        psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
        if psapi.EnumProcessModules(hproc, ctypes.byref(arr), ctypes.sizeof(arr), ctypes.byref(needed)):
            buf = ctypes.create_unicode_buffer(1024)
            for i in range(needed.value // ctypes.sizeof(wintypes.HMODULE)):
                if psapi.GetModuleFileNameExW(hproc, arr[i], buf, 1024):
                    paths.append(buf.value)
    else:
        try:
            with open("/proc/self/maps") as f:
                paths = list({line.split()[-1] for line in f if "/" in line})
        except OSError:
            pass
    out = []
    for p in paths:
        name = os.path.basename(p).lower()
        if re.match(r"(libiomp|libomp|libgomp|vcomp|omp)", name) and (name.endswith(".dll") or ".so" in name):
            out.append(p.replace("\\", "/"))
    return sorted(set(out))


def _steps():
    def numpy_():
        import numpy as np
        a = np.random.default_rng(0).random((600, 600))
        (a @ a).sum()

    def pillow():
        import PIL.Image  # noqa: F401

    def rasterio_():
        import tempfile

        import numpy as np
        import rasterio
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.tif")
            with rasterio.open(p, "w", driver="GTiff", width=512, height=512, count=3, dtype="uint8",
                               compress="lzw") as f:
                f.write(np.zeros((3, 512, 512), np.uint8))
            with rasterio.open(p) as f:
                f.read()

    def torch_():
        import torch
        a = torch.rand(600, 600)
        (a @ a).sum().item()

    def timm_():
        import timm  # noqa: F401
        import torchvision  # noqa: F401

    def sklearn_():
        import numpy as np
        from sklearn.decomposition import PCA
        PCA(3).fit(np.random.default_rng(0).random((500, 20)))

    def geopandas_():
        import geopandas  # noqa: F401

    def torchgeo_():
        import torchgeo.datasets  # noqa: F401
        import torchgeo.samplers  # noqa: F401

    return [("numpy", numpy_), ("Pillow", pillow), ("rasterio (GDAL)", rasterio_), ("torch", torch_),
            ("timm + torchvision", timm_), ("scikit-learn", sklearn_), ("geopandas", geopandas_),
            ("torchgeo", torchgeo_)]


def report():
    """[{step, new_runtimes, error}], printed as it goes (the last line printed shows where a crash happened)."""
    seen, out = set(loaded()), []
    print(f"[canobsia openmp] at start: {sorted(seen) or 'none'}  KMP_DUPLICATE_LIB_OK="
          f"{os.environ.get('KMP_DUPLICATE_LIB_OK', '')}", flush=True)
    for name, fun in _steps():
        print(f"[canobsia openmp] {name} ...", flush=True)
        err = None
        try:
            fun()
        except Exception as e:  # noqa: BLE001 - reported
            err = f"{type(e).__name__}: {e}"
        now = set(loaded())
        new = sorted(now - seen)
        seen = now
        out.append({"step": name, "new_runtimes": new, "error": err})
        print(f"[canobsia openmp]   new OpenMP runtimes: {new or 'none'}" + (f"  (error: {err})" if err else ""),
              flush=True)
    return {"steps": out, "runtimes": sorted(seen), "conflict": conflict(seen)}


def conflict(paths=None):
    """True if the Intel runtime (libiomp5md) and the LLVM one (libomp) are both loaded: the case of OMP Error #15."""
    names = {os.path.basename(p).lower() for p in (loaded() if paths is None else paths)}
    return any(n.startswith("libiomp") for n in names) and any(n.startswith("libomp") for n in names)
