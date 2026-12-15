"""
Command line of canobsia, used by the R package canobsIA (Python always runs in a separate process, never inside R).

    python -m canobsia info                       versions of Python, canobsia, torch, CUDA, timm, rasterio (JSON)
    python -m canobsia selftest                   feature maps of a small synthetic mosaic (CPU, no download)
    python -m canobsia features IN [IN ...] -o OUT_DIR [--mode v2|legacy] [--device auto|cuda|cpu] [...]
                                                  feature maps of orthomosaics (files or folders)
    python -m canobsia crop MOSAIC [-o OUT] [--size 5000] [--x X --y Y]
                                                  square crop of a mosaic, to test on a small area
    python -m canobsia openmp                     which library loads which OpenMP runtime (diagnosis of OMP Error #15)
    python -m canobsia bench MOSAIC -o OUT_DIR [--size 5000]
                                                  test bench: speed + checks of the legacy mode, written report
    python -m canobsia call MODULE FUNCTION ARGS.json RESULT.json
                                                  calls canobsia.MODULE.FUNCTION(**ARGS) and writes its result

The protocol "call" is the one of canobspy (canobsR): R writes the arguments in a JSON file and reads the result
in another one, so that R (terra, sf) and Python (GDAL, PROJ, CUDA) never share a process.
"""
import argparse
import importlib
import json
import platform
import sys
import traceback


def _origin():
    """Folder of the canobsia actually imported (it must be the one of the installed R package canobsIA)."""
    import os
    import canobsia
    return os.path.dirname(os.path.abspath(canobsia.__file__)).replace("\\", "/")


def _versions():
    import canobsia
    out = {"python": platform.python_version(), "canobsia": canobsia.__version__,
           "canobsia_path": _origin(), "executable": sys.executable.replace("\\", "/")}
    for name, mod in (("numpy", "numpy"), ("pillow", "PIL.Image"), ("torch", "torch"), ("torchvision", "torchvision"),
                      ("timm", "timm"), ("torchgeo", "torchgeo"), ("rasterio", "rasterio"), ("geopandas", "geopandas")):
        try:
            m = importlib.import_module(mod)
            out[name] = getattr(m, "__version__", None) or getattr(importlib.import_module(mod.split(".")[0]),
                                                                   "__version__", "?")
        except Exception as e:  # noqa: BLE001 - reported, not raised
            out[name] = None
            out[name + "_error"] = f"{type(e).__name__}: {e}"
    try:
        from canobsia.device import describe
        out.update(describe())
    except Exception as e:  # noqa: BLE001
        out["device_error"] = f"{type(e).__name__}: {e}"
    return out


def _features_cli(argv):
    p = argparse.ArgumentParser(prog="python -m canobsia features",
                                description="Feature maps (DINOv2 tokens) of canobs orthomosaics.")
    p.add_argument("inputs", nargs="+", help="orthomosaics (.tif) or folders of orthomosaics")
    p.add_argument("-o", "--out-dir", required=True)
    p.add_argument("--mode", default="v2", choices=["v2", "legacy"])
    p.add_argument("--backbone", default="dinov2_vits14")
    p.add_argument("--weights", default=None, help="local weights file (offline use)")
    p.add_argument("--device", default="auto")
    p.add_argument("--stride", type=int, default=None, help="pixels between tiles (v2: 126, legacy: 130)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--dtype", default="int16", choices=["int16", "float32"], help="v2 only")
    p.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"],
                   help="v2 only; auto = fp16 on CUDA GPU, fp32 otherwise")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    from canobsia import features
    res = features.run(a.inputs, a.out_dir, mode=a.mode, backbone=a.backbone, weights=a.weights, device=a.device,
                       stride=a.stride, batch_size=a.batch_size, num_workers=a.num_workers, dtype=a.dtype,
                       overwrite=a.overwrite, precision=a.precision)
    print(json.dumps(res, indent=1))
    return 0


def _crop_cli(argv):
    p = argparse.ArgumentParser(prog="python -m canobsia crop", description="Square crop of an orthomosaic.")
    p.add_argument("mosaic")
    p.add_argument("-o", "--out-file", default=None)
    p.add_argument("--size", type=int, default=5000, help="side of the crop, in pixels")
    p.add_argument("--x", type=float, default=None, help="centre (CRS of the mosaic); default: centre of the mosaic")
    p.add_argument("--y", type=float, default=None)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    from canobsia import mosaics
    print(json.dumps(mosaics.crop(a.mosaic, a.out_file, size=a.size, x=a.x, y=a.y, overwrite=a.overwrite)))
    return 0


def _trust_system_certificates():
    """
    HTTPS through the certificate store of the system (truststore), unless a bundle is given (SSL_CERT_FILE):
    on the networks that inspect HTTPS, the downloads of the weights (Hugging Face) then work as in the browser.
    """
    import os
    if os.environ.get("SSL_CERT_FILE"):
        return
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:  # noqa: BLE001 - optional (truststore absent): default certificates of Python
        pass


def _preload_native_libraries():
    """
    Loads Pillow and rasterio before torch. On Windows, a DLL is loaded once per process under its name: if torch is
    imported first, the libraries it ships (e.g. zlib, libjpeg) are already loaded when Pillow of conda-forge asks
    for its own, and the import of PIL fails with "DLL load failed while importing _imaging" (seen on Windows with
    torch 2.11 cu128). In this order, both work.
    """
    for mod in ("PIL.Image", "rasterio"):
        try:
            importlib.import_module(mod)
        except Exception:  # noqa: BLE001 - reported later by the code that needs it (info, selftest)
            pass


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    _preload_native_libraries()
    _trust_system_certificates()
    cmd = argv[0] if argv else "info"
    if cmd == "info":
        print(json.dumps(_versions()))
        return 0
    if cmd == "selftest":
        from canobsia import selftest
        res = selftest.run()
        print(json.dumps(res))
        return 0 if res["ok"] else 1
    if cmd == "features":
        return _features_cli(argv[1:])
    if cmd == "openmp":
        from canobsia import openmp
        res = openmp.report()
        print(json.dumps(res))
        return 0
    if cmd == "bench":
        p = argparse.ArgumentParser(prog="python -m canobsia bench")
        p.add_argument("mosaic")
        p.add_argument("-o", "--out-dir", required=True)
        p.add_argument("--size", type=int, default=5000)
        p.add_argument("--device", default="auto")
        p.add_argument("--weights", default=None)
        a = p.parse_args(argv[1:])
        from canobsia import bench
        print(json.dumps(bench.run(a.mosaic, a.out_dir, size=a.size, device=a.device, weights=a.weights)))
        return 0
    if cmd == "crop":
        return _crop_cli(argv[1:])
    if cmd == "call" and len(argv) == 5:
        module, function, args_file, result_file = argv[1:]
        with open(args_file, encoding="utf-8") as f:
            kwargs = json.load(f)
        try:
            fun = getattr(importlib.import_module(f"canobsia.{module}"), function)
            res = fun(**kwargs)
            out = {"ok": True, "result": res, "origin": _origin()}
        except BaseException as e:  # noqa: BLE001 - the error is sent back to R
            if not isinstance(e, (ValueError, FileNotFoundError)):    # errors of use: the message is enough
                traceback.print_exc()
            out = {"ok": False, "error": f"{type(e).__name__}: {e}", "origin": _origin()}
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(out, f, default=str)
        return 0 if out["ok"] else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
