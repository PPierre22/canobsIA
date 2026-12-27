"""
Feature maps, version 2 (corrected and memory-bounded).

Differences with the legacy mode (feature_maps_gen.py of DL_pheno):
  - true weighted mean of the overlapping tiles (Gaussian weights accumulated in float32);
  - tiles normalised as DINOv2 expects (0-1 then ImageNet mean / std);
  - each token is placed exactly on its 14 x 14 pixel cell (tile origins on a grid of multiples of 14 px);
  - nodata: pixels outside the mosaic (alpha band, nodata value, or RGB = 0) are set to the mean colour, tokens
    with less than half valid pixels get no weight, cells without any token are nodata;
  - values in physical units, identical scale for every mosaic (int16 with a scale factor, or float32);
  - the mosaic is read by strips and the output written by strips (rolling buffer): memory does not grow with the
    size of the mosaic.
"""
import numpy as np
import rasterio
from rasterio.windows import Window

from canobsia.tiling import gaussian_window, starts

INT16_SCALE = 1 / 500        # int16 values * scale = feature (range +-65.5, step 0.002)
INT16_NODATA = -32768


class Progress:
    """Progress in steps of 10 % (at most 10 lines), with elapsed and remaining time."""

    def __init__(self, step=10):
        import time
        self.t0, self.step, self.next, self._time = time.time(), step, step, time.time

    def __call__(self, done, total):
        pct = 100 * done / total
        if pct + 1e-9 < self.next and done < total:
            return
        while self.next <= pct:
            self.next += self.step
        el = self._time() - self.t0
        left = el / done * (total - done)
        fmt = lambda s: f"{int(s // 60)} min {int(s % 60):02d} s" if s >= 60 else f"{int(s)} s"  # noqa: E731
        print(f"[canobsia]   {pct:3.0f} %  ({fmt(el)}" + (f", about {fmt(left)} left)" if done < total else ")"),
              flush=True)


def _scaled(t, p):
    """Transform of a grid p times coarser, same origin."""
    return rasterio.Affine(t.a * p, t.b * p, t.c, t.d * p, t.e * p, t.f)


def _read_strip(src, y0, size, width_pad):
    """RGB uint8 (3, size, width_pad) and validity mask (size, width_pad) of rows [y0, y0+size), padded with 0."""
    h = max(0, min(size, src.height - y0))
    rgb = np.zeros((3, size, width_pad), dtype=np.uint8)
    valid = np.zeros((size, width_pad), dtype=bool)
    if h == 0:
        return rgb, valid
    win = Window(0, y0, src.width, h)
    data = src.read([1, 2, 3], window=win)
    if data.dtype != np.uint8:      # 16-bit or float mosaics: scaled to 0-255 by the max of their type / data
        mx = np.iinfo(data.dtype).max if np.issubdtype(data.dtype, np.integer) else max(float(np.nanmax(data)), 1.0)
        data = np.clip(np.nan_to_num(data) / mx * 255.0, 0, 255).astype(np.uint8)
    rgb[:, :h, :src.width] = data
    if src.count >= 4:
        v = src.read(4, window=win) > 0
    elif src.nodata is not None:
        v = ~np.all(src.read([1, 2, 3], window=win) == src.nodata, axis=0)
    else:
        v = np.any(data > 0, axis=0)
    valid[:h, :src.width] = v
    return rgb, valid


def quantize(f, valid):
    """float32 features -> int16 (scale INT16_SCALE, INT16_NODATA where not valid), and number of clipped values."""
    q = np.round(f / INT16_SCALE)
    n_clipped = int(np.sum((np.abs(q) > 32767) & valid))
    q = np.clip(q, -32767, 32767)
    q[..., ~valid] = INT16_NODATA
    return q.astype(np.int16), n_clipped


def open_input(src, resolution=None, resampling=None):
    """
    The mosaic as read by the model: itself, or resampled to `resolution` (m per pixel) with a WarpedVRT
    (on the fly, nothing written). Returns (dataset, description of the resampling or None).
    """
    if resolution is None:
        return src, None
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    r0 = abs(src.transform.a)
    if abs(r0 - resolution) / resolution < 1e-3:
        return src, None
    if resampling is None:          # coarser: mean of the pixels; finer: bilinear interpolation
        resampling = "average" if resolution > r0 else "bilinear"
    t = src.transform
    W = int(np.ceil(src.width * r0 / resolution))
    H = int(np.ceil(src.height * abs(t.e) / resolution))
    tr = rasterio.Affine(resolution, 0, t.c, 0, -resolution, t.f)
    vrt = WarpedVRT(src, crs=src.crs, transform=tr, width=W, height=H, resampling=Resampling[resampling])
    return vrt, {"from_m": r0, "to_m": resolution, "resampling": resampling}


def compute(mosaic, out_file, model, spec, device="cpu", stride=126, batch_size=16, dtype="int16",
            backbone_name="dinov2_vits14", min_valid=0.5, sigma_frac=0.5, precision="fp32", stats=None,
            verbose=True, resolution=None, resampling=None, sinks=(), shift=None):
    """
    Feature map of one mosaic, written to out_file (GeoTIFF) and/or given strip by strip to `sinks`.
    Returns out_file.

    precision: "fp32", or "fp16" / "bf16" (autocast on GPU: faster on tensor cores, features slightly different).
    resolution: pixel size (m) at which the model sees the mosaic (resampled on the fly), None = native.
    sinks: objects with start(grid) / rows(r0, feats float32 (D, n, Wc), valid bool (n, Wc)) / close(), and
        optionally rgb(r0, mean colour (3, n, Wc), fraction of valid pixels (n, Wc)); e.g. the extraction of the
        cells of tree crowns (canobsia.extract), which avoids writing the feature map.
    stats: optional dict, filled with the times of reading, model and blending (seconds), tiles and peak GPU memory.
    shift: optional (dx, dy) in pixels of the grid seen by the model: the mosaic is read from an origin moved by dx
        pixels to the right and dy pixels down (used for grids finer than the patch, canobsia.pheno.maps).
    """
    import time
    import torch

    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError("precision must be 'fp32', 'fp16' or 'bf16'")
    dev_type = torch.device(device).type
    use_amp = precision != "fp32" and dev_type in ("cuda", "mps")
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    t_read = t_model = t_blend = 0.0
    n_tiles = 0
    if dev_type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def sync():
        if dev_type == "cuda":
            torch.cuda.synchronize()

    p, T, D = spec.patch_size, spec.tile_size, spec.embed_dim
    if T % p or stride % p:
        raise ValueError(f"tile size ({T}) and stride ({stride}) must be multiples of the patch size ({p})")
    if stride > T:
        raise ValueError(f"stride ({stride}) larger than the tiles ({T}): parts of the mosaic would be skipped")
    if dtype not in ("int16", "float32"):
        raise ValueError("dtype must be 'int16' or 'float32'")
    g = T // p                     # tokens per tile side
    gw = gaussian_window(g, sigma_frac)
    mean = torch.tensor(spec.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(spec.std, device=device).view(1, 3, 1, 1)
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    names = tuple(f"{backbone_name}_{i:03d}" for i in range(D))

    progress = Progress()
    with rasterio.open(mosaic) as src0:
        src, resampled = open_input(src0, resolution, resampling)
        src_res = src
        if shift and any(shift):
            from rasterio.vrt import WarpedVRT
            t_, (dx_, dy_) = src.transform, shift
            src = WarpedVRT(src, crs=src.crs, width=src.width - dx_, height=src.height - dy_,
                            transform=rasterio.Affine(t_.a, t_.b, t_.c + dx_ * t_.a, t_.d, t_.e, t_.f + dy_ * t_.e))
        if src.count < 3:
            raise ValueError(f"{mosaic}: {src.count} band(s), an RGB orthomosaic is expected")
        H, W = src.height, src.width
        Hc, Wc = -(-H // p), -(-W // p)
        ys, xs = starts(H, T, stride), starts(W, T, stride)
        width_pad = xs[-1] + T
        grid = {"crs": src.crs, "transform": _scaled(src.transform, p), "height": Hc, "width": Wc, "count": D,
                "names": names, "resampled": resampled}
        profile = {
            "driver": "GTiff", "width": Wc, "height": Hc, "count": D, "crs": src.crs,
            "transform": grid["transform"],
            "dtype": dtype, "nodata": INT16_NODATA if dtype == "int16" else np.nan,
            "tiled": True, "blockxsize": 256, "blockysize": 256, "compress": "deflate",
            "predictor": 2 if dtype == "int16" else 3, "interleave": "pixel", "BIGTIFF": "IF_SAFER",
        }
        sc = stride // p
        B = g + sc                             # rows kept in the rolling buffer
        acc = np.zeros((D, B, Wc), dtype=np.float32)
        wsum = np.zeros((B, Wc), dtype=np.float32)
        r0 = 0                                 # output row of acc[:, 0]
        n_clipped = 0
        for s_ in sinks:
            s_.start(grid)
        rgb_sinks = [s_ for s_ in sinks if hasattr(s_, "rgb")]

        dst = rasterio.open(out_file, "w", **profile) if out_file else None
        try:
            def flush(upto):
                nonlocal acc, wsum, r0, n_clipped
                n = min(upto, Hc) - r0
                if n <= 0:
                    return
                w = wsum[:n]
                valid = w > 0
                with np.errstate(invalid="ignore", divide="ignore"):
                    out = acc[:, :n] / w
                for s_ in sinks:
                    s_.rows(r0, out, valid)
                if dst is not None:
                    if dtype == "int16":
                        q, nc = quantize(out, valid)
                        n_clipped += nc
                        dst.write(q, window=Window(0, r0, Wc, n))
                    else:
                        out[:, ~valid] = np.nan
                        dst.write(out, window=Window(0, r0, Wc, n))
                acc = np.concatenate([acc[:, n:], np.zeros((D, n, Wc), np.float32)], axis=1)
                wsum = np.concatenate([wsum[n:], np.zeros((n, Wc), np.float32)], axis=0)
                r0 += n

            for iy, y0 in enumerate(ys):
                flush(y0 // p)
                t = time.perf_counter()
                rgb, valid = _read_strip(src, y0, T, width_pad)
                if rgb_sinks:              # colour of the cells first seen in this strip
                    ca = y0 // p
                    cb = min(Hc, ca + (sc if iy < len(ys) - 1 else g))
                    if cb > ca:
                        n_ = cb - ca
                        v_ = valid[:n_ * p, :Wc * p].reshape(n_, p, Wc, p)
                        cnt = v_.sum(axis=(1, 3)).astype(np.float32)
                        sums = np.stack([np.where(v_, rgb[k, :n_ * p, :Wc * p].reshape(n_, p, Wc, p), 0)
                                         .sum(axis=(1, 3), dtype=np.uint32) for k in range(3)]).astype(np.float32)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            means = sums / cnt
                        means = np.nan_to_num(means)
                        for s_ in rgb_sinks:
                            s_.rgb(ca, means, cnt / (p * p))
                tiles = [(x0, rgb[:, :, x0:x0 + T], valid[:, x0:x0 + T]) for x0 in xs]
                tiles = [t_ for t_ in tiles if t_[2].any()]
                t_read += time.perf_counter() - t
                n_tiles += len(tiles)
                for b in range(0, len(tiles), batch_size):
                    chunk = tiles[b:b + batch_size]
                    t = time.perf_counter()
                    x = torch.from_numpy(np.stack([t_[1] for t_ in chunk])).to(device).float().div_(255)
                    m = torch.from_numpy(np.stack([t_[2] for t_ in chunk])).to(device).unsqueeze(1)
                    x = ((x - mean) / std) * m          # invalid pixels -> 0 = mean colour
                    with torch.no_grad(), torch.autocast(dev_type, dtype=amp_dtype, enabled=use_amp):
                        tok = model.forward_features(x)[:, n_prefix:, :]
                    tok = tok.float().cpu().numpy().reshape(len(chunk), g, g, D)
                    sync()
                    t_model += time.perf_counter() - t
                    t = time.perf_counter()
                    for (x0, _, v), f in zip(chunk, tok):
                        frac = v.reshape(g, p, g, p).mean(axis=(1, 3))
                        w = gw * (frac >= min_valid)
                        cy, cx = y0 // p - r0, x0 // p
                        nx = min(g, Wc - cx)
                        ny = min(g, Hc - (y0 // p))
                        if nx <= 0 or ny <= 0:
                            continue
                        acc[:, cy:cy + ny, cx:cx + nx] += np.moveaxis(f[:ny, :nx], -1, 0) * w[:ny, :nx]
                        wsum[cy:cy + ny, cx:cx + nx] += w[:ny, :nx]
                    t_blend += time.perf_counter() - t
                if verbose:
                    progress(iy + 1, len(ys))
            flush(Hc)

            if dst is not None:
                if dtype == "int16":
                    dst.scales = [INT16_SCALE] * D
                    dst.offsets = [0.0] * D
                dst.descriptions = names
        finally:
            if dst is not None:
                dst.close()
            if src is not src_res:
                src.close()
            if src_res is not src0:
                src_res.close()
    for s_ in sinks:
        s_.close()
    if n_clipped:
        print(f"[canobsia]   warning: {n_clipped} values outside the int16 range were clipped "
              f"(use dtype='float32')", flush=True)
    if stats is not None:
        stats.update(read_s=round(t_read, 2), model_s=round(t_model, 2), blend_s=round(t_blend, 2), tiles=n_tiles,
                     strips=len(ys), tiles_per_strip=len(xs), precision=precision if use_amp else "fp32",
                     batch_size=batch_size, resampled=resampled,
                     gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
                     if dev_type == "cuda" else None)
    return out_file
