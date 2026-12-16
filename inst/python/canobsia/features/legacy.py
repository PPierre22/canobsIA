"""
Exact port of feature_maps_gen.py of DL_pheno (Hadrien Tulet, legacy/DL_pheno/feature_maps_gen.py).

Purpose: reproduce, value for value, the feature maps on which the existing deciduousness regression was trained.
Do NOT fix anything here: every change would change the features. The known defects are kept on purpose:

  1. count_canvas is uint8 and receives Gaussian weights < 1: numpy truncates at each addition, so the "mean" is in
     practice a weighted SUM whose amplitude depends on the position of the pixel relative to the tile grid;
  2. the min-max rescaling to 0-255 is done per mosaic and over the 384 bands together: values are not comparable
     between dates or sites;
  3. tiles are sent to DINOv2 as raw 0-255 values (the Resize/Normalize transforms of the original script were
     defined but never given to the dataset);
  4. the first token row is placed one patch (14 px) above the tile (get_patch_bboxes starts at i = image_size);
  5. the output is 56 columns wider than needed (W/14 + 56), fixed in the version of 2026-12-15 (W/14 + 1).

Only the parts that do not change the values were adapted: parameters instead of hard-coded paths, choice of the
device (the original called .cuda()), the first mosaic of the folder is no longer skipped ([1:] in the versions of November, removed by H. Tulet on
2026-12-15),
the raster is closed. Results are bit-identical only with the same hardware type and library versions (GPU and
CPU kernels differ slightly).

Three versions of feature_maps_gen.py exist in the history of DL_pheno (parameter `version`):
  - "2026-11-26" (commit 7cb3ae8, kept in legacy/DL_pheno_versions): the dataset received
    transforms=AugmentationSequential(Resize(518), Normalize(mean * 255, std * 255)), i.e. the ImageNet
    normalisation of DINOv2 (Resize of a 518 px tile to 518 px is the identity). Output W/14 + 56 columns wide;
  - "2026-11-30" (commit bddf8b1, kept in legacy/DL_pheno_versions): the transforms are no longer given to the
    dataset, tiles go raw (0-255) to DINOv2, which saturates a few dimensions: after the per-file min-max, almost
    all the bands are 0 (defect 3 above, mode "legacy");
  - "2026-12-15" (commit f9a9f43, the current one, legacy/DL_pheno): the transforms are given back to the dataset
    (same values as 2026-11-26), parameters read from a yaml file (feature_gen_config.yaml), any timm model (size of
    the tiles, patch size and number of bands read from the model), output W/patch + 1 columns wide (defect 5 fixed)
    and a tile whose patches fall outside the canvas is skipped from that patch on (try / except). Mode
    "legacy_norm".
"2026-11-26" and "2026-12-15" give the same values (checked by the tests), except in a band along the east edge of
the mosaic: the last column of tiles crosses that edge, its first patch outside the narrower canvas raises an
IndexError and, with the try / except of 2026-12-15, the whole tile is skipped. The cells of that band (< 518 px of
the mosaic) average fewer tiles, and its last cells (beyond the previous column of tiles) none.

Needs torchgeo < 0.8 (GridGeoSampler / BoundingBox API used by DL_pheno).
"""
import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader

from canobsia.tiling import gaussian_window


def get_patch_bboxes(image_bbox, image_size=518, patch_size=16):
    from torchgeo.datasets import BoundingBox
    min_x, max_x, min_y, max_y, mint, maxt = image_bbox

    x_step = (max_x - min_x) / image_size * patch_size
    y_step = (max_y - min_y) / image_size * patch_size

    patch_boxes = []
    for i in range(image_size, 0, -patch_size):
        for j in range(0, image_size, patch_size):
            patch_min_x = min_x + j * (max_x - min_x) / image_size
            patch_max_x = patch_min_x + x_step
            patch_min_y = min_y + i * (max_y - min_y) / image_size
            patch_max_y = patch_min_y + y_step
            patch_boxes.append(BoundingBox(patch_min_x, patch_max_x, patch_min_y, patch_max_y, mint, maxt))
    return patch_boxes


VERSIONS = ("2026-11-26", "2026-11-30", "2026-12-15")


def compute(mosaic, out_file, model, device="cuda", stride=130, batch_size=16, num_workers=4, size=None,
            version="2026-12-15", normalize=None):
    """
    Feature map of one mosaic, written to out_file (uint8, one band per feature), exactly as DL_pheno did.
    version: version of feature_maps_gen.py reproduced (see the docstring of the module).
    normalize: kept for compatibility, True = "2026-11-26", False = "2026-11-30".
    """
    if normalize is not None:
        version = "2026-11-26" if normalize else "2026-11-30"
    if version not in VERSIONS:
        raise ValueError(f"version must be one of {VERSIONS}")
    normalize = version != "2026-11-30"
    current = version == "2026-12-15"
    try:
        from torchgeo.datasets import BoundingBox, RasterDataset, stack_samples
        from torchgeo.samplers import GridGeoSampler
    except ImportError as e:
        raise ImportError("mode='legacy' needs torchgeo < 0.8 (pip install 'torchgeo<0.8')") from e
    from tqdm import tqdm

    if current:     # read from the model, as the version of 2026-12-15 does
        pe = getattr(model, "patch_embed", None)
        size = size or (pe.img_size[0] if pe is not None else 518)
        patch = pe.patch_size[0] if pe is not None else 14
        n_feat = getattr(model, "embed_dim", 384)
        pad = 1
    else:
        size, patch, n_feat, pad = size or 518, 14, 384, 56
    n_patches = int(size // patch)

    with rasterio.open(mosaic) as rast:
        img_meta = rast.meta.copy()

    dataset = RasterDataset(mosaic)
    bb = dataset.index.bounds
    roi = BoundingBox(bb[0], bb[1], bb[2], bb[3], bb[4], bb[5])
    sampler = GridGeoSampler(dataset, size=size, stride=stride, roi=roi)

    blank_data = np.full((n_feat, int(img_meta['height'] / patch), int(pad + img_meta['width'] / patch)), 0,
                         dtype=np.float16)
    count_canvas = np.zeros((int(img_meta['height'] / patch), int(pad + img_meta['width'] / patch)), dtype=np.uint8)

    tf = img_meta['transform']
    tf = rasterio.Affine(tf[0] * patch, tf[1], tf[2], tf[3], tf[4] * patch, tf[5])

    gw = gaussian_window(grid_size=n_patches if current else 37, sigma_frac=0.5).flatten()

    def _add(feat, box):
        patch_bboxes = get_patch_bboxes(box, image_size=size, patch_size=patch)
        feat = np.array(feat, dtype=np.float16)
        for patch_feat, patch_bb, w in zip(feat, patch_bboxes, gw):
            window = rasterio.windows.from_bounds(patch_bb.minx, patch_bb.miny, patch_bb.maxx, patch_bb.maxy,
                                                  transform=tf)
            blank_data[:, int(window.row_off), int(window.col_off)] += patch_feat * w
            count_canvas[int(window.row_off), int(window.col_off)] += w

    dataloader = DataLoader(dataset, sampler=sampler, collate_fn=stack_samples, shuffle=False,
                            batch_size=batch_size, num_workers=num_workers, pin_memory=(device == "cuda"))
    for batch in tqdm(dataloader, total=len(dataloader), mininterval=10):
        images = batch['image']
        if len(images.shape) > 4:
            images = images.squeeze(1)
        batch_bboxes = batch['bbox'] if 'bbox' in batch else batch['bounds']   # torchgeo < 0.7 | 0.7
        if normalize:      # T.Normalize(mean=[0.485*255, ...], std=[0.229*255, ...]) given to the dataset
            mean = torch.tensor([0.485 * 255, 0.456 * 255, 0.406 * 255], dtype=images.dtype).view(1, 3, 1, 1)
            std = torch.tensor([0.229 * 255, 0.224 * 255, 0.225 * 255], dtype=images.dtype).view(1, 3, 1, 1)
            images = (images - mean) / std
        images = images.type(torch.float)
        images = torch.nan_to_num(images, nan=0)
        images = images.to(device)
        with torch.no_grad():
            features = model.forward_features(images)[:, 1:, :]
            features = features.detach().cpu().numpy().astype('float16')
            for feat, box in zip(features, batch_bboxes):
                if current:
                    try:
                        _add(feat, box)
                    except Exception as e:     # noqa: BLE001, as in the version of 2026-12-15
                        print(f"Error processing box {box}: {e}")
                else:
                    _add(feat, box)

    mask = np.where(count_canvas == 0, 1, count_canvas)
    chunk = 16
    for i in range(0, blank_data.shape[1], chunk):
        sl = slice(i, i + chunk)
        blank_data[:, sl] = blank_data[:, sl] / mask[sl]
    M, m = np.max(blank_data), np.min(blank_data)
    for i in range(0, blank_data.shape[1], chunk):
        sl = slice(i, i + chunk)
        blank_data[:, sl] = 255 * (blank_data[:, sl] - m) / (M - m)
    blank_data = blank_data.astype(np.uint8)

    img_meta["count"] = n_feat
    img_meta["height"] = blank_data.shape[1]
    img_meta["width"] = blank_data.shape[2]
    img_meta["transform"] = tf
    img_meta["dtype"] = "uint8"
    with rasterio.open(out_file, 'w', **img_meta) as dst:
        dst.write(blank_data)
    return out_file
