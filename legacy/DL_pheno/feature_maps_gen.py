import os 
import torch
import numpy as np
import timm
from typing import cast
from torch.utils.data import DataLoader, ConcatDataset
from torchgeo.datasets import RasterDataset, GeoDataset, IntersectionDataset, stack_samples, unbind_samples, BoundingBox
from torchgeo.samplers import GridGeoSampler
from torchgeo.transforms import AugmentationSequential
import torchvision.transforms as T
from sklearn.decomposition import PCA
from tqdm import tqdm
import argparse
import yaml
import rasterio
import warnings
warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default = "config.yaml")
args = parser.parse_args()

def get_patch_bboxes(image_bbox: BoundingBox, image_size=518, patch_size=16):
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

def make_gaussian_window(grid_size=37, sigma_frac=0.5):
    coords = np.arange(grid_size) - (grid_size - 1) / 2.0
    sigma = sigma_frac * (grid_size / 2.0)
    g1d = np.exp(-(coords ** 2) / (2 * sigma ** 2))
    window2d = np.outer(g1d, g1d) 
    return window2d.astype(np.float32)

def fix_metadata(im_inf, og_meta):
    mask = np.any(im_inf != 0, axis=0)

    rows, cols = np.where(mask)
    row_min, row_max = rows.min(), rows.max()
    col_min, col_max = cols.min(), cols.max()
    # print((row_min, row_max, col_min, col_max))
    im_inf_red = im_inf[:, row_min:row_max+1, col_min:col_max+1]
    og_meta['width'] = int(col_max-col_min)
    og_meta['height'] = int(row_max-row_min)
    tf = og_meta['transform']
    og_meta['transform'] = rasterio.Affine(tf[0], tf[1], tf[2]+tf[0]*col_min, tf[3], tf[4], tf[5]+tf[4]*row_min)

    return im_inf_red, og_meta

def inf_features(
        dataset,
        model,
        img_meta,
        batch_size = 4, 
        exclude_value=None,
        size=224, # size of sampled images
        stride = None,
        roi=None, # defaults takes all dataset bounds
        DOFA=False,
        wavelengths = None,
        pca = None
        ):

    if stride is None:
        stride=size
    if roi:
        sampler = GridGeoSampler(dataset, size = size, stride=stride, roi = roi)
    else:
        sampler = GridGeoSampler(dataset, size = size, stride=stride)

    blank_data = np.full((384, int(img_meta['height']/14), int(56+img_meta['width']/14)), 0, dtype=np.float16)   
    print("blank data shape : ", blank_data.shape)
    count_canvas = np.zeros((int(img_meta['height']/14), int(56+img_meta['width']/14)), dtype=np.uint8)
    
    tf = img_meta['transform']
    tf = rasterio.Affine(tf[0]*14, tf[1], tf[2], tf[3], tf[4]*14, tf[5])

    gaussian_window = make_gaussian_window(grid_size = 37, sigma_frac = 0.5)
    gaussian_window = gaussian_window.flatten()
    print(gaussian_window.shape)

    #sampler = RandomGeoSampler(dataset, size=224, length=1000)
    dataloader = DataLoader(
            dataset, 
            sampler=sampler, 
            collate_fn=stack_samples, 
            shuffle=False, 
            batch_size = batch_size,
            # num_workers = 4,
            # pin_memory = True,
            # persistent_workers=True,
            )
    N = len(dataloader)
    print(N)
    #bboxes = []
    #features = []
    for i, batch in tqdm(enumerate(dataloader), total = len(dataloader)):
        # print(f"{i/N:.2%}", end="\r")
        
        images = batch['image']
        if len(images.shape) > 4: # transforms can create a false dim ?
            images = images.squeeze(1)
        batch_bboxes = batch['bbox']
        images = images.type(torch.float)
        images = torch.nan_to_num(images, nan=0)
        images = images.cuda()

        do_forward = True
        
        if do_forward:
            #bboxes.extend(bboxes_list)    
            with torch.no_grad():
                if DOFA :
                     features = model.forward_features(images, wave_list=wavelengths)[:, 1:, :]
                else:
                    features = model.forward_features(images)[:, 1:, :]
                #preds = preds.argmax(1)
                features = features.detach().cpu().numpy().astype('float16')
                for feat, box in zip(features, batch_bboxes):
                    #print(box)
                    patch_bboxes = get_patch_bboxes(box, image_size=518, patch_size=14)
                    #print([(b.minx, b.maxx, b.miny, b.maxy) for b in patch_bboxes])
                    feat = np.array(feat, dtype=np.float16)
                    if pca :
                        feat = pca.transform(feat)
                    for patch_feat, patch_bb, w in zip(feat, patch_bboxes, gaussian_window):
                        window = rasterio.windows.from_bounds(
                                    patch_bb.minx, patch_bb.miny, patch_bb.maxx, patch_bb.maxy,
                                    transform=tf
                                )
                        blank_data[:, int(window.row_off), int(window.col_off)] += patch_feat*w
                        count_canvas[int(window.row_off), int(window.col_off)] += w
                   
                #features.extend(feat)
                
                del feat
                del batch_bboxes
        
    return blank_data, count_canvas, tf


def main(cfg):
    model = timm.create_model(cfg["model_name"], pretrained=True)
    model.cuda()
    print(model)


    img_dir = cfg["img_dir"]   
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    extensions = ('.tif', '.tiff', '.TIF', '.TIFF')
    img_files = sorted([file for file in os.listdir(img_dir) if file.endswith(extensions) and "mask" not in file]) #[82:95]               # 01->07 2026
    print(img_files)

    targSize = model.patch_embed.img_size[0]
    embed_dim = model.embed_dim
    patch_size = model.patch_embed.patch_size[0]
    N_patches = int(targSize // patch_size)
    mean = [0.485*255, 0.456*255, 0.406*255]        #cfg["data_mean"]
    std = [0.229*255, 0.224*255, 0.225*255]         #cfg["data_std"]

    transforms = AugmentationSequential(T.Resize((targSize, targSize)), T.Normalize(mean=mean, std=std), data_keys=["image"])


    for f in img_files:
        print(f)
        
        rast = rasterio.open(os.path.join(img_dir, f))
        img_meta = rast.meta.copy()
        tf = img_meta["transform"]

        # class CustomDataset(RasterDataset):
        #     filename_glob = f

        # dataset = CustomDataset(img_dir, transforms=transforms)
        dataset = RasterDataset(os.path.join(img_dir, f), transforms=transforms)

        bb = dataset.index.bounds
        ROI = BoundingBox(bb[0], bb[1], bb[2], bb[3], bb[4], bb[5])
        # ROI = BoundingBox(bb[0]+900, bb[1]-900, bb[2]+900, bb[3]-900, bb[4], bb[5])

        batch_size = cfg["batch_size"]
        stride = cfg["stride"]         #130
        roi = ROI

        if stride is None:
            stride=targSize
        if roi:
            sampler = GridGeoSampler(dataset, size = targSize, stride=stride, roi = roi)
        else:
            sampler = GridGeoSampler(dataset, size = targSize, stride=stride)
    
        blank_data = np.full((embed_dim, int(img_meta['height']/patch_size), int(1+img_meta['width']/patch_size)), 0, dtype=np.float16)   
        print("blank data shape : ", blank_data.shape)
        count_canvas = np.zeros((int(img_meta['height']/patch_size), int(1+img_meta['width']/patch_size)), dtype=np.uint8)
        
        tf = img_meta['transform']
        tf = rasterio.Affine(tf[0]*patch_size, tf[1], tf[2], tf[3], tf[4]*patch_size, tf[5])            #tf[0] * 14
    
        gaussian_window = make_gaussian_window(grid_size = N_patches, sigma_frac = 0.5)         #grid_size = 37
        gaussian_window = gaussian_window.flatten()
        print(gaussian_window.shape)
    
        #sampler = RandomGeoSampler(dataset, size=224, length=1000)
        dataloader = DataLoader(
                dataset, 
                sampler=sampler, 
                collate_fn=stack_samples, 
                shuffle=False, 
                batch_size = batch_size,
                num_workers = cfg["num_workers"],
                pin_memory = True,
                # persistent_workers=True,
                )
        N = len(dataloader)
        print(N)
        for i, batch in tqdm(enumerate(dataloader), total = len(dataloader)):
            
            images = batch['image']
            if len(images.shape) > 4: # transforms can create a false dim ?
                images = images.squeeze(1)
            batch_bboxes = batch['bbox']
            images = images.type(torch.float)
            images = torch.nan_to_num(images, nan=0)
            images = images.cuda()
    
            do_forward = True
            
            if do_forward:
                #bboxes.extend(bboxes_list)    
                with torch.inference_mode():
                    features = model.forward_features(images)[:, 1:, :]
                    features = features.detach().cpu().numpy().astype('float16')
                    for feat, box in zip(features, batch_bboxes):
                        try:
                            patch_bboxes = get_patch_bboxes(box, image_size=targSize, patch_size=patch_size)            #518, 14
                            feat = np.array(feat, dtype=np.float16)
                            for patch_feat, patch_bb, w in zip(feat, patch_bboxes, gaussian_window):
                                window = rasterio.windows.from_bounds(
                                            patch_bb.minx, patch_bb.miny, patch_bb.maxx, patch_bb.maxy,
                                            transform=tf
                                        )
                                blank_data[:, int(window.row_off), int(window.col_off)] += patch_feat*w
                                count_canvas[int(window.row_off), int(window.col_off)] += w
                        except Exception as e:
                            print(f"Error processing box {box}: {e}")
                            continue

                    del feat
                    del batch_bboxes
        
        # blank_data, count_canvas, tf = inf_features(dataset, model, img_meta, batch_size = 4, size = 518, stride = 130, pca=None, roi = ROI)
        print(blank_data.shape)

        if cfg["use_chunks"]:
            # WORKING IN CHUNKS TO AVOID RAM ISSUES
            mask = np.where(count_canvas == 0, 1, count_canvas)
            chunk = cfg["N_chunks"]
            for i in range(0, blank_data.shape[1], chunk):
                sl = slice(i, i + chunk)
                blank_data[:, sl] = blank_data[:, sl] / mask[sl]
            
            M, m = np.max(blank_data), np.min(blank_data)

            for i in range(0, blank_data.shape[1], chunk):
                sl = slice(i, i + chunk)
                blank_data[:, sl] = 255* (blank_data[:, sl] - m) / (M - m)
        else:
            blank_data = (blank_data / mask).astype(dtype=np.float16)
            blank_data = 255 * (blank_data - m) / (M - m)

        blank_data = blank_data.astype(np.uint8)

        img_meta["count"] = embed_dim
        img_meta["height"] = blank_data.shape[1]
        img_meta["width"] = blank_data.shape[2]
        img_meta["transform"] = tf
        img_meta["dtype"] = "uint8"
        
        # blank_data, img_meta = fix_metadata(blank_data, img_meta)

        with rasterio.open(os.path.join(out_dir, f.split('.')[0] + "_feat.tif"), 'w', **img_meta) as dst:
            dst.write(blank_data)

if __name__ == '__main__':
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)
    main(cfg)