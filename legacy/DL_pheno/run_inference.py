# Misc imports
import argparse
import datetime
from collections import OrderedDict
import os
import yaml
import warnings
warnings.filterwarnings("ignore")

# Data mangement imports
from einops import rearrange
import functools
from shapely.geometry import Polygon
import numpy as np
import geopandas as gpd
import pandas as pd
import re
import rasterio

# DL imports
import timm
from torch.utils.data import DataLoader
from torchgeo.datasets import stack_samples, BoundingBox
from torchgeo.samplers import GridGeoSampler
from shapely.geometry import box
from kornia.augmentation import AugmentationSequential
from pyproj import Transformer
from shapely.ops import transform
import torch
import torch.nn as nn
import torchvision.transforms as T
import time

#local imports
from samplers import MultipleGridGeoSampler
from utils_segmentation import *
#from Prithvi_run_inference import MaskedAutoencoderViT
#from DOFA.models_dwv import vit_base_patch16

def load_config(file_path):
    with open(file_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def make_gaussian_window(grid_size=37, sigma_frac=0.5):
    coords = np.arange(grid_size) - (grid_size - 1) / 2.0
    sigma = sigma_frac * (grid_size / 2.0)
    g1d = np.exp(-(coords ** 2) / (2 * sigma ** 2))
    window2d = np.outer(g1d, g1d)
    return window2d.astype(np.float32)

parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default = "config.yaml")
args = parser.parse_args()


if __name__ == '__main__':
    config = load_config(args.config)
    print(config)
    DL_dir = os.getcwd()
    #os.chdir(DL_dir)

    model = config['model']['architecture']

    assert model in ['dinov2', 'Prithvi', 'DOFA']
    img_dir = config['data']['img_dir']     #"data/Paracou"

    if model == 'dinov2':
        model_name = 'vit_base_patch14_dinov2'

    out_dir = config['data']['output_dir']         #"data/outputs/rasters/small_zone_all_Paracou_dates_DOFA_stride14"
    if not os.path.exists(out_dir):
        os.mkdir(out_dir)

    band_indices = config['data']['band_indices']
    extent_file = config['inference']['extent_file']         #"data/Paracou/extent_Paracou.tif"
    num_classes = config['model']["num_classes"] + 1            # +1 for background class
    N_chan = config['data']['N_chan']
    Nb_dates = config['data']['N_dates']
    if model=="Prithvi":
        tubelet_size = config['model']['tubelet_size']
    sep_dates = False
    stride = config['inference']['stride']
    batch_size = config['inference']['batch_size']
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    sampler_type = config['inference']['sampler']

    extensions = ('.tif', '.tiff', '.TIF', '.TIFF')
    img_files = sorted([file for file in os.listdir(img_dir) if file.endswith(extensions) and "mask" not in file])
    print(img_files)
    dates_data_df = pd.DataFrame({'img':img_files})

    """
    Inference
    """
    if model == "Prithvi":
        try:
            from Prithvi_run_inference import MaskedAutoencoderViT
        except ImportError as e:
            raise ImportError("Phrithvi repository is not installed. Please clone it from https://huggingface.co/ibm-nasa-geospatial/Prithvi-100M into this repository.") from e

        targSize = 224
        tile_size = 112
        tot_chan = N_chan
        sep_dates = True

        decoder_depth=8
        decoder_embed_dim=512
        decoder_num_heads=16
        depth=12
        embed_dim=768
        in_chans=N_chan  #len(band_indices) if band_indices is not None else 3
        num_frames=Nb_dates
        num_heads=12
        patch_size=16
        tubelet_size=tubelet_size

        backbone = MaskedAutoencoderViT(
                    img_size=targSize,
                    patch_size=patch_size,
                    num_frames=num_frames,
                    tubelet_size=tubelet_size,
                    in_chans=in_chans,
                    embed_dim=embed_dim,
                    depth=depth,
                    num_heads=num_heads,
                    decoder_embed_dim=decoder_embed_dim,
                    decoder_depth=decoder_depth,
                    decoder_num_heads=decoder_num_heads,
                    mlp_ratio=4.0,
                    norm_layer=functools.partial(torch.nn.LayerNorm, eps=1e-6),
                    norm_pix_loss=False,
                )

        state_dict = torch.load(config['model']['checkpoint'])          #"Z:\users\HadrienTulet\DL_pheno\data\outputs\trained_model_TempMAE_LFD_3d3b.pkl"

        # head = PrithviHeadv3(backbone, targSize=targSize, tileSize=tile_size, in_chans=in_chans, num_t=int(Nb_dates/tubelet_size), tubelet_size=tubelet_size, num_classes=num_classes)
        head = PrithviHeadv4(backbone, tileSize=tile_size, num_t=int(Nb_dates/tubelet_size), num_classes=num_classes)
        trained_model = PrithviSegmModelv2(backbone, head)
        trained_model.backbone.patch_embed.proj = nn.Conv3d(in_chans, embed_dim,
                    kernel_size=(tubelet_size, patch_size, patch_size), stride=(tubelet_size, patch_size, patch_size))
        trained_model.load_state_dict(state_dict, strict=True)
        trained_model.to(device)


    elif model=="DOFA" :
        try:
            from models.DOFA.models_dwv import vit_base_patch16
        except ImportError as e:
            raise ImportError("DOFA repository is not installed. Please clone it from https://github.com/zhu-xlab/DOFA.git into this repository.") from e

        tot_chan = Nb_dates * N_chan
        wavelengths = config['data']['wavelengths']
        if wavelengths is None:
            wavelengths = [0.665, 0.56, 0.49]*Nb_dates if N_chan==3 else [0.56]*tot_chan                                    #[0.665, 0.56, 0.49, 0.665, 0.56, 0.49, 0.665, 0.56, 0.49]

        targSize = 224    #config['model']["img_size"]    #224
        tile_size = stride     #112

        model_backbone = vit_base_patch16(global_pool=False, img_size=224)
        head = SegmHead(tile_size, 8, 768, num_classes)

        checkpoint = torch.load(config['model']['checkpoint'])           #"data/outputs/trained_model_LFD_both_sites_DOFA_3d3b.pkl"
        #check_point['pos_embed'] = vit_model.pos_embed
        trained_model = MySegmentationModel(model_backbone, head, DOFA=True, wavelengths=wavelengths)
        trained_model.load_state_dict(checkpoint, strict=True)
        trained_model.to(device)

    elif model not in ["Prithvi", "DOFA"] :
        tot_chan = Nb_dates * N_chan

        model_backbone = timm.create_model('vit_base_patch14_dinov2', pretrained=False)           #'vit_base_patch16_224.dino'
        model_backbone.patch_embed.proj = nn.Conv2d(tot_chan, 768,
                    kernel_size=(14, 14), stride=(14, 14))
        model_backbone.head = nn.Identity()
        targSize = 518
        tile_size = 74
        head = SegmHead(tile_size, 2, 768, num_classes)    #SegmHead(112, 8, 768, 4)
        trained_model = MySegmentationModel(model_backbone, head)

        d = torch.load(config['model']['checkpoint'])       #"data/outputs/trained_model_LFD_both_sites_dinov2_3dates_3bands.pkl"
        d2 = OrderedDict([(k, v) for k, v in d.items()])
        trained_model.load_state_dict(d2, strict=False)
        trained_model.to(device)   

    print(trained_model)


    #mean = [0.485*255]*tot_chan
    #std = [0.229*255]*tot_chan
    mean = [0.485*255, 0.456*255, 0.406*255] * Nb_dates if model!="Prithvi" else [0.485*255, 0.456*255, 0.406*255]
    std = [0.229*255, 0.224*255, 0.225*255] * Nb_dates if model!="Prithvi" else [0.229*255, 0.224*255, 0.225*255]

    start = int(Nb_dates/2)
    end = len(dates_data_df) - int((Nb_dates-1)/2)

    if extent_file is None :
        k = int(Nb_dates/2)     # First date to serve as reference of BondingBox of study site           #14
        filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]
        inf_dataset = MultiDateRGBDataset(filepaths, band_indices=band_indices, transforms=DictTransform(AugmentationSequential(T.Resize((targSize, targSize)), T.Normalize(mean=mean, std=std), data_keys=["image"])), sep_dates=sep_dates)
        bb = inf_dataset.index.bounds
        ROI = BoundingBox(bb[0], bb[1], bb[2], bb[3], bb[4], bb[5])
        #ROI = BoundingBox(bb[0]+625, bb[1]-700, bb[2]+450, bb[3]-625, bb[4], bb[5])
        print(bb)
    elif sampler_type == "roi":
        selected_crowns = gpd.read_file(extent_file)
        for i in range(len(selected_crowns)) :
            if selected_crowns['geometry'][i].geom_type == 'MultiPolygon':
                selected_crowns['geometry'][i] = selected_crowns['geometry'][i].geoms[0]
    
        list_rois = [polygon_to_bbox(poly, buffer=stride*0.05) for poly in selected_crowns['geometry']]        #buffer=37*0.05

    else:
        src = gpd.read_file(extent_file)
        #bounds = src.bounds.iloc[0].tolist()
        #print("bounds : ", bounds)
        k = int(Nb_dates/2)     # First date to serve as reference of BondingBox of study site           #14
        filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]
        inf_dataset = MultiDateRGBDataset(filepaths, band_indices=band_indices, transforms=DictTransform(AugmentationSequential(T.Resize((targSize, targSize)), T.Normalize(mean=mean, std=std), data_keys=["image"])), sep_dates=sep_dates)
        transformer = Transformer.from_crs(src.crs, inf_dataset.crs, always_xy=True)
        #print("bounds_box : ", (bounds[0]+1000, bounds[1]+1000, bounds[2]-1000, bounds[3]-1000))
        #print("box : ", box(bounds[0]+1000, bounds[1]+1000, bounds[2]-1000, bounds[3]-1000))
        #ROI = transform(transformer.transform, box(bounds[0]+1000, bounds[1]+1000, bounds[2]-1000, bounds[3]-1000))
        #ROI = BoundingBox(bounds[0]+1200, bounds[2]-1200, bounds[1]+1200, bounds[3]-1200, 0.0, 9.223372036854776e+18)
        print("geom : ", src.geometry.iloc[0])
        ROI = transform(transformer.transform, src.geometry.iloc[0]) 
        print("ROI : ", ROI)

    for k in range(start, end): #end
        filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]
        print("filepaths : ", filepaths)
        inf_dataset = MultiDateRGBDataset(filepaths, band_indices=band_indices, transforms=DictTransform(AugmentationSequential(T.Resize((targSize, targSize)), T.Normalize(mean=mean, std=std), data_keys=["image"])), sep_dates=sep_dates)
        #bb = inf_dataset.index.bounds
        #ROI = BoundingBox(bb[0], bb[1], bb[2], bb[3], bb[4], bb[5])

        max_dim = 5 if model == "Prithvi" else 4

        print(dates_data_df['img'][k])
        og_img = rasterio.open(os.path.join(img_dir, dates_data_df['img'][k]))
        og_img_meta = og_img.meta.copy()
        
        tf = og_img_meta['transform']

        blank_data = np.full((3, og_img_meta['height'], og_img_meta['width']), 0, dtype=np.float16)
        count_canvas = np.zeros((og_img_meta['height'], og_img_meta['width']), dtype=np.float16)

        if sampler_type == "grid":
            roi = ROI
            sampler = GridGeoSampler(inf_dataset, size=tile_size, stride = stride, roi=roi)
        
        elif sampler_type=="roi":
            sampler = MultipleGridGeoSampler(inf_dataset, size=tile_size, stride=stride, roi_bounds=list_rois)

        gaussian_window = make_gaussian_window(grid_size = tile_size, sigma_frac = 0.5)
        gaussian_window = gaussian_window.flatten()

        dataloader = DataLoader(
                inf_dataset, 
                sampler=sampler, 
                collate_fn=stack_samples, 
                shuffle=False, 
                batch_size = batch_size,
                )

        N = len(dataloader)
        print("len dataloader : ", N)
        i=0
        for batch in dataloader:
            print(f"{i/N:.2%}", end="\r")
            images = batch['image']
            if len(images.shape) > max_dim: # transforms can create a false dim ?
                images = images.squeeze(1)
            if model=="Prithvi":
                images = torch.einsum('btchw->bcthw', images)
            batch_bboxes = batch['bbox']
            images = images.type(torch.float32)
            images = torch.nan_to_num(images, nan=0)
            images = images.to(device)
            
            do_forward = True
            
            if do_forward:
                try:
                    with torch.no_grad():
                        if model == "Prithvi":
                            _, preds, _ = trained_model(images)
                        else:
                            preds = trained_model(images)
                        #preds = preds.argmax(1)
                        label = preds.detach().cpu().numpy()
                        for tile, tile_bb in zip(label, batch_bboxes):
                            tile = tile[1:]
                            window = rasterio.windows.from_bounds(
                                tile_bb.minx, tile_bb.miny, tile_bb.maxx, tile_bb.maxy,
                                transform=tf
                            )
                            tile = np.array(tile, dtype=np.float16)
                            blank_data[:, int(window.row_off):int(window.row_off) + tile.shape[1], int(window.col_off):int(window.col_off) + tile.shape[2]] += tile*gaussian_window.reshape(1, tile_size, tile_size)
                            count_canvas[int(window.row_off):int(window.row_off) + tile.shape[1], int(window.col_off):int(window.col_off) + tile.shape[2]] += gaussian_window.reshape(tile_size, tile_size)
                        del label
                        del batch_bboxes
                except Exception as e:
                    print(f"An error occurred: {e}")
            i+=1
        
        #blank_data = np.array(blank_data, dtype=np.float32)
        blank_data = np.array(blank_data / np.where(count_canvas == 0, 1, count_canvas), dtype=np.float16)
        min = np.min(blank_data[blank_data!=0])
        max = np.max(blank_data[blank_data!=0])
        blank_data = 255 * (blank_data - min) / (max-min)
        blank_data = np.array(blank_data, dtype=np.uint8)
        blank_data[:, count_canvas==0] = 255

        og_img_meta['count'] = config['model']["num_classes"]
        og_img_meta['dtype'] = 'uint8'
        og_img_meta['nodata'] = 255
        new_meta, im_inf_red = fix_metadata(blank_data, og_img_meta)

        if og_img_meta['count'] == 3 :
            im_inf_red = im_inf_red[[2, 0, 1], :, :]        #swap channels so that green=leaf, blue=leafless, red=flush
        
        date_pattern = r'(\d{4})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])'
        try:
            out_fn = f"{re.search(date_pattern, dates_data_df['img'][k]).group(0)}_pred_{model}_{Nb_dates}d{len(band_indices) if band_indices is not None else 3}b_logits_stride{stride}{config['misc']['suffix']}.tif"
        except:
            out_fn = f"{dates_data_df['img'][k]}_pred_{model}_{Nb_dates}d{len(band_indices) if band_indices is not None else 3}b_logits_stride{stride}{config['misc']['suffix']}.tif"

        with rasterio.open(os.path.join(out_dir, out_fn), 'w', **new_meta) as dst:
            dst.write(im_inf_red)
