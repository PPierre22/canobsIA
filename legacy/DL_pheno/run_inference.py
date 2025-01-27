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
import rasterio

# DL imports
import timm
from torch.utils.data import DataLoader
from torchgeo.datasets import stack_samples, BoundingBox
from torchgeo.samplers import GridGeoSampler
from torchgeo.transforms import AugmentationSequential
import torch
import torch.nn as nn
import torchvision.transforms as T

#local imports
from utils_inference import *
#from Prithvi_run_inference import MaskedAutoencoderViT
#from DOFA.models_dwv import vit_base_patch16

def load_config(file_path):
    with open(file_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default = "config.yaml")
args = parser.parse_args()


if __name__ == '__main__':
   
    config = load_config(args.config)

    DL_dir = os.getcwd()
    #os.chdir(DL_dir)
    torch.manual_seed(config['training']['seed'])

    model = config['model']['architecture'] = 'dinov2'

    assert model in ['dinov2', 'Pritvi', 'DOFA']
    img_dir = config['data']['img_dir']     #"data/Paracou"

    if model == 'dinov2':
        model_name = 'vit_base_patch14_dinov2'

    shp_path = config['data']['shp_path']       #"data/Paracou/230511_species_id_full_buffer25m.shp"

    pheno_path = config['data']['pheno_path']          # "data/Paracou/Synthese_Pheno_20230724.xlsx"

    out_dir = config['data']['output_dir']         #"data/outputs/rasters/small_zone_all_Paracou_dates_DOFA_stride14"

    extent_file = config['inference']['extent_file']         #"data/Paracou/extent_Paracou.tif"
    num_classes = config['model']["num_classes"] + 1            #4
    N_chan = config['data']['N_chan']
    Nb_dates = config['data']['N_dates']
    sep_dates = False
    

    sampler_type = config['inference']['sampler']

    extensions = ('.tif', '.tiff', '.TIF', '.TIFF')
    img_files = [file for file in os.listdir(img_dir) if file.endswith(extensions)]
    dates_data_df = pd.DataFrame({'img':img_files})


    if model == "Prithvi":
        try:
            from Prithvi_run_inference import MaskedAutoencoderViT
        except ImportError as e:
            raise ImportError("Phrithvi repository is not installed. Please clone it from https://huggingface.co/ibm-nasa-geospatial/Prithvi-100M into this repository.") from e

        band_indices = None
        targSize = 224
        tile_size = 112
        mean = [0.485*255]*Nb_dates
        std = [0.229*255]*Nb_dates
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
        tubelet_size=1



        class CustomHead(nn.Module):
            def __init__(self, backbone, in_chans, targSize, tileSize, num_frames, tubelet_size, num_classes):
                super().__init__()
                self.num_classes = num_classes
                self.backbone = backbone
                self.tileSize = tileSize
                self.linear1 = nn.Linear(tubelet_size*num_frames*in_chans, num_classes)

                self.linear2 = nn.Linear(targSize**2, tileSize**2)

            def forward(self, x):
                p = self.backbone.patch_embed.patch_size[0]
                num_p = self.backbone.patch_embed.img_size[0] // p
                tub = self.backbone.patch_embed.tubelet_size
                x = rearrange(x, 'b (t h w) (tub p q c) -> b (h p) (w q) (c t tub)', h=num_p, w=num_p, tub=tub, p=p, q=p)
                x = self.linear1(x)
                x = rearrange(x, 'b (h p) (w q) N -> b N (h p w q)', h=num_p, w=num_p, p=p, q=p, N=self.num_classes)
                x = self.linear2(x)
                x = rearrange(x, 'b N (wTile hTile) -> b N wTile hTile', wTile=self.tileSize, hTile=self.tileSize, N=self.num_classes)
                return x
            
        class MySegmentationModel(nn.Module):
            def __init__(self, backbone, seg_head):
                super().__init__()
                self.backbone = backbone
                self.segmentation_head = seg_head

            def forward(self, x, mask_ratio=0.75):
                loss, features, mask = self.backbone(x, mask_ratio)
                logits = self.segmentation_head(features)

                return loss, logits, mask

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

        state_dict = torch.load(config['model']['checkpoint'])

        head = CustomHead(backbone, targSize=targSize, tileSize=tile_size, in_chans=in_chans, num_frames=num_frames, tubelet_size=tubelet_size, num_classes=num_classes)

        trained_model = MySegmentationModel(backbone, head)
        trained_model.backbone.patch_embed.proj = nn.Conv3d(in_chans, embed_dim,
                    kernel_size=(tubelet_size, patch_size, patch_size), stride=(tubelet_size, patch_size, patch_size))
        trained_model.load_state_dict(state_dict, strict=False)
        trained_model.cuda()


    """
    Inference
    """

    if model not in ["Prithvi", "DOFA"] :
        tot_chan = NB_dates * N_chan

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
        trained_model.cuda()       


    elif model=="DOFA" :
        try:
            from DOFA.models_dwv import vit_base_patch16
        except ImportError as e:
            raise ImportError("DOFA repository is not installed. Please clone it from https://github.com/zhu-xlab/DOFA.git into this repository.") from e

        tot_chan = NB_dates * N_chan
        wavelenghts = config['data']['wavelenghts']
        if wavelengths is None:
            wavelengths = [0.665, 0.56, 0.49]*Nb_dates if N_chan==3 else [0.56]*tot_chan                                    #[0.665, 0.56, 0.49, 0.665, 0.56, 0.49, 0.665, 0.56, 0.49]

        targSize = 224    #config['model']["img_size"]    #224
        tile_size = 112

        model_backbone = vit_base_patch16(global_pool=False, img_size=224)
        head = SegmHead(tile_size, 8, 768, num_classes)

        checkpoint = torch.load(config['model']['checkpoint'])           #"data/outputs/trained_model_LFD_both_sites_DOFA_3d3b.pkl"
        #check_point['pos_embed'] = vit_model.pos_embed
        trained_model = MySegmentationModel(model_backbone, head, DOFA=True, wavelengths=wavelengths)
        trained_model.load_state_dict(checkpoint, strict=True)
        trained_model.cuda()


    mean = [0.485*255]*tot_chan
    std = [0.229*255]*tot_chan

    Nb_dates = 3
    band_indices = None #[1]
    start = int(Nb_dates/2)
    end = len(dates_data_df) - int((Nb_dates-1)/2)

    if extent_file is None :
        k = int(Nb_dates/2)     # First date to serve as reference of BondingBox of study site           #14
        filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]

        inf_dataset = MultiDateRGBDataset(filepaths, band_indices=band_indices, transforms=AugmentationSequential(T.Resize((targSize, targSize)), T.Normalize(mean=mean, std=std), data_keys=["image"]), sep_dates=sep_dates)
        bb = inf_dataset.index.bounds
        #ROI = BoundingBox(bb[0]+400, bb[1]-400, bb[2]+400, bb[3]-400, bb[4], bb[5])
        ROI = BoundingBox(bb[0]+625, bb[1]-700, bb[2]+450, bb[3]-625, bb[4], bb[5])
        print(bb)
    else:
        src = src = gpd.read_file(extent_file)
        bounds = src.bounds.iloc[0].tolist()
        ROI = BoundingBox(bounds[0], bounds[2], bounds[1], bounds[3], 0.0, 9.223372036854776e+18)
    print(ROI)

    og_img = rasterio.open(os.path.join(img_dir, dates_data_df['img'][0]))
    og_img_meta = og_img.meta.copy()


    for k in range(start, end):  
        filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]
        print("filepaths : ", filepaths)
        inf_dataset = MultiDateRGBDataset(filepaths, band_indices=band_indices, transforms=AugmentationSequential(T.Resize((targSize, targSize)), T.Normalize(mean=mean, std=std), data_keys=["image"]), sep_dates=sep_dates)
        bb = inf_dataset.index.bounds
        roi = ROI

        stride = config['inference']['stride']
        batch_size = config['inference']['batch_size']
        max_dim = 5 if model == "Prithvi" else 4

        selected_date = merged_df_full.columns[k+15]
        print("Date : ", selected_date)
        print(dates_data_df['img'][k])
        
        tf = og_img_meta['transform']

        blank_data = np.full((3, og_img_meta['height'], og_img_meta['width']), 0, dtype=np.float16)
        count_canvas = np.zeros((og_img_meta['height'], og_img_meta['width']), dtype=np.uint8)

        if sampler_type == "grid":
            sampler = GridGeoSampler(inf_dataset, size=tile_size, stride = stride, roi=roi)

        dataloader = DataLoader(
                inf_dataset, 
                sampler=sampler, 
                collate_fn=stack_samples, 
                shuffle=False, 
                batch_size = batch_size)

        N = len(dataloader)
        print("len dataloader : ", N)
        i=0
        for batch in dataloader:
            print(f"{i/N:.2%}", end="\r")
            images = batch['image']
            if len(images.shape) > max_dim: # transforms can create a false dim ?
                images = images.squeeze(1)
            batch_bboxes = batch['bbox']
            images = images.type(torch.float32)
            images = torch.nan_to_num(images, nan=0)
            images = images.cuda()
            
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
                            #print(tile)
                            tile = np.array(tile, dtype=np.float16)
                            blank_data[:, int(window.row_off):int(window.row_off) + tile.shape[1], int(window.col_off):int(window.col_off) + tile.shape[2]] += tile       #+=
                            count_canvas[int(window.row_off):int(window.row_off) + tile.shape[1], int(window.col_off):int(window.col_off) + tile.shape[2]] += 1
                        del label
                        del batch_bboxes
                except Exception as e:
                    print(f"An error occurred: {e}")
            i+=1
        
        blank_data = np.array(blank_data, dtype=np.float32)
        blank_data = np.array(blank_data/ np.where(count_canvas == 0, 1, count_canvas), dtype=np.float32)
        min = np.min(blank_data[blank_data!=0])
        max = np.max(blank_data[blank_data!=0])
        blank_data = 255 * (blank_data - min) / (max-min)
        blank_data[:, count_canvas==0] = 255

        og_img_meta['count'] = config['model']["num_classes"]
        og_img_meta['dtype'] = 'uint8'
        new_meta, im_inf_red = fix_metadata(blank_data, og_img_meta)

        if og_img_meta['count'] == 3 :
            im_inf_red = im_inf_red[[2, 0, 1], :, :]        #swap channels so that green=leaf, blue=leafless, red=flush
        
        with rasterio.open(os.path.join(out_dir, f"{dates_data_df['img'][k][:8]}_pred_{model}_{Nb_dates}d{len(band_indices) if band_indices is not None else 3}b_logits_stride{stride}.tif"), 'w', **new_meta) as dst:             #str(selected_date).replace("-", "")
            dst.write(im_inf_red)
