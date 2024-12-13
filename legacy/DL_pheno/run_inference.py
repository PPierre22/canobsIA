import geopandas as gpd
import pandas as pd
import os 
import torch
from pyproj import Transformer
import torch.nn as nn
import matplotlib.pyplot as plt
import re
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import time
import datetime
from torch.utils.data import DataLoader, ConcatDataset
from torchgeo.datasets import RasterDataset, GeoDataset, IntersectionDataset, stack_samples, unbind_samples, BoundingBox
from torchgeo.samplers import GridGeoSampler, RandomGeoSampler
from torchgeo.transforms import AugmentationSequential
import kornia.augmentation as K
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon, mapping
import timm
from collections import OrderedDict
import rasterio
from sklearn.model_selection import train_test_split
from rasterio.features import rasterize
import warnings
import sys
from rasterio.vrt import WarpedVRT
from rasterio import Affine
from einops import rearrange
import functools
warnings.filterwarnings("ignore")
#from utils import ROIDataset, RoiGeoSampler, MultipleGridGeoSampler, RandomInsideRoiGeoSampler, polygon_to_bbox
from Prithvi_run_inference import MaskedAutoencoderViT
from DOFA.models_dwv import vit_base_patch16



def fix_metadata(im_inf, og_meta):
    mask = np.any(im_inf != 255, axis=0)

    rows, cols = np.where(mask)
    row_min, row_max = rows.min(), rows.max()
    col_min, col_max = cols.min(), cols.max()
    print((row_min, row_max, col_min, col_max))
    im_inf_red = im_inf[:, row_min:row_max+1, col_min:col_max+1]
    og_meta['width'] = int(col_max-col_min)
    og_meta['height'] = int(row_max-row_min)
    tf = og_meta['transform']
    og_meta['transform'] = Affine(tf[0], tf[1], tf[2]+tf[0]*col_min, tf[3], tf[4], tf[5]+tf[4]*row_min)

    return og_meta, im_inf_red


#DL_dir = os.getcwd()
#os.chdir(DL_dir)

TempMAE=False
DOFA = True

img_dir = "data/Paracou"

model_name = 'vit_base_patch14_dinov2'

shp_path = "data/Paracou/230511_species_id_full_buffer25m.shp"

pheno_path = "data/Paracou/Synthese_Pheno_20230724.xlsx"

out_dir = "data/outputs/rasters/small_zone_all_Paracou_dates_DOFA_stride14"

vector = gpd.read_file(shp_path)   
for i in range(len(vector)) :
    if vector['geometry'][i].geom_type == 'MultiPolygon':
        vector['geometry'][i] = vector['geometry'][i].geoms[0]
vector['geom_crowns'] = [Polygon(shapes[0]) for shapes in vector.geometry.interiors]
vector['geom_buff'] = [shapes for shapes in vector.geometry]
gdf = vector

pheno_df = pd.read_excel(pheno_path, sheet_name = 'Series', skiprows=2)
pheno_df.rename(columns={f'{pheno_df.columns[2]}' : 'fid_1'}, inplace=True)
df_cols = pheno_df.columns
pheno_df.columns = list(df_cols[:12]) + [dt.date() for dt in df_cols[12:]]
pheno_df = pheno_df.applymap(lambda x: x.replace(';', '') if type(x)==str else x)
#pheno_df = pheno_df.loc[pheno_df[pheno_df.columns[68]].isin(['L', 'D', 'F'])]
merged_df_full = pd.merge(gdf, pheno_df, how = 'inner', on = 'fid_1')
#merged_df_full['bboxes'] = [polygon_to_bbox(geom) for geom in merged_df_full['geom_crowns']]
#merged_df_full['bboxes2'] = [polygon_to_bbox(geom) for geom in merged_df_full['geom_buff']]

dates = list(merged_df_full.columns[15:80])
img_globs = [f'{str(date).replace('-', '')}_ORTHO_aligned_global.tif' for date in dates]
mask_paths = [f'{img_glob.split('.')[0]}_mask_LDF.tif' for img_glob in img_globs]

dates_data_df = pd.DataFrame({'dates':dates, 'img':img_globs, 'mask':mask_paths})
dates_data_df = dates_data_df[~dates_data_df['dates'].isin([datetime.date(2021,5,17), datetime.date(2022,7,17)])]
dates_data_df.index = [i for i in range(len(dates_data_df))]

lab_to_val = dict({'L':1, 'D':2, 'F':3})

merged_df_full = merged_df_full.drop(columns=[datetime.date(2021,5,17), datetime.date(2022,7,17)])

class MultiDateRGBDataset(RasterDataset):
    is_image = True
    
    def __init__(self, filepaths, band_indices=None, crs = None, res = None, transforms=None):

        super().__init__(paths=filepaths, crs=crs, res=res, transforms=transforms)

        self.paths = filepaths
        self.datasets = [rasterio.open(fp) for fp in filepaths]
        self.band_indices = band_indices if band_indices is not None else None


    def __getitem__(self, query):
        tiles = []
        for path in self.paths:
            tile = self._merge_files([path], query, self.band_indexes)
            if self.band_indices is not None : 
                tile = tile[self.band_indices, :, :]
            tiles.append(tile)
        sample = {"crs": self.crs, "bbox": query}
        tiles = np.stack(tiles, axis=0)  # Shape: (num_dates, num_bands, tile_size, tile_size)
        if not TempMAE:
            shp = tiles.shape
            tiles = tiles.reshape(shp[0]*shp[1], *shp[2:]) # Shape: (num_dates * num_bands, tile_size, tile_size)
            sample['image'] = torch.tensor(tiles).to(self.dtype)

        else:
            tiles = torch.tensor(tiles).to(self.dtype)
            sample["image"] = torch.einsum('tchw->cthw', tiles)
            
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample
        

if not TempMAE:   
    class MySegmentationModel(nn.Module):
        def __init__(self, transformer_backbone, seg_head, DOFA = False, wavelengths = None):
            super(MySegmentationModel, self).__init__()
            self.transformer_backbone = transformer_backbone
            self.segmentation_head = seg_head
            self.DOFA = DOFA
            self.wavelengths = wavelengths
            
        def forward(self, x):
            if self.DOFA:
                features = self.transformer_backbone.forward_features(x, wave_list=self.wavelengths)
            else:
                features = self.transformer_backbone.forward_features(x)
            output = self.segmentation_head(features)
            
            return output
        

    class SegmHead(nn.Module):
        def __init__(self, image_size, patch_size, embed_size, output_dims):
            super().__init__()
            self.patch_size = patch_size
            self.output_dims = output_dims
            self.projection = nn.Linear(embed_size, patch_size * patch_size * output_dims)
            self.fold = nn.Fold(output_size=(image_size, image_size), kernel_size=patch_size, stride=patch_size)
        
        def forward(self, x):
            x = self.projection(x)
            x = x.permute(0, 2, 1)
            x = self.fold(x[:, :, 1:])    #we get rid off the cls_token
            return x


else:
    band_indices = None
    Nb_dates = 3
    targSize = 224
    tileSize = 112
    mean = [0.485*255]*Nb_dates
    std = [0.229*255]*Nb_dates

    decoder_depth=8
    decoder_embed_dim=512
    decoder_num_heads=16
    depth=12
    embed_dim=768
    img_size=targSize
    in_chans=3  #len(band_indices) if band_indices is not None else 3
    num_frames=Nb_dates
    num_heads=12
    patch_size=16
    tubelet_size=1

    weights = torch.tensor([0.0001, 0.15, 0.5249, 0.325])
    num_classes = weights.shape[0]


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
            #print("shape before lin : ", x.shape)
            x = self.linear1(x)
            #print("shape aft lin : ", x.shape)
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
                img_size=img_size,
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
    """
    del state_dict["pos_embed"]
    del state_dict["decoder_pos_embed"]
    del state_dict['patch_embed.proj.weight']
    del state_dict['patch_embed.proj.bias']
    del state_dict["decoder_pred.weight"]
    del state_dict["decoder_pred.bias"]
    """

    state_dict = torch.load("Z:/users/HadrienTulet/DL_pheno/data/outputs/trained_model_TempMAE_LFD_3d3b.pkl")

    head = CustomHead(backbone, targSize=img_size, tileSize=tileSize, in_chans=in_chans, num_frames=num_frames, tubelet_size=tubelet_size, num_classes=num_classes)

    trained_model = MySegmentationModel(backbone, head)
    trained_model.backbone.patch_embed.proj = nn.Conv3d(in_chans, embed_dim,
                kernel_size=(tubelet_size, patch_size, patch_size), stride=(tubelet_size, patch_size, patch_size))
    trained_model.load_state_dict(state_dict, strict=False)
    trained_model.cuda()


"""
Inference
"""

if not TempMAE and not DOFA :
    N_chan = 9

    model_backbone = timm.create_model('vit_base_patch14_dinov2', pretrained=False)           #'vit_base_patch16_224.dino'
    model_backbone.patch_embed.proj = nn.Conv2d(N_chan, 768,
                kernel_size=(14, 14), stride=(14, 14))
    model_backbone.head = nn.Identity()

    head = SegmHead(74, 2, 768, 4)    #SegmHead(112, 8, 768, 4)
    trained_model = MySegmentationModel(model_backbone, head)

    d = torch.load("data/outputs/trained_model_LFD_both_sites_dinov2_3dates_3bands.pkl")
    d2 = OrderedDict([(k, v) for k, v in d.items()])
    trained_model.load_state_dict(d2, strict=False)
    trained_model.cuda()

    targSize = 518
    mean = [0.485*255]*N_chan
    std = [0.229*255]*N_chan

elif DOFA :
    N_chan = 9
    wavelengths = [0.665, 0.56, 0.49, 0.665, 0.56, 0.49, 0.665, 0.56, 0.49]

    targSize = 224
    mean = [0.485*255]*N_chan
    std = [0.229*255]*N_chan

    model_backbone = vit_base_patch16(global_pool=False, img_size=224)
    head = SegmHead(112, 8, 768, 4)

    checkpoint = torch.load("data/outputs/trained_model_LFD_both_sites_DOFA_3d3b.pkl")
    #check_point['pos_embed'] = vit_model.pos_embed
    trained_model = MySegmentationModel(model_backbone, head, DOFA=True, wavelengths=wavelengths)
    trained_model.load_state_dict(checkpoint, strict=True)
    trained_model.cuda()
"""
Nb_dates = 3
band_indices = None #[1]
k = 14   #ind_date_centrale
filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]

inf_dataset = MultiDateRGBDataset(filepaths, band_indices=band_indices, transforms=AugmentationSequential(T.Resize((targSize, targSize)), T.Normalize(mean=mean, std=std), data_keys=["image"])) 
bb = inf_dataset.index.bounds
print(bb)
#roi = BoundingBox(bb[0]+300, bb[1]-300, bb[2]+300, bb[3]-300, bb[4], bb[5])
roi = BoundingBox(bb[0]+625, bb[1]-700, bb[2]+400, bb[3]-625, bb[4], bb[5])
print(roi)


og_img = rasterio.open(os.path.join(img_dir, dates_data_df['img'][0]))
og_img_meta = og_img.meta.copy()
og_img_meta['count'] = 3
og_img_meta['dtype'] = 'uint8'

size = 112
stride = 14
batch_size = 4
max_dim = 5 if TempMAE else 4

torch.manual_seed(10)

selected_date = merged_df_full.columns[30]
print(selected_date)

    
tf = og_img_meta['transform']

blank_data = np.full((3, og_img_meta['height'], og_img_meta['width']), 0, dtype=np.float16)
count_canvas = np.zeros((og_img_meta['height'], og_img_meta['width']), dtype=np.uint8)

#sampler = RoiGeoSampler(inf_dataset, rois = roi)
#sampler = MultipleGridGeoSampler(inf_dataset, size=size, stride=size, roi_bounds = roi)
#sampler = RandomInsideRoiGeoSampler(inf_dataset, size = size, length=10, rois=roi)
sampler = GridGeoSampler(inf_dataset, size=size, stride = stride, roi=roi)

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
        with torch.no_grad():
            if TempMAE:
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
                blank_data[:, int(window.row_off):int(window.row_off + window.height), int(window.col_off):int(window.col_off + window.width)] += tile       #+=
                count_canvas[int(window.row_off):int(window.row_off + window.height), int(window.col_off):int(window.col_off + window.width)] += 1
            del label
            del batch_bboxes

    i+=1
    
#blank_data[:, count_canvas==0] = 0
#mask = np.where(count_canvas == 0, True, False)
blank_data = np.array(blank_data, dtype=np.float16)
blank_data = np.array(blank_data/ np.where(count_canvas == 0, 1, count_canvas), dtype=np.float16)
min = np.min(blank_data[blank_data!=0])
max = np.max(blank_data[blank_data!=0])
blank_data = 255 * (blank_data - min) / (max-min)
blank_data[:, count_canvas==0] = 255


og_img = rasterio.open(os.path.join(img_dir, dates_data_df['img'][0]))
meta_og_img = og_img.meta.copy()
meta_og_img['count']=3
meta_og_img['dtype']='uint8'
#new_meta, im_inf_red = fix_metadata(blank_data, meta_og_img)


with rasterio.open("Z:/users/HadrienTulet/DL_pheno/data/outputs/rasters/rsgehtrsthtr.tif", 'w', **meta_og_img) as dst:
    dst.write(blank_data)
"""

Nb_dates = 3
band_indices = None #[1]
start = int(Nb_dates/2)
end = len(dates_data_df) - int((Nb_dates-1)/2)


k=14     # Column of first date 
filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]

inf_dataset = MultiDateRGBDataset(filepaths, band_indices=band_indices, transforms=AugmentationSequential(T.Resize((targSize, targSize)), T.Normalize(mean=mean, std=std), data_keys=["image"]))
bb = inf_dataset.index.bounds
#ROI = BoundingBox(bb[0]+400, bb[1]-400, bb[2]+400, bb[3]-400, bb[4], bb[5])
ROI = BoundingBox(bb[0]+625, bb[1]-700, bb[2]+450, bb[3]-625, bb[4], bb[5])
print(bb)
print(ROI)
for k in range(start, end):  
    filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]
    print("filepaths : ", filepaths)
    inf_dataset = MultiDateRGBDataset(filepaths, band_indices=band_indices, transforms=AugmentationSequential(T.Resize((targSize, targSize)), T.Normalize(mean=mean, std=std), data_keys=["image"]))
    bb = inf_dataset.index.bounds
    roi = ROI

    og_img = rasterio.open(os.path.join(img_dir, dates_data_df['img'][0]))
    og_img_meta = og_img.meta.copy()
    og_img_meta['count'] = 3
    og_img_meta['dtype'] = 'uint8'

    size = 112
    stride = 7
    batch_size = 16
    max_dim = 5 if TempMAE else 4

    torch.manual_seed(10)

    selected_date = merged_df_full.columns[k+15]
    print("Date : ", selected_date)
    print(dates_data_df['img'][k])
    
    tf = og_img_meta['transform']

    blank_data = np.full((3, og_img_meta['height'], og_img_meta['width']), 0, dtype=np.float16)
    count_canvas = np.zeros((og_img_meta['height'], og_img_meta['width']), dtype=np.uint8)

    sampler = GridGeoSampler(inf_dataset, size=size, stride = stride, roi=roi)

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
                    if TempMAE:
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
                        blank_data[:, int(window.row_off):int(window.row_off) + tile.shape[1], int(window.col_off):int(window.col_off) + tile.shape[1]] += tile       #+=
                        count_canvas[int(window.row_off):int(window.row_off) + tile.shape[1], int(window.col_off):int(window.col_off) + tile.shape[1]] += 1
                    del label
                    del batch_bboxes
            except Exception as e:
                print(f"An error occurred: {e}")
        i+=1
    
    #blank_data[:, count_canvas==0] = 0
    #mask = np.where(count_canvas == 0, True, False)
    blank_data = np.array(blank_data, dtype=np.float32)
    blank_data = np.array(blank_data/ np.where(count_canvas == 0, 1, count_canvas), dtype=np.float32)
    min = np.min(blank_data[blank_data!=0])
    max = np.max(blank_data[blank_data!=0])
    blank_data = 255 * (blank_data - min) / (max-min)
    blank_data[:, count_canvas==0] = 255

    og_img = rasterio.open(os.path.join(img_dir, dates_data_df['img'][0]))
    meta_og_img = og_img.meta.copy()
    meta_og_img['count']=3
    meta_og_img['dtype']='uint8'
    new_meta, im_inf_red = fix_metadata(blank_data, meta_og_img)
    im_inf_red = im_inf_red[[2, 0, 1], :, :]        #swap channels so that green=leaf, blue=leafless, red=flush
      
    with rasterio.open(os.path.join(out_dir, f"{dates_data_df['img'][k][:8]}_pred_{"TempMAE" if TempMAE else "dinov2"}_{Nb_dates}d{len(band_indices) if band_indices is not None else 3}b_logits_stride{stride}.tif"), 'w', **new_meta) as dst:             #str(selected_date).replace("-", "")
        dst.write(im_inf_red)



#Create timelapse gif

file_list = sorted([f for f in os.listdir(out_dir) if f.endswith('.tif')])
images = []
for file in file_list:
    img = Image.open(os.path.join(out_dir, file)).convert("RGB") 
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("arial.ttf", 40) 
    #font = ImageFont.load_default()

    # Add text to the image
    text = file[:4]+"-"+file[4:6]+"-"+file[6:8]
    text_bbox = draw.textbbox((0, 0), text, font=font) 
    text_width, text_height = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]
    draw.text((10, 10), text, fill="black", font=font, )

    images.append(img)

# Save as GIF
gif_path = os.path.join(out_dir, "timelapse.gif")
images[0].save(
    gif_path,
    save_all=True,
    append_images=images[1:], 
    duration = 500,
    loop=0 
)  
