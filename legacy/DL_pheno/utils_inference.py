import numpy as np
from rasterio import Affine
import os
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torchgeo.datasets import RasterDataset
from einops import rearrange
import rasterio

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


#Create timelapse gif
def timelapse_gif(out_dir):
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


class MultiDateRGBDataset(RasterDataset):
    is_image = True
    
    def __init__(self, filepaths, band_indices=None, crs = None, res = None, transforms=None, sep_dates=False):

        super().__init__(paths=filepaths, crs=crs, res=res, transforms=transforms)

        self.paths = filepaths
        self.datasets = [rasterio.open(fp) for fp in filepaths]
        self.band_indices = band_indices if band_indices is not None else None
        self.sep_dates = sep_dates

    def __getitem__(self, query):
        tiles = []
        for path in self.paths:
            tile = self._merge_files([path], query, self.band_indexes)
            if self.band_indices is not None : 
                tile = tile[self.band_indices, :, :]
            tiles.append(tile)
        sample = {"crs": self.crs, "bbox": query}
        tiles = np.stack(tiles, axis=0)  # Shape: (num_dates, num_bands, tile_size, tile_size)
        if not self.sep_dates :
            shp = tiles.shape
            tiles = tiles.reshape(shp[0]*shp[1], *shp[2:]) # Shape: (num_dates * num_bands, tile_size, tile_size)
            sample['image'] = torch.tensor(tiles).to(self.dtype)

        else:
            tiles = torch.tensor(tiles).to(self.dtype)
            sample["image"] = torch.einsum('tchw->cthw', tiles)
            
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample  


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
        x = self.fold(x[:, :, 1:])    #we get rid of the cls_token
        return x