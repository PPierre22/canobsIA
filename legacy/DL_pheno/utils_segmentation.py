import numpy as np
from rasterio import Affine
import os
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torchgeo.datasets import RasterDataset, BoundingBox
from einops import rearrange
import rasterio
import kornia.augmentation as K
from torch.optim import Adam
from sklearn.metrics import classification_report, confusion_matrix
from torchmetrics import JaccardIndex
from shapely import Polygon
from tqdm import tqdm
from collections import defaultdict

"""
Datasets and model architectures
"""
class MultiDateRGBDataset(RasterDataset):
    is_image = True
    
    def __init__(self, filepaths, band_indices=None, crs = None, res = None, transforms=None, sep_dates=False):

        super().__init__(paths=[filepaths[0]], crs=crs, res=res, transforms=transforms)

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
            if self.transforms is not None:
                sample = self.transforms(sample)

        else:
            tiles = torch.tensor(tiles).to(self.dtype)
            #sample["image"] = torch.einsum('tchw->cthw', tiles)
            sample["image"] = tiles
            #print(sample['image'].shape)
            if self.transforms is not None:
                sample = self.transforms(sample)
            #print(sample['image'].shape)
            #sample["image"] = torch.einsum('tchw->cthw', sample['image'])
        return sample  
    

class MultiDateROIDataset(RasterDataset):
    is_image = True
    
    def __init__(self, filepaths, gdf, target_var, band_indices=None, crs = None, res = None, transforms=None, sep_dates=False):

        super().__init__(paths=[filepaths[0]], crs=crs, res=res, transforms=transforms)

        self.paths = filepaths
        self.datasets = [rasterio.open(fp) for fp in filepaths]
        self.band_indices = band_indices if band_indices is not None else None
        self.sep_dates = sep_dates
        self.gdf = gdf
        self.target_var = target_var

    def __getitem__(self, query):
        gt = list(self.gdf.loc[self.gdf['bboxes']==query][self.target_var])[0]
        #gt = self.gdf.iloc[idx][self.target_var]
        tiles = []
        for path in self.paths:
            tile = self._merge_files([path], query, self.band_indexes)
            if self.band_indices is not None : 
                tile = tile[self.band_indices, :, :]
            tiles.append(tile)
        sample = {"crs": self.crs, "bbox": query, "gt": gt}
        tiles = np.stack(tiles, axis=0)  # Shape: (num_dates, num_bands, tile_size, tile_size)
        if not self.sep_dates :
            shp = tiles.shape
            tiles = tiles.reshape(shp[0]*shp[1], *shp[2:]) # Shape: (num_dates * num_bands, tile_size, tile_size)
            sample['image'] = torch.tensor(tiles).to(self.dtype)
            if self.transforms is not None:
                sample = self.transforms(sample)

        else:
            tiles = torch.tensor(tiles).to(self.dtype)
            #sample["image"] = torch.einsum('tchw->cthw', tiles)
            sample["image"] = tiles
            #print(sample['image'].shape)
            if self.transforms is not None:
                sample = self.transforms(sample)
            #print(sample['image'].shape)
            #sample["image"] = torch.einsum('tchw->cthw', sample['image'])
        return sample  



class MySegmentationModel(nn.Module):
    def __init__(self, transformer_backbone, seg_head, DOFA = False, dinov3 = False, wavelengths = None):
        super(MySegmentationModel, self).__init__()
        self.transformer_backbone = transformer_backbone
        self.segmentation_head = seg_head
        self.DOFA = DOFA
        self.dinov3 = dinov3
        self.wavelengths = wavelengths
        
    def forward(self, x):
        if self.DOFA:
            features = self.transformer_backbone.forward_features(x, wave_list=self.wavelengths)
        elif self.dinov3:
            features = self.transformer_backbone.forward_features(x)['x_norm_patchtokens']
        else:
            features = self.transformer_backbone.forward_features(x)
        output = self.segmentation_head(features)
        
        return output   

class SegmHeadv2(nn.Module):
    def __init__(self, patch_size, targSize, tileSize, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.targSize = targSize
        self.tileSize = tileSize
        self.linear1 = nn.Linear(768, 14*14*num_classes)        
        self.linear2 = nn.Linear(targSize**2, tileSize**2)

    def forward(self, x):
        p = self.patch_size
        num_p = self.targSize // p
        x = self.linear1(x[:, 1:, :])
        x = rearrange(x, 'b (h w) (p q N) -> b N (h p w q)', h=num_p, w=num_p, p=p, q=p, N=self.num_classes)  
        x = self.linear2(x)
        x = rearrange(x, 'b N (wTile hTile) -> b N wTile hTile', wTile=self.tileSize, hTile=self.tileSize, N=self.num_classes)
        return x

class SegmHead(nn.Module):
    def __init__(self, tile_size, patch_size, embed_size, num_classes, dinov3=False):
        super().__init__()
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.projection = nn.Linear(embed_size, patch_size * patch_size * num_classes)      # after : num_patchs * logits d'un patch 1 dim (on garde la location des patchs)
        self.fold = nn.Fold(output_size=(tile_size, tile_size), kernel_size=patch_size, stride=patch_size)
        self.dinov3 = dinov3
    
    def forward(self, x):
        x = self.projection(x)
        x = x.permute(0, 2, 1)
        if self.dinov3:
            x = self.fold(x)
        else:
            x = self.fold(x[:, :, 1:])    #we get rid of the cls_token
        return x

class PrithviHead(nn.Module):
    def __init__(self, backbone, in_chans, targSize, tileSize, num_t, tubelet_size, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = backbone
        self.tileSize = tileSize
        self.linear1 = nn.Linear(tubelet_size*num_t*in_chans, num_classes)         # Nb total canaux, num_classes
        self.linear2 = nn.Linear(targSize**2, tileSize**2)

    def forward(self, x):
        p = self.backbone.patch_embed.patch_size[0]
        num_p = self.backbone.patch_embed.img_size[0] // p
        tub = self.backbone.patch_embed.tubelet_size 
        x = rearrange(x, 'b (t h w) (tub p q c) -> b (h p) (w q) (c t tub)', h=num_p, w=num_p, tub=tub, p=p, q=p)   # (Nb total patchs, embed_size)  => (hauteur tot, largeur tot, Nb total canaux)
        x = self.linear1(x)
        x = rearrange(x, 'b (h p) (w q) N -> b N (h p w q)', h=num_p, w=num_p, p=p, q=p, N=self.num_classes)            #   => N classes 
        x = self.linear2(x)
        x = rearrange(x, 'b N (wTile hTile) -> b N wTile hTile', wTile=self.tileSize, hTile=self.tileSize, N=self.num_classes)
        return x

class PrithviHeadv2(nn.Module):
    def __init__(self, num_frames, embed_size, tile_size, patch_size, num_classes):
        super().__init__()
        self.embed_size = embed_size
        self.num_frames=num_frames
        self.tile_size = tile_size
        self.num_classes = num_classes
        self.projection = nn.Linear(embed_size*num_frames, patch_size * patch_size * num_classes)      # after : num_patchs * logits d'un patch 1 dim (on garde la location des patchs)
        self.fold = nn.Fold(output_size=(tile_size, tile_size), kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = rearrange(x, 'b (t A) emb -> b A (t emb)', emb=self.embed_size, t=self.num_frames)
        x = self.projection(x)
        x = x.permute(0, 2, 1)
        x = self.fold(x)
        return x
    
class PrithviHeadv3(nn.Module):         # works if you use decoder with embed_dim = 1536
    def __init__(self, backbone, in_chans, targSize, tileSize, num_t, tubelet_size, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = backbone
        self.tileSize = tileSize
        self.p = self.backbone.patch_embed.patch_size[0]
        self.num_p = self.backbone.patch_embed.img_size[0] // self.p
        self.tub = self.backbone.patch_embed.tubelet_size
        self.linear1 = nn.Linear(tubelet_size*num_t*in_chans, num_classes)         # Nb total canaux, num_classes
        self.linear2 = nn.Linear(self.p**2, (self.tileSize//self.num_p)**2)

    def forward(self, x):
        x = rearrange(x, 'b (t h w) (tub p q c) -> b (h w) (p q) (c t tub)', h=self.num_p, w=self.num_p, tub=self.tub, p=self.p, q=self.p)   # (Nb total patchs, embed_size)  => (hauteur tot, largeur tot, Nb total canaux)
        x = self.linear1(x)
        x = rearrange(x, 'b (h w) (p q) N -> b N (h w) (p q)', h=self.num_p, w=self.num_p, p=self.p, q=self.p, N=self.num_classes)            #   => N classes 
        x = self.linear2(x)
        x = rearrange(x, 'b N (h w) (pTile qTile) -> b N (h pTile) (w qTile)', h=self.num_p, w=self.num_p, pTile=self.tileSize//self.num_p, qTile=self.tileSize//self.num_p, N=self.num_classes)
        return x

class PrithviHeadv4(nn.Module): 
    def __init__(self, backbone, tileSize, num_t, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = backbone
        self.tileSize = tileSize
        self.p = self.backbone.patch_embed.patch_size[0]
        self.num_p = self.backbone.patch_embed.img_size[0] // self.p
        embed_size = backbone.patch_embed.proj.out_channels
        self.linear1 = nn.Linear(int(num_t * embed_size / (self.p)**2), num_classes)         # Nb total canaux, num_classes
        #self.linear2 = nn.Linear(self.p**2, (self.tileSize//self.num_p)**2)

    def forward(self, x):

        x = rearrange(x, 'b (t h w) (p q A) -> b (h w) (p q) (t A)', h=self.num_p, w=self.num_p, p=self.p, q=self.p)   # (Nb total patchs, embed_size)  => (hauteur tot, largeur tot, Nb total canaux)
        x = self.linear1(x)
        x = rearrange(x, 'b (h w) (p q) N -> b N (h w) (p q)', h=self.num_p, w=self.num_p, p=self.p, q=self.p, N=self.num_classes)            #   => N classes 
        #x = self.linear2(x)
        x = rearrange(x, 'b N (h w) (pTile qTile) -> b N (h pTile) (w qTile)', h=self.num_p, w=self.num_p, pTile=self.tileSize//self.num_p, qTile=self.tileSize//self.num_p, N=self.num_classes)
        return x
    

class PrithviSegmModel(nn.Module):
    def __init__(self, backbone, seg_head):
        super().__init__()
        self.backbone = backbone
        self.segmentation_head = seg_head

    def forward(self, x, mask_ratio=0.0):
        loss, features, mask = self.backbone(x, mask_ratio)
        logits = self.segmentation_head(features)

        return loss, logits, mask
    
class PrithviSegmModelv2(nn.Module):
    def __init__(self, backbone, seg_head):
        super().__init__()
        self.backbone = backbone
        self.segmentation_head = seg_head

    def forward(self, x):
        latent, mask, ids_restore = self.backbone.forward_encoder(x, mask_ratio=0.0)
        latent = latent[:, 1:, :]                             
        latent = torch.gather(latent, 1, ids_restore.unsqueeze(-1).expand(-1, -1, latent.shape[-1]))  
        return mask, self.segmentation_head(latent), mask

"""
General utils
"""
class DictTransform(nn.Module):
    def __init__(self, transforms):
        super().__init__()
        self.transforms = transforms

    def forward(self, sample):
        sample['image'] = self.transforms(sample['image'])
        return sample
        
def intersects_with_img(roi, file_list):
    res = False
    for file in file_list:
        with rasterio.open(file) as ds :
            tf = ds.meta.copy()['transform']
            bounds = (tf[2], ds.width*tf[0]+tf[2], ds.height*tf[4]+tf[5], tf[5])
            if (roi.minx>bounds[0]) & (roi.miny>bounds[2]) & (roi.maxx<bounds[1]) & (roi.maxy<bounds[3]):
                res = True
                break      
    return res


def calculate_iou(predictions, labels, classes):
   
    intersections = defaultdict(int)
    unions = defaultdict(int)
    
    for cls in classes:
        # Create binary masks for the current class
        pred_mask = (predictions == cls)
        label_mask = (labels == cls)
        
        # Calculate intersection and union
        intersection = np.logical_and(pred_mask, label_mask).sum()
        union = np.logical_or(pred_mask, label_mask).sum()
        
        intersections[cls] = intersection
        unions[cls] = union
    
    # Calculate IoU for each class
    iou_per_class = {}
    for cls in classes:
        if unions[cls] == 0:
            iou_per_class[cls] = float('nan')  # Avoid division by zero
        else:
            iou_per_class[cls] = intersections[cls] / unions[cls]
    
    return iou_per_class

def create_bbox_shp(long0, lat0, lat1, long1):
    return Polygon([[long0, lat0], [long1, lat0], [long1, lat1], [long0, lat1]])

def polygon_to_bbox(polygon, buffer=None):
    bounds = list(polygon.bounds)
    if buffer is not None:
        if not isinstance(buffer, tuple):
            buffer = (buffer, buffer)
        buffx, buffy = buffer
        bounds[0]-=buffx
        bounds[1]-=buffy
        bounds[2]+=buffx
        bounds[3]+=buffy
    bounds[1], bounds[2] = bounds[2], bounds[1]
    return BoundingBox(*bounds, 0.0, 9.223372036854776e+18)

class MultiChannelColorJitter(nn.Module):
    def __init__(self, brightness=0.0, contrast=0.0, saturation=0.0, hue=0.0, p=1.0):
        super(MultiChannelColorJitter, self).__init__()
        self.color_jitter = K.ColorJitter(brightness, contrast, saturation, hue, p=p)

    def forward(self, img):
        assert img.shape[-3] % 3 == 0, "Number of channels must be a multiple of 3"

        chunks = torch.chunk(img, img.shape[-3] // 3, dim=-3)
        transformed_chunks = [self.color_jitter(chunk) for chunk in chunks]

        transformed_img = torch.cat(transformed_chunks, dim=-3)
        return transformed_img
    
"""
Training utils
"""
def do_train_cont(
        train_dataloader, 
        test_dataloader, 
        model,
        loss_f, 
        learning_rate = 1e-5,
        target_variable='C_id',
        Prithvi = False,
        ):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = Adam(model.parameters(), lr=learning_rate)
    train_loss = 0
    valid_loss = 0
    max_dim = 5 if Prithvi else 4
    model.train()
    j = 0
    for loader in tqdm(train_dataloader):
        j+=1
        print(j)
        print(loader.dataset.datasets[0].paths)
        for batch in loader:
            bboxes = batch['bbox']
            imgs_tensor = batch['image']
            #print("entrée : ", imgs_tensor.shape)
            imgs_tensor = imgs_tensor.type(torch.float32)
            labels = torch.tensor(batch['mask'], dtype = torch.int64)[:, 0]
            if len(imgs_tensor.shape) > max_dim:
                ## data aug with kornia may create empty dim ?
                imgs_tensor = imgs_tensor.squeeze(1)
            if Prithvi:
                imgs_tensor = torch.einsum('btchw->bcthw', imgs_tensor)
            do_forward = True
            #imgs_tensor, bboxes, labels, is_non_empty = remove_black_tiles(imgs_tensor, bboxes, labels)
            is_non_empty = True
            if is_non_empty == False:
                do_forward = False
            if do_forward:
                imgs_tensor = torch.nan_to_num(imgs_tensor, nan=0)
                if Prithvi:
                    _, output, _ = model(imgs_tensor.to(device))
                else:
                    output = model(imgs_tensor.to(device))
                loss = loss_f(output.type(torch.float32).to(device), labels.to(device))
                if torch.isnan(loss).item():
                    if len(train_loss)>0:
                        train_loss.append(train_loss[-1])
                else:
                    train_loss += loss.item()

                # Backpropagation
                optimizer.zero_grad()
                #loss.requires_grad = True
                loss.backward()
                optimizer.step()
    len_train = len(train_dataloader)*loader.batch_size*len(loader)

    list_y_pred_val = []
    list_y_val = []
    list_bbox = []

    model.eval()
    for loader in tqdm(test_dataloader):
        for batch in loader:
            bboxes = batch['bbox']
            imgs_tensor = batch['image']
            labels = torch.tensor(batch['mask'], dtype = torch.int64)[:, 0]
            b_size_test = imgs_tensor.shape[0]
            ## data aug with kornia may create empty dim ?
            if len(imgs_tensor.shape) > max_dim:
                imgs_tensor = imgs_tensor.squeeze(1)
            do_forward = True
            #imgs_tensor, bboxes, labels, is_non_empty = remove_black_tiles(imgs_tensor, bboxes, labels)
            if is_non_empty == False:
                do_forward = False

            if do_forward:
                imgs_tensor = torch.nan_to_num(imgs_tensor, nan=0)
                with torch.no_grad():
                    if Prithvi:
                        _, preds, _ = model(imgs_tensor.to(device))
                    else:
                        preds = model(imgs_tensor.to(device))
                    list_y_pred_val += list(torch.flatten(preds.argmax(1)).detach().cpu().numpy())
                    list_y_val += list(torch.flatten(labels).numpy())
                    list_bbox += bboxes
                    loss = loss_f(preds.type(torch.float32), labels.to(device))

                    if torch.isnan(loss).item():
                        if len(valid_loss)>0:
                            valid_loss.append(valid_loss[-1])
                    else:
                        valid_loss += loss.item()

    len_val = len(test_dataloader)*loader.batch_size*len(loader)
    print("Train len : ", len_train)
    print("Val len : ", len_val)
    train_loss /= len_train
    valid_loss /= len_val
    print(f"Avg loss Train: {train_loss:>4f} \t Avg loss Validation: {valid_loss:>4f}")
     
    print(classification_report(list_y_val, list_y_pred_val, labels=np.unique(list_y_val)))
    print(confusion_matrix(list_y_val, list_y_pred_val, labels=np.unique(list_y_val)))
    jacquard = JaccardIndex(task="multiclass", num_classes=np.unique(list_y_val).shape[0])
    print("IOU : ", jacquard(torch.tensor(list_y_val), torch.tensor(list_y_pred_val)))
    print("IOU by class : ", calculate_iou(list_y_pred_val, list_y_val, np.unique(list_y_val)))

    out_dict = {
            'model' : model,
            'train_loss' : train_loss,
            'valid_loss' : valid_loss,
            'predictions' : list_y_pred_val,
            'gt' : list_y_val,
            'bboxes':list_bbox,
            'metrics':classification_report(list_y_val, list_y_pred_val, labels=np.unique(list_y_val), output_dict=True)
            }
    return out_dict

def do_train_cont_classif(
        train_dataloader, 
        test_dataloader, 
        model,
        loss_f, 
        learning_rate = 1e-5,
        target_variable='C_id',
        Prithvi = False,
        ):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = Adam(model.parameters(), lr=learning_rate)
    train_loss = 0
    valid_loss = 0
    max_dim = 5 if Prithvi else 4
    model.train()
    j = 0
    for loader in train_dataloader:
        j+=1
        print(j)
        print(loader.dataset.paths)
        for batch in loader:
            bboxes = batch['bbox']
            imgs_tensor = batch['image']
            imgs_tensor = imgs_tensor.type(torch.float32)
            labels = torch.tensor(batch['gt'], dtype = torch.int8)
            if len(imgs_tensor.shape) > max_dim:
                ## data aug with kornia may create empty dim ?
                imgs_tensor = imgs_tensor.squeeze(1)
            if Prithvi:
                imgs_tensor = torch.einsum('btchw->bcthw', imgs_tensor)
            do_forward = True
            #imgs_tensor, bboxes, labels, is_non_empty = remove_black_tiles(imgs_tensor, bboxes, labels)
            is_non_empty = True
            if is_non_empty == False:
                do_forward = False
            if do_forward:
                imgs_tensor = torch.nan_to_num(imgs_tensor, nan=0)
                if Prithvi:
                    _, output, _ = model(imgs_tensor.to(device))
                else:
                    output = model(imgs_tensor.to(device))
                loss = loss_f(output.float().to(device), labels.long().to(device))
                if torch.isnan(loss).item():
                    if len(train_loss)>0:
                        train_loss.append(train_loss[-1])
                else:
                    train_loss += loss.item()

                # Backpropagation
                optimizer.zero_grad()
                #loss.requires_grad = True
                loss.backward()
                optimizer.step()
    len_train = len(train_dataloader)*loader.batch_size*len(loader)

    list_y_pred_val = []
    list_y_val = []
    list_bbox = []

    model.eval()
    for loader in test_dataloader:
        for batch in loader:
            bboxes = batch['bbox']
            imgs_tensor = batch['image']
            labels = torch.tensor(batch['gt'], dtype = torch.int8)
            b_size_test = imgs_tensor.shape[0]
            ## data aug with kornia may create empty dim ?
            if len(imgs_tensor.shape) > max_dim:
                imgs_tensor = imgs_tensor.squeeze(1)
            do_forward = True
            #imgs_tensor, bboxes, labels, is_non_empty = remove_black_tiles(imgs_tensor, bboxes, labels)
            if is_non_empty == False:
                do_forward = False

            if do_forward:
                imgs_tensor = torch.nan_to_num(imgs_tensor, nan=0)
                with torch.no_grad():
                    if Prithvi:
                        _, preds, _ = model(imgs_tensor.to(device))
                    else:
                        preds = model(imgs_tensor.to(device))
                    list_y_pred_val += list(torch.flatten(preds.argmax(1)).detach().cpu().numpy())
                    list_y_val += list(torch.flatten(labels).numpy())
                    list_bbox += bboxes
                    loss = loss_f(preds.float(), labels.long().to(device))

                    if torch.isnan(loss).item():
                        if len(valid_loss)>0:
                            valid_loss.append(valid_loss[-1])
                    else:
                        valid_loss += loss.item()

    len_val = len(test_dataloader)*loader.batch_size*len(loader)
    print("Train len : ", len_train)
    print("Val len : ", len_val)
    train_loss /= len_train
    valid_loss /= len_val
    print(f"Avg loss Train: {train_loss:>4f} \t Avg loss Validation: {valid_loss:>4f}")
     
    print(classification_report(list_y_val, list_y_pred_val, labels=np.unique(list_y_val)))
    print(confusion_matrix(list_y_val, list_y_pred_val, labels=np.unique(list_y_val)))
    jacquard = JaccardIndex(task="multiclass", num_classes=np.unique(list_y_val).shape[0])
    print("IOU : ", jacquard(torch.tensor(list_y_val), torch.tensor(list_y_pred_val)))
    print("IOU by class : ", calculate_iou(list_y_pred_val, list_y_val, np.unique(list_y_val)))

    out_dict = {
            'model' : model,
            'train_loss' : train_loss,
            'valid_loss' : valid_loss,
            'predictions' : list_y_pred_val,
            'gt' : list_y_val,
            'bboxes':list_bbox,
            'metrics':classification_report(list_y_val, list_y_pred_val, labels=np.unique(list_y_val), output_dict=True)
            }
    return out_dict

"""
Inference utils
"""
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
