import geopandas as gpd
import pandas as pd
from pyproj import Transformer
import os 
import numpy as np
import torch.nn as nn
import torch
import functools
import time
import datetime
from typing import cast
from torch.utils.data import DataLoader
from torchgeo.datasets import RasterDataset, GeoDataset, stack_samples, unbind_samples, BoundingBox
from torchgeo.samplers import GridGeoSampler, RandomGeoSampler
from torchgeo.transforms import AugmentationSequential
import kornia.augmentation as K
import torchvision.transforms as T
import timm
import pickle
from collections import OrderedDict
from heapq import nsmallest
from shapely import Polygon
import rasterio
import re
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from rasterio.features import rasterize
from einops import rearrange

import warnings
warnings.filterwarnings("ignore")

from Prithvi_run_inference import MaskedAutoencoderViT
from utils_segm import ROIDataset, RoiGeoSampler, MultipleGridGeoSampler, RandomInsideRoiGeoSampler, polygon_to_bbox, do_train_cont, export_on_map, do_train_cont_classif, merge_tiles

def do_segm_training(
        img_dir = "D:/Phenologie/DL_Phenophases/data/Mbalmayo",  #"/lus/work/CT1/cin4566/htulet/data_DL/Mbalmayo", 
        shp_path = "D:/Phenologie/DL_Phenophases/data/Mbalmayo/Mbalmayo_cronws_2023_09_25.shp",  #"/lus/work/CT1/cin4566/htulet/data_DL/Mbalmayo/Mbalmayo_cronws_2023_09_25.shp", 
        pheno_labels_path = "D:/Phenologie/DL_Phenophases/data/Mbalmayo/labeling_file_Mbalmayo.xlsx",   #"/lus/work/CT1/cin4566/htulet/data_DL/Mbalmayo/labeling_file_Mbalmayo.xlsx",
        model_name = 'vit_base_patch14_dinov2',   #'vit_base_patch16_224_dino',
        batch_size = 5, 
        N_epochs = 50,
        ):
    os.chdir(os.path.dirname(img_dir))

    # Create a folder where results will be stored
    outdir = os.path.join(os.path.dirname(img_dir), 'outputs')
    if not os.path.exists(outdir):
        os.mkdir(outdir)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    """
    Chargement et gestion des données de Mbalmayo
    """
    #change lat long to EPSG:32632
    crs_transformer = Transformer.from_crs("EPSG:4326", "EPSG:32632")

    vector = gpd.read_file(shp_path)  
    vector = vector.loc[vector['geometry']!=None]
    vector.index = [i for i in range(len(vector))]
    for i in range(len(vector)) :
        if vector['geometry'][i].geom_type == 'MultiPolygon':
            vector['geometry'][i] = vector['geometry'][i].geoms[0]
    vector['geom_crowns'] = [shapes for shapes in vector.geometry]
    vector['geom_crowns'] = [Polygon([crs_transformer.transform(y, x) for x, y in poly.exterior.coords]) for poly in vector['geom_crowns']] 
    gdf = vector

    pheno_df = pd.read_excel(pheno_labels_path, sheet_name = 'Sheet1')
    df_cols = pheno_df.columns
    pheno_df.columns = list(df_cols[:9]) + [dt.replace('_', '')[4:] + dt.replace('_', '')[2:4] + dt.replace('_', '')[:2] for dt in df_cols[9:45]] + list(df_cols[45:])
    pheno_df = pheno_df.applymap(lambda x: x.replace(';', '') if type(x)==str else x)
    #pheno_df = pheno_df.loc[pheno_df[pheno_df.columns[68]].isin(['L', 'D', 'F'])]
    merged_df_full = pd.merge(gdf, pheno_df, how = 'inner', on = 'id')
    merged_df_full['bboxes'] = [polygon_to_bbox(geom) for geom in merged_df_full['geom_crowns']]


    merged_df_full = merged_df_full.loc[~merged_df_full['id'].isin([669])]

    dates = list(merged_df_full.columns[46:63])    #46:82
    img_globs = [f'Mbalmayo_{date}_Pheno_Mosa.tif' for date in dates]
    mask_paths = [f"{img_glob.split('.')[0]}_mask_LDF.tif" for img_glob in img_globs]

    dates_data_df = pd.DataFrame({'dates':dates, 'img':img_globs, 'mask':mask_paths})

    lab_to_val = {'L':1, 'D':2, 'F':3}
    
    print(merged_df_full.columns)
    

    """
    Création des datasest / dataloaders
    """
    
    torch.manual_seed(41)

    band_indices = None #[1]
    Nb_dates = 3
    targSize = 224
    tileSize = 112
    list_lab = []
    N_chan = Nb_dates   #len(band_indices)*Nb_dates
    proportion_to_remove = 0.9
    mean = [0.485*255]*N_chan
    std = [0.229*255]*N_chan

    transform = AugmentationSequential(T.Resize((targSize, targSize)),
                                    T.Normalize(mean=mean, std=std),
                                    K.RandomHorizontalFlip(p=0.5),
                                    K.RandomVerticalFlip(p=0.5),
                                    data_keys=["image"])
    train_dataloaders = []
    test_dataloaders = []

    class MultiDateRGBDataset(RasterDataset):
        is_image = True
        #filename_regex=r"\d{8}_ORTHO_aligned_global\.tif"
        #date_format = "%Y%m%d"
        
        def __init__(self, filepaths, band_indices=None, crs = None, res = None, transforms=None):

            super().__init__(paths=filepaths, crs=crs, res=res, transforms=transforms)

            self.paths = filepaths
            self.datasets = [rasterio.open(fp) for fp in filepaths]
            self.band_indices = band_indices if band_indices is not None else None


        def __getitem__(self, query):

            #sample = super().__getitem__(query)

            tiles = []
            for path in self.paths:
                tile = self._merge_files([path], query, self.band_indexes)
                if self.band_indices is not None : 
                    tile = tile[self.band_indices, :, :]
                tiles.append(tile)
            sample = {"crs": self.crs, "bbox": query}
            tiles = np.stack(tiles, axis=0)           # Shape: (num_dates, num_bands, tile_size, tile_size)
            shp = tiles.shape
            #tiles = tiles.reshape(shp[0]*shp[1], *shp[2:])         # Shape: (num_dates * num_bands, tile_size, tile_size)
            tiles = torch.tensor(tiles).to(self.dtype)
            sample["image"] = torch.einsum('tchw->cthw', tiles)

            if self.transforms is not None:
                sample = self.transforms(sample)
            
            return sample


    start = int(Nb_dates/2)
    end = len(dates_data_df) - int((Nb_dates-1)/2)
    for k in range(start, end):   
        
        filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]

        date = dates_data_df['dates'][k]
        print(date)

        sel_df = merged_df_full.loc[merged_df_full[date].isin(['L', 'D', 'F'])]
        #sel_df = sel_df.replace('D', 1).replace('L', 0)
        sel_df = sel_df[['geometry', 'bboxes', 'geom_crowns', date]]

        mask_path = os.path.join(img_dir, dates_data_df['mask'][k])

        if not os.path.exists(mask_path):
            raster = rasterio.open(os.path.join(img_dir, dates_data_df['img'][0]))      
            masks = np.zeros((raster.height, raster.width), dtype=np.uint8)
            print("len df : ", len(sel_df))
            for j in range(len(sel_df)):
                if j%10==0:
                    print(j)
                label = list(sel_df[date])[j]
                mask = rasterize(sel_df.iloc[[j]]['geom_crowns'], out_shape = raster.shape, transform = raster.transform, default_value=lab_to_val[label])
                masks = np.maximum(masks, mask.astype(np.uint8))

            meta = raster.meta.copy()
            meta['count'] = 1

            with rasterio.open(mask_path, 'w', **meta) as dst:
                dst.write(masks, 1)
                dst.close()


        #Undersampling of leaf crows
        leaf_rows = sel_df[sel_df[date]=='L']
        sel_df = sel_df.replace('D', 1).replace('L', 0).replace('F', 2)
        rows_to_remove = leaf_rows.sample(n = int(len(leaf_rows) * proportion_to_remove), random_state=0) 
        sel_df = sel_df.drop(rows_to_remove.index)
        sel_df.index = [k for k in range(len(sel_df))]

            
        img_dataset = MultiDateRGBDataset(filepaths, band_indices=band_indices)

        class CustomMaskDataset(RasterDataset):
            filename_glob=os.path.basename(mask_path)
            is_image = False

        mask_dataset = CustomMaskDataset(os.path.dirname(mask_path))
        dataset = img_dataset & mask_dataset
        
        dataset.transforms = transform

        #train_indexes, test_indexes = train_test_split(np.array([k for k in range(len(sel_df))]), test_size = test_prop)
        train_sampler = RandomInsideRoiGeoSampler(dataset, size=tileSize, length=len(sel_df), rois = sel_df['bboxes'])     #length=len(sel_df)
        test_sampler = RandomInsideRoiGeoSampler(dataset, size=tileSize, length=int(len(sel_df)/4), rois = sel_df['bboxes'])
        #train_sampler = RandomGeoSampler(dataset, size=tileSize, length=len(sel_df))
        #test_sampler = RandomGeoSampler(dataset, size=tileSize, length=int(len(sel_df)/4))

        train_dataloader = DataLoader(dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=stack_samples, shuffle=False)
        test_dataloader = DataLoader(dataset, batch_size=batch_size, sampler=test_sampler, collate_fn=stack_samples, shuffle=False)

        train_dataloaders.append(train_dataloader)
        test_dataloaders.append(test_dataloader)
    

    """
    Adding Paracou data
    """
    
    #img_dir_Par = "/lus/work/CT1/cin4566/htulet/data_DL/Paracou"
    #shp_path_Par = "/lus/work/CT1/cin4566/htulet/data_DL/Paracou/230511_species_id_full_buffer25m.shp"
    #pheno_labels_path_Par = "/lus/work/CT1/cin4566/htulet/data_DL/Paracou/Synthese_Pheno_20230724.xlsx"

    img_dir_Par = "D:/Phenologie/DL_Phenophases/data/Paracou"
    shp_path_Par = "D:/Phenologie/DL_Phenophases/data/Paracou/230511_species_id_full_buffer25m.shp"
    pheno_labels_path_Par = "D:/Phenologie/DL_Phenophases/data/Paracou/Synthese_Pheno_20230724.xlsx"

    vector_Par = gpd.read_file(shp_path_Par)   
    for i in range(len(vector_Par)) :
        if vector_Par['geometry'][i].geom_type == 'MultiPolygon':
            vector_Par['geometry'][i] = vector_Par['geometry'][i].geoms[0]
    vector_Par['geom_crowns'] = [Polygon(shapes[0]) for shapes in vector_Par.geometry.interiors]
    vector_Par['geom_buff'] = [shapes for shapes in vector_Par.geometry]
    gdf_Par = vector_Par

    pheno_df_Par = pd.read_excel(pheno_labels_path_Par, sheet_name = 'Series', skiprows=2)
    pheno_df_Par.rename(columns={f'{pheno_df_Par.columns[2]}' : 'fid_1'}, inplace=True)
    df_cols = pheno_df_Par.columns
    pheno_df_Par.columns = list(df_cols[:12]) + [dt.date() for dt in df_cols[12:]]
    pheno_df_Par = pheno_df_Par.applymap(lambda x: x.replace(';', '') if type(x)==str else x)
    merged_df_Par = pd.merge(gdf_Par, pheno_df_Par, how = 'inner', on = 'fid_1')
    merged_df_Par['bboxes'] = [polygon_to_bbox(geom) for geom in merged_df_Par['geom_crowns']]
    #merged_df_Par['bboxes2'] = [polygon_to_bbox(geom) for geom in merged_df_Par['geom_buff']]

    dates_Par = list(merged_df_Par.columns[15:80])
    img_globs_Par = [f"{str(date).replace('-', '')}_ORTHO_aligned_global.tif" for date in dates_Par]
    mask_paths_Par = [f"{img_glob.split('.')[0]}_mask_LDF.tif" for img_glob in img_globs_Par]

    dates_data_df_Par = pd.DataFrame({'dates':dates_Par, 'img':img_globs_Par, 'mask':mask_paths_Par})
    dates_data_df_Par = dates_data_df_Par[~dates_data_df_Par['dates'].isin([datetime.date(2021,5,17), datetime.date(2022,7,17)])]
    dates_data_df_Par.index = [i for i in range(len(dates_data_df_Par))]

    lab_to_val = dict({'L':1, 'D':2, 'F':3})


    start = int(Nb_dates/2)
    end = len(dates_data_df_Par) - int((Nb_dates-1)/2)
    for k in range(start, end):   
        
        filepaths = [os.path.join(img_dir_Par, dates_data_df_Par['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]

        date = dates_data_df_Par['dates'][k]
        print(date)

        sel_df = merged_df_Par.loc[merged_df_Par[date].isin(['L', 'D', 'F'])]
        #sel_df = sel_df.replace('D', 1).replace('L', 0)
        sel_df = sel_df[['geometry', 'bboxes', 'geom_crowns', date]]

        mask_path = os.path.join(img_dir_Par, dates_data_df_Par['mask'][k])

        if not os.path.exists(mask_path):
            raster = rasterio.open(os.path.join(img_dir_Par, dates_data_df_Par['img'][0]))      
            masks = np.zeros((raster.height, raster.width), dtype=np.uint8)
            print("len df : ", len(sel_df))
            for j in range(len(sel_df)):
                if j%10==0:
                    print(j)
                label = list(sel_df[date])[j]
                mask = rasterize(sel_df.iloc[[j]]['geom_crowns'], out_shape = raster.shape, transform = raster.transform, default_value=lab_to_val[label])
                masks = np.maximum(masks, mask.astype(np.uint8))

            meta = raster.meta.copy()
            meta['count'] = 1

            with rasterio.open(mask_path, 'w', **meta) as dst:
                dst.write(masks, 1)
                dst.close()

        #Undersampling of leaf crows
        leaf_rows = sel_df[sel_df[date]=='L']
        sel_df = sel_df.replace('D', 1).replace('L', 0).replace('F', 2)
        rows_to_remove = leaf_rows.sample(n = int(len(leaf_rows) * proportion_to_remove), random_state=0) 
        sel_df = sel_df.drop(rows_to_remove.index)
        sel_df.index = [k for k in range(len(sel_df))]
        list_lab += list(sel_df[date])
            
        img_dataset = MultiDateRGBDataset(filepaths, band_indices=band_indices)

        class CustomMaskDataset(RasterDataset):
            filename_glob=os.path.basename(mask_path)
            is_image = False

        mask_dataset = CustomMaskDataset(os.path.dirname(mask_path))
        dataset = img_dataset & mask_dataset
        
        dataset.transforms = transform

        #train_indexes, test_indexes = train_test_split(np.array([k for k in range(len(sel_df))]), test_size = test_prop)
        train_sampler = RandomInsideRoiGeoSampler(dataset, size=tileSize, length=len(sel_df), rois = sel_df['bboxes'])     #length=len(sel_df)
        test_sampler = RandomInsideRoiGeoSampler(dataset, size=tileSize, length=int(len(sel_df)/4), rois = sel_df['bboxes'])
        #train_sampler = RandomGeoSampler(dataset, size=tileSize, length=len(sel_df))
        #test_sampler = RandomGeoSampler(dataset, size=tileSize, length=int(len(sel_df)/4))

        train_dataloader = DataLoader(dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=stack_samples, shuffle=False)
        test_dataloader = DataLoader(dataset, batch_size=batch_size, sampler=test_sampler, collate_fn=stack_samples, shuffle=False)

        train_dataloaders.append(train_dataloader)
        test_dataloaders.append(test_dataloader)
    
    print("Class repartition : ", [(i, list_lab.count(i)) for i in np.unique(list_lab)])
    """
    Model definition
    """

    decoder_depth=8
    decoder_embed_dim=512
    decoder_num_heads=16
    depth=12
    embed_dim=768
    img_size=targSize
    in_chans=3
    num_frames=Nb_dates
    num_heads=12
    patch_size=16
    tubelet_size=1

    weights = torch.tensor([0.0001, 0.15, 0.40, 0.4499])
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
    
    state_dict = torch.load("D:/githubs/Prithvi-100M/Prithvi_100M.pt")
    del state_dict["pos_embed"]
    del state_dict["decoder_pos_embed"]
    del state_dict['patch_embed.proj.weight']
    del state_dict['patch_embed.proj.bias']
    del state_dict["decoder_pred.weight"]
    del state_dict["decoder_pred.bias"]

    backbone.load_state_dict(state_dict, strict=False)
    backbone.patch_embed.proj = nn.Conv3d(in_chans, embed_dim,
                kernel_size=(tubelet_size, patch_size, patch_size), stride=(tubelet_size, patch_size, patch_size))

    freeze_backbone=True
    if freeze_backbone:
        for name, param in backbone.named_parameters():
            param.requires_grad = name[:4]=="head"

    head = CustomHead(backbone, targSize=img_size, tileSize=tileSize, in_chans=in_chans, num_frames=num_frames, tubelet_size=tubelet_size, num_classes=num_classes)  
    for name, param in head.named_parameters():
        param.requires_grad = True

    model = MySegmentationModel(backbone, head)
    model.to(device)

    """
    Model training
    """
    train_name = "TempMAE_test"
    model_out_path = os.path.join(outdir, f"trained_model_{train_name}.pkl")

    print("weights : ", weights)
    loss_f = nn.CrossEntropyLoss(weight = weights.to(device))

    training_losses = []
    val_losses = []
    metrics = []
    N_epochs = 50
    print(len(train_dataloaders[0]))
    for i in range(N_epochs):
        print(f"\nEpoch {i+1}")
        res = do_train_cont(
                train_dataloaders[:], 
                test_dataloaders[:], 
                model=model, 
                loss_f=loss_f, 
                learning_rate=1e-4,
                TempMAE=True,
                )
        training_losses.append(res['train_loss'])
        val_losses.append(res['valid_loss'])
        metrics.append(res['metrics'])
        mod = res['model']
        torch.save(mod.state_dict(), model_out_path)   #mod.state_dict()
    final_model = res['model']
    bboxes = res['bboxes']
    og_labels = res["gt"]
    torch.save(final_model.state_dict(), model_out_path)
    with open(os.path.join(outdir, f"{train_name}_metrics.pkl"), "wb") as fp:
        pickle.dump(metrics, fp)
    plt.plot(np.arange(1, N_epochs+1, 1), np.array(training_losses), label = "Train loss")
    plt.plot(np.arange(1, N_epochs+1, 1), np.array(val_losses), label = "Validation loss")
    plt.legend()
    plt.savefig(os.path.join(outdir, f"training_loss_{train_name}.png"))


def inference(img_dir, img_glob, out_path, model, targSize = 224, batch_size = 32, N_chan = 3):           #ONE IMG AT A TIME

    mean = [0.485*255]*N_chan
    std = [0.229*255]*N_chan
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    class CustomDataset(RasterDataset):
        filename_glob = img_glob

    inf_dataset = CustomDataset(img_dir, transforms = AugmentationSequential(T.Resize((targSize, targSize)), data_keys=["image"]))           
    inf_dataset.filename_glob = img_glob
    bb = inf_dataset.index.bounds
    print(bb)
    #roi = BoundingBox(bb[0], bb[1], bb[2], bb[3], bb[4], bb[5])
    #roi = merged_df_full.loc[merged_df_full[selected_date].isin(['D'])].dropna(subset=[selected_date])['bboxes'])

    torch.manual_seed(10)

    #sampler = RoiGeoSampler(dataset, rois = roi)
    #sampler = MultipleGridGeoSampler(inf_dataset, size=112, stride=112, roi_bounds = roi)
    #sampler = RandomInsideRoiGeoSampler(dataset, size = targSize, length=10, rois=roi)
    sampler = GridGeoSampler(inf_dataset, size = targSize, stride = targSize)

    dataloader = DataLoader(
            inf_dataset, 
            sampler=sampler, 
            collate_fn=stack_samples, 
            shuffle=False, 
            batch_size = batch_size)

    N = len(dataloader)
    
    bboxes = []
    labels = []
    classes = []
    i=0
    for batch in dataloader:
        print(f"{i/N:.2%}", end="\r")

        images = batch['image']

        norm = T.Normalize(mean=mean, std=std)
        images = norm(images)
        if len(images.shape) > 4: # transforms can create a false dim ?
            images = images.squeeze(1)
        batch_bboxes = batch['bbox']
        #print(list(batch_bboxes[0]))
        images = images.type(torch.float32)
        images = torch.nan_to_num(images, nan=0)
        images = images.to(device)
        
        do_forward = True
        
        if do_forward:
            bboxes.extend(batch_bboxes)

            with torch.no_grad():
                preds = model(images).argmax(1)
                label = preds.detach().cpu().numpy()
                label = label.astype('int8')
                labels.extend(label)
                
                for lab in label:
                    classes.append(np.argmax(np.bincount(lab.flatten())))

                del label
                del batch_bboxes

        i+=1
    
    map_preds, map_bboxes, map_classes = labels, bboxes, classes

    og_img = rasterio.open(os.path.join(img_dir, img_glob))
    meta_og_img = og_img.meta.copy()
    meta_og_img['count']=1

    merged_raster = merge_tiles(map_preds, map_bboxes, meta_og_img)
    #output_path = 'merged_raster.tif'
    with rasterio.open(out_path, 'w', **meta_og_img) as dst:
        dst.write(merged_raster, 1)

do_segm_training()

#inference("/lus/work/CT1/cin4566/htulet/data_DL/Mbalmayo", "20210726_ORTHO_aligned_global.tif", "/lus/work/CT1/cin4566/htulet/pheno_DL_raster_outputs/merged_raster_20210726_ORTHO.tif")