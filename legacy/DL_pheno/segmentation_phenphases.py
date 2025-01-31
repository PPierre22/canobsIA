import geopandas as gpd
import pandas as pd
from pyproj import Transformer
import os 
import numpy as np
import torch.nn as nn
import torch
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
from shapely import Polygon
import rasterio
import re
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from rasterio.features import rasterize

import warnings
warnings.filterwarnings("ignore")
from DOFA.models_dwv import vit_base_patch16
from samplers import RandomInsideRoiGeoSampler, RoiGeoSampler, MultipleGridGeoSampler
from utils_segm import ROIDataset, polygon_to_bbox, do_train_cont, export_on_map, do_train_cont_classif, merge_tiles

def load_config(file_path):
    with open(file_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default = "config.yaml")
args = parser.parse_args()


if __name__ == '__main__':
   
    config = load_config(args.config)
    torch.manual_seed(config['training']['seed'])
    
    batch_size = 32 
    N_epochs = 50

    model = config['model']['architecture']

    assert model in ['dinov2', 'Prithvi', 'DOFA']
    img_dir = config['data']['img_dir']     #"data/Paracou"

    if model == 'dinov2':
        model_name = 'vit_base_patch14_dinov2'

    shp_path = config['data']['shp_path']       #"data/Paracou/230511_species_id_full_buffer25m.shp"

    pheno_path = config['data']['pheno_path']          # "data/Paracou/Synthese_Pheno_20230724.xlsx"

    out_dir = config['data']['output_dir']         #"data/outputs/rasters/small_zone_all_Paracou_dates_DOFA_stride14"

    band_indices = config['data']['band_indices']
    num_classes = config['model']["num_classes"] + 1            # +1 for background class
    N_chan = config['data']['N_chan']
    Nb_dates = config['data']['N_dates']
    sep_dates = False

    os.chdir(os.path.dirname(img_dir))

    # Create a folder where results will be stored
    outdir = os.path.join(os.path.dirname(img_dir), 'outputs')
    if not os.path.exists(outdir):
        os.mkdir(outdir)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    DOFA = True
    wavelengths = [0.665, 0.56, 0.49]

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

    pheno_df = pd.read_excel(pheno_path, sheet_name = 'Sheet1')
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

    band_indices = [1]
    if not DOFA : 
        targSize = 518
        tileSize = 74
    else:
        targSize = 224
        tileSize = 112
    batch_size = 5
    list_lab = []
    test_prop = 0.2
    N_chan = len(band_indices)*Nb_dates
    proportion_to_remove = 0.0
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
            tiles = np.stack(tiles, axis=0)  # Shape: (num_dates, num_bands, tile_size, tile_size)
            shp = tiles.shape
            tiles = tiles.reshape(shp[0]*shp[1], *shp[2:]) # Shape: (num_dates * num_bands, tile_size, tile_size)

            #print([tile.shape for tile in tiles])

            sample["image"] = torch.tensor(tiles).to(self.dtype)

            if self.transforms is not None:
                sample = self.transforms(sample)
            
            return sample


    start = int(Nb_dates/2)
    end = len(dates_data_df) - int((Nb_dates-1)/2)
    for k in range(start, end):   
        
        filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]
        print(filepaths)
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

        train_indexes, test_indexes = train_test_split(np.array([k for k in range(len(sel_df))]), test_size = test_prop)
        train_sampler = RandomInsideRoiGeoSampler(dataset, size=tileSize, length=int(1.25 * len(sel_df)*(1-test_prop)), rois = sel_df['bboxes'][train_indexes])     #length=len(sel_df)
        test_sampler = RandomInsideRoiGeoSampler(dataset, size=tileSize, length=int(1.25 * len(sel_df)*test_prop), rois = sel_df['bboxes'][test_indexes])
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
    #pheno_path_Par = "/lus/work/CT1/cin4566/htulet/data_DL/Paracou/Synthese_Pheno_20230724.xlsx"

    img_dir_Par = "Z:/users/HadrienTulet/DL_pheno/data/Paracou"
    shp_path_Par = "Z:/users/HadrienTulet/DL_pheno/data/Paracou/230511_species_id_full_buffer25m.shp"
    pheno_path_Par = "Z:/users/HadrienTulet/DL_pheno/data/Paracou/Synthese_Pheno_20230724.xlsx"

    vector_Par = gpd.read_file(shp_path_Par)   
    for i in range(len(vector_Par)) :
        if vector_Par['geometry'][i].geom_type == 'MultiPolygon':
            vector_Par['geometry'][i] = vector_Par['geometry'][i].geoms[0]
    vector_Par['geom_crowns'] = [Polygon(shapes[0]) for shapes in vector_Par.geometry.interiors]
    vector_Par['geom_buff'] = [shapes for shapes in vector_Par.geometry]
    gdf_Par = vector_Par

    pheno_df_Par = pd.read_excel(pheno_path_Par, sheet_name = 'Series', skiprows=2)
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

        train_indexes, test_indexes = train_test_split(np.array([k for k in range(len(sel_df))]), test_size = test_prop)
        train_sampler = RandomInsideRoiGeoSampler(dataset, size=tileSize, length=int(1.25 * len(sel_df)*(1-test_prop)), rois = sel_df['bboxes'][train_indexes])     #length=len(sel_df)
        test_sampler = RandomInsideRoiGeoSampler(dataset, size=tileSize, length=int(1.25 * len(sel_df)*test_prop), rois = sel_df['bboxes'][test_indexes])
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
            #print("x bef : ", x.shape)
            x = self.projection(x)
            #print("x after linear : ", x.shape)
            x = x.permute(0, 2, 1)
            #print("x after permute : ", x.shape)
            x = self.fold(x[:, :, 1:])    #we get rid off the cls_token
            #print("x after fold : ", x.shape)
            return x

      #pretrained=False
    #model = timm.create_model('vit_base_patch14_dinov2', pretrained=True, num_classes=2)
    #d = torch.load("/lus/work/CT1/cin4566/htulet/data_DL/pretrained_mod/dino_vitbase16_pretrain.pth")
    #d = torch.load("Z:/users/HadrienTulet/DL_pheno/data/outputs/trained_model_LFD_both_sites_dinov2.pkl")
    #d2 = OrderedDict([(k[9:], v) for k, v in d.items() if ('backbone' in k)])
    #model_backbone.load_state_dict(d, strict=False)
    
    if not DOFA:
        model_backbone = timm.create_model(model_name, pretrained=True)
        model_backbone.patch_embed.proj = nn.Conv2d(N_chan, 768,
                    kernel_size=(14, 14), stride=(14, 14))              #kernel_size=(16, 16), stride=(16, 16)
        model_backbone.head = nn.Identity()

    else:
        check_point = torch.load('../DOFA/checkpoints/DOFA_ViT_base_e100.pth')
        model_backbone = vit_base_patch16(global_pool=False, img_size=224)
        #check_point['pos_embed'] = vit_model.pos_embed
        model_backbone.load_state_dict(check_point, strict=False)
        # missing_keys=['fc_norm.weight', 'fc_norm.bias', 'head.weight', 'head.bias'], unexpected_keys=['mask_token', 'norm.weight', 'norm.bias', 'projector.weight', 'projector.bias']

    freeze_backbone=True
    if freeze_backbone:
        for name, param in model_backbone.named_parameters():
            param.requires_grad = name[:4]=="head"
                

    if not DOFA:
        head = SegmHead(74, 2, 768, 4)  #SegmHead(112, 8, 768, 4) 
        for name, param in head.named_parameters():
            param.requires_grad = True
        model = MySegmentationModel(model_backbone, head)

    else:
        head = SegmHead(112, 8, 768, 4) 
        for name, param in head.named_parameters():
            param.requires_grad = True
        model = MySegmentationModel(model_backbone, head, DOFA=True, wavelengths=wavelengths)

    model.to(device)

    """
    Model training
    """
    if not DOFA :
        train_name = "LFD_both_sites_dinov2_3dates_green_norm"
    else:
        train_name = "LFD_both_sites_DOFA_3d3b"
    model_out_path = os.path.join(outdir, f"trained_model_{train_name}.pkl")

    weights = torch.tensor([0.0001, 0.15, 0.40, 0.4499])
    print("weights : ", weights)
    loss_f = nn.CrossEntropyLoss(weight = weights.to(device))

    training_losses = []
    val_losses = []
    metrics = []
    N_epochs = 50

    for i in range(N_epochs):
        print(f"\nEpoch {i+1}")
        res = do_train_cont(
                train_dataloaders[:], 
                test_dataloaders[:], 
                model=model, 
                loss_f=loss_f, 
                learning_rate=1e-4,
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

    torch.manual_seed(42)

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