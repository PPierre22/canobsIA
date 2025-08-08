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
import functools
import argparse
import yaml

import warnings
warnings.filterwarnings("ignore")
#from DOFA.models_dwv import vit_base_patch16
from samplers import RandomInsideRoiGeoSampler, RoiGeoSampler, MultipleGridGeoSampler
from utils_segmentation import *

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

    model = config['model']['architecture']

    assert model in ['dinov2', 'Prithvi', 'DOFA']
    img_dir = config['data']['img_dir']     #"data/Paracou"

    if model == 'dinov2':
        model_name = 'vit_base_patch14_dinov2'

    shp_path = config['data']['crowns_path']       #"data/Paracou/230511_species_id_full_buffer25m.shp"

    pheno_path = config['data']['pheno_path']          # "data/Paracou/Synthese_Pheno_20230724.xlsx"

    out_dir = config['data']['output_dir']         #"data/outputs/rasters/small_zone_all_Paracou_dates_DOFA_stride14"
    if not os.path.exists(out_dir):
        os.mkdir(out_dir)

    band_indices = config['data']['band_indices']
    num_classes = config['model']["num_classes"] + 1            # +1 FOR BACKGROUND CLASS

    tile_size = config['model']['tile_size']
    if model=="Prithvi":
        tubelet_size=config['model']['tubelet_size']
    
    N_chan = config['data']['N_chan']
    Nb_dates = config['data']['N_dates']
    sep_dates = False

    N_epochs = config['training']['epochs']
    batch_size = config['training']['batch_size']
    pretrained = config['model']['pretrained']
    test_prop = config['training']['test_prop']
    freeze_backbone = config['training']['freeze_backbone']
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    #os.chdir(os.path.dirname(img_dir))

    """
    Chargement et gestion des données de Mbalmayo
    """
    #change lat long to EPSG:32632
    crs_transformer = Transformer.from_crs("EPSG:4326", "EPSG:32632")

    crowns_df = gpd.read_file(shp_path)  
    crowns_df = crowns_df.loc[crowns_df['geometry']!=None]
    crowns_df.index = [i for i in range(len(crowns_df))]
    for i in range(len(crowns_df)) :
        if crowns_df['geometry'][i].geom_type == 'MultiPolygon':                #TODO : faire un truc plus clean pour les multipolygon
            crowns_df['geometry'][i] = crowns_df['geometry'][i].geoms[0]
    crowns_df['geom_crowns'] = [shapes for shapes in crowns_df.geometry]
    crowns_df['geom_crowns'] = [Polygon([crs_transformer.transform(y, x) for x, y in poly.exterior.coords]) for poly in crowns_df['geom_crowns']] 

    pheno_df = pd.read_excel(pheno_path, sheet_name = 'Sheet1')
    df_cols = pheno_df.columns
    pheno_df.columns = list(df_cols[:9]) + [dt.replace('_', '')[4:] + dt.replace('_', '')[2:4] + dt.replace('_', '')[:2] for dt in df_cols[9:45]] + list(df_cols[45:])
    pheno_df = pheno_df.applymap(lambda x: x.replace(';', '') if type(x)==str else x)
    merged_df_full = pd.merge(crowns_df, pheno_df, how = 'inner', on = 'id')
    merged_df_full['bboxes'] = [polygon_to_bbox(geom) for geom in merged_df_full['geom_crowns']]


    merged_df_full = merged_df_full.loc[~merged_df_full['id'].isin([669])]          # Problematic crown id

    dates = list(merged_df_full.columns[46:63])    #46:82
    img_globs = [f'Mbalmayo_{date}_Pheno_Mosa.tif' for date in dates]
    mask_paths = [f"{img_glob.split('.')[0]}_mask_LDF.tif" for img_glob in img_globs]

    dates_data_df = pd.DataFrame({'dates':dates, 'img':img_globs, 'mask':mask_paths})
    lab_to_val = {'L':1, 'D':2, 'F':3}
    
    print(merged_df_full.columns)

    """
    Chargement et configuration des modèles
    """

    if model == "Prithvi":
        try:
            from Prithvi_run_inference import MaskedAutoencoderViT
        except ImportError as e:
            raise ImportError("Phrithvi repository is not installed. Please clone it from https://huggingface.co/ibm-nasa-geospatial/Prithvi-100M into this repository.") from e

        targSize = config['model']['targSize']
        patch_size = config['model']['patch_size']      #16
        #tile_size = 112
        tot_chan = N_chan #Nb_dates
        sep_dates = True

        decoder_depth=8
        decoder_embed_dim=512
        decoder_num_heads=16
        depth=12
        embed_dim=768
        in_chans=N_chan  #len(band_indices) if band_indices is not None else 3
        num_heads=12
        tubelet_size=tubelet_size
        num_frames=Nb_dates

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

        state_dict = torch.load(config['model']['checkpoint'])  #"/Prithvi_100M.pt"
        del state_dict["pos_embed"]
        del state_dict["decoder_pos_embed"]
        del state_dict['patch_embed.proj.weight']
        del state_dict['patch_embed.proj.bias']
        del state_dict["decoder_pred.weight"]
        del state_dict["decoder_pred.bias"]
        backbone.load_state_dict(state_dict, strict=False)
        backbone.patch_embed.proj = nn.Conv3d(in_chans, embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size), stride=(tubelet_size, patch_size, patch_size))
        if freeze_backbone:
            for name, param in backbone.named_parameters():
                param.requires_grad = False

        head = PrithviHead(backbone, targSize=targSize, tileSize=tile_size, in_chans=in_chans, num_t=int(Nb_dates/tubelet_size), tubelet_size=tubelet_size, num_classes=num_classes)
        for name, param in head.named_parameters():
            param.requires_grad = True

        model = PrithviSegmModel(backbone, head)
        model.to(device)

    elif model == "DOFA" :
        try:
            from DOFA.models_dwv import vit_base_patch16
        except ImportError as e:
            raise ImportError("DOFA repository is not installed. Please clone it from https://github.com/zhu-xlab/DOFA.git into this repository.") from e

        targSize = 224
        num_patches = 14
        assert tile_size % num_patches == 0, f"tile_size must be a multiple of the model's number of patches, which is {num_patches} for {model}"

        tot_chan = Nb_dates * N_chan
        wavelengths = config['data']['wavelengths']
        if wavelengths is None:
            wavelengths = [0.665, 0.56, 0.49]*Nb_dates if N_chan==3 else [0.56]*tot_chan                                    #[0.665, 0.56, 0.49, 0.665, 0.56, 0.49, 0.665, 0.56, 0.49]
            print(f"Wavelengths not specified, using default values : {wavelengths}")

        model_backbone = vit_base_patch16(global_pool=False, img_size=224)
        state_dict = torch.load(config['model']['checkpoint'])           #"DOFA/checkpoints/DOFA_ViT_base_e100.pth"
        model_backbone.load_state_dict(state_dict, strict=False)

        if freeze_backbone:
            for name, param in model_backbone.named_parameters():
                param.requires_grad = False

        head = SegmHead(tile_size, int(tile_size // num_patches), 768, num_classes)
        for name, param in head.named_parameters():
            param.requires_grad = True
    
        #check_point['pos_embed'] = vit_model.pos_embed
        model = MySegmentationModel(model_backbone, head, DOFA=True, wavelengths=wavelengths)
        #model.load_state_dict(checkpoint, strict=True)
        model.to(device)

    elif model == "dinov2" :
        targSize = 518
        num_patches = 37
        assert tile_size % num_patches == 0, f"tile_size must be a multiple of the model's number of patches, which is {num_patches} for {model}"

        tot_chan = Nb_dates * N_chan

        model_backbone = timm.create_model('vit_base_patch14_dinov2', pretrained=pretrained)           #'vit_base_patch16_224.dino'
        model_backbone.patch_embed.proj = nn.Conv2d(tot_chan, 768,
                    kernel_size=(14, 14), stride=(14, 14))
        model_backbone.head = nn.Identity()

        d = torch.load(config['model']['checkpoint'])       #"data/outputs/trained_model_LFD_both_sites_dinov2_3dates_3bands.pkl"
        d2 = OrderedDict([(k, v) for k, v in d.items()])
        model_backbone.load_state_dict(d2, strict=False)

        if freeze_backbone:
            for name, param in model_backbone.named_parameters():
                param.requires_grad = False

        head = SegmHead(tile_size, int(tile_size // num_patches), 768, num_classes)    #SegmHead(112, 8, 768, 4)
        for name, param in head.named_parameters():
            param.requires_grad = True
        model = MySegmentationModel(model_backbone, head)


        model.to(device)   
        

    """
    Création des datasest / dataloaders
    """

    mean = [0.485*255]*tot_chan
    std = [0.229*255]*tot_chan
    print(mean)
    torch.manual_seed(config['training']['seed'])

    list_lab = []

    transform = AugmentationSequential(T.Resize((targSize, targSize)),
                                    T.Normalize(mean=mean, std=std),
                                    K.RandomHorizontalFlip(p=0.5),
                                    K.RandomVerticalFlip(p=0.5),
                                    MultiChannelColorJitter(0.2, 0.2, 0.2, 0.0, p=1.0),
                                    #K.ColorJitter(0.2, 0.2, 0.2, 0.0, p=0.8),
                                    data_keys=["image"])
    train_dataloaders = []
    test_dataloaders = []

    start = int(Nb_dates/2)
    end = len(dates_data_df) - int((Nb_dates-1)/2)
    for k in range(start, end):   
        
        filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]
        print("filepaths : ", filepaths)
        date = dates_data_df['dates'][k]
        print(date)

        sel_df = merged_df_full.loc[merged_df_full[date].isin(['L', 'D', 'F'])]
        sel_df = sel_df[['geometry', 'bboxes', 'geom_crowns', date]]
        mask_path = os.path.join(img_dir, dates_data_df['mask'][k])
        # Creates masks if they do not already exist
        if not os.path.exists(mask_path):
            raster = rasterio.open(os.path.join(img_dir, dates_data_df['img'][0]))      
            masks = np.zeros((raster.height, raster.width), dtype=np.uint8)
            print("len df : ", len(sel_df))
            for j in range(len(sel_df)):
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
        rows_to_remove = leaf_rows.sample(n = int(len(leaf_rows) * config['data']['leaf_prop_removed']), random_state=0)
        sel_df = sel_df.drop(rows_to_remove.index)
        sel_df.index = [k for k in range(len(sel_df))]
        list_lab += list(sel_df[date])
            
        img_dataset = MultiDateRGBDataset(filepaths, band_indices=band_indices, sep_dates=sep_dates)

        class CustomMaskDataset(RasterDataset):
            filename_glob=os.path.basename(mask_path)
            is_image = False

        mask_dataset = CustomMaskDataset(os.path.dirname(mask_path))
        dataset = img_dataset & mask_dataset
        
        dataset.transforms = transform

        N_entries = config['training']['N_entries']
        if N_entries is None:
            N_entries = 1.25*len(sel_df)    # for 80/20 train/test split, training data has as much entries as there are crowns in the dataset

        train_indexes, test_indexes = train_test_split(np.array([k for k in range(len(sel_df))]), test_size = test_prop)
        train_sampler = RandomInsideRoiGeoSampler(dataset, size=tile_size, length=int(N_entries*(1-test_prop)), rois = sel_df['bboxes'][train_indexes])     #length=len(sel_df)
        test_sampler = RandomInsideRoiGeoSampler(dataset, size=tile_size, length=int(N_entries*test_prop), rois = sel_df['bboxes'][test_indexes])
        #train_sampler = RandomGeoSampler(dataset, size=tile_size, length=len(sel_df))
        #test_sampler = RandomGeoSampler(dataset, size=tile_size, length=int(len(sel_df)/4))

        train_dataloader = DataLoader(dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=stack_samples, shuffle=False)
        test_dataloader = DataLoader(dataset, batch_size=batch_size, sampler=test_sampler, collate_fn=stack_samples, shuffle=False)

        train_dataloaders.append(train_dataloader)
        test_dataloaders.append(test_dataloader)
    
    print("Class repartition : ", [(i, list_lab.count(i)) for i in np.unique(list_lab)])
    
    """
    Model training
    """
    train_id = str(config['training']["training_id"]) if config['training']["training_id"] is not None else ""
    model_out_path = os.path.join(out_dir, f"trained_model_{train_id}")

    weights = config['training']['weights']
    print("weights : ", weights)
    loss_f = nn.CrossEntropyLoss(weight = weights)

    training_losses = []
    val_losses = []
    min_loss = 1e99
    metrics = []

    for i in range(N_epochs):
        print(f"\nEpoch {i+1}")
        res = do_train_cont(
                train_dataloaders[:], 
                test_dataloaders[:], 
                model=model, 
                loss_f=loss_f, 
                learning_rate=1e-4,
                Prithvi = config['model']['architecture']=="Prithvi",
                )
        mod = res['model']
        metrics.append(res['metrics'])
        training_losses.append(res['train_loss'])
        val_loss = res['valid_loss']
        val_losses.append(val_loss)
        if val_loss < min_loss:
            min_loss = val_loss
            torch.save(mod.state_dict(), f"{model_out_path}_ep{i+1}(best).pkl")
        elif i == N_epochs-1:
            torch.save(mod.state_dict(), f"{model_out_path}_final.pkl")

    
    with open(os.path.join(out_dir, f"training_{train_id}_metrics.pkl"), "wb") as fp:
        pickle.dump(metrics, fp)
    plt.plot(np.arange(1, N_epochs+1, 1), np.array(training_losses), label = "Train loss")
    plt.plot(np.arange(1, N_epochs+1, 1), np.array(val_losses), label = "Validation loss")
    plt.legend()
    plt.savefig(os.path.join(out_dir, f"training_loss_{train_id}.png"))

    print("Training complete !")