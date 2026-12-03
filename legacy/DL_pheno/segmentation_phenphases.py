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
#from skysense.models.swin_transformer_v2 import SwinTransformerV2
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

    model_name = config['model']['architecture']

    assert model_name in ['dinov2', 'Prithvi', 'DOFA', 'dinov3', 'swinV2']
    img_dir = config['data']['img_dir']     #"data/Paracou"

    if model_name == 'dinov2':
        model_name = 'vit_base_patch14_dinov2'

    shp_path = config['data']['crowns_path']       #"data/Paracou/230511_species_id_full_buffer25m.shp"

    pheno_path = config['data']['pheno_path']          # "data/Paracou/Synthese_Pheno_20230724.xlsx"

    out_dir = config['data']['output_dir']         #"data/outputs/rasters/small_zone_all_Paracou_dates_DOFA_stride14"
    if not os.path.exists(out_dir):
        os.mkdir(out_dir)

    band_indices = config['data']['band_indices']
    num_classes = config['model']["num_classes"] + 1            # +1 FOR BACKGROUND CLASS

    tile_size = config['model']['tile_size']
    if model_name=="Prithvi":
        tubelet_size=config['model']['tubelet_size']
    
    N_chan = config['data']['N_chan']
    Nb_dates = config['data']['N_dates']
    sep_dates = False

    N_epochs = config['training']['epochs']
    batch_size = config['training']['batch_size']
    lr = config['training']['learning_rate']
    pretrained = config['model']['pretrained']
    test_prop = config['training']['test_prop']
    freeze_backbone = config['training']['freeze_backbone']
    train_id = str(config['training']["training_id"]) if config['training']["training_id"] is not None else ""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with open(os.path.join(out_dir, f"train_id{train_id}_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
    #os.chdir(os.path.dirname(img_dir))

    """
    Chargement et gestion des données de Mbalmayo
    """
    #change lat long to EPSG:32632
    crs_transformer = Transformer.from_crs("EPSG:4326", "EPSG:32632")

    crowns_df = gpd.read_file(shp_path)  
    crowns_df = crowns_df.loc[crowns_df['geometry']!=None]
    crowns_df.index = [i for i in range(len(crowns_df))]
    crowns_df['geom_crowns'] = [shapes if shapes.geom_type != 'MultiPolygon' else shapes.geoms[0] for shapes in crowns_df.geometry]  #TODO : cleaner method to get rid of multipolygons
    crowns_df['geom_crowns'] = [Polygon([crs_transformer.transform(y, x) for x, y in poly.exterior.coords]) for poly in crowns_df['geom_crowns']] 

    pheno_df = pd.read_excel(pheno_path, sheet_name = 'Sheet1')
    df_cols = pheno_df.columns
    pheno_df.columns = list(df_cols[:9]) + [dt.replace('_', '')[4:] + dt.replace('_', '')[2:4] + dt.replace('_', '')[:2] for dt in df_cols[9:45]] + list(df_cols[45:])
    pheno_df = pheno_df.applymap(lambda x: x.replace(';', '') if type(x)==str else x)
    merged_df_full_Mbal = pd.merge(crowns_df, pheno_df, how = 'inner', on = 'id')
    merged_df_full_Mbal['bboxes'] = [polygon_to_bbox(geom) for geom in merged_df_full_Mbal['geom_crowns']]


    merged_df_full_Mbal = merged_df_full_Mbal.loc[~merged_df_full_Mbal['id'].isin([669])]          # Problematic crown id

    dates = list(merged_df_full_Mbal.columns[46:63])    #46:82
    img_globs = [f'Mbalmayo_{date}_Pheno_Mosa.tif' for date in dates]
    mask_paths = [f"{img_glob.split('.')[0]}_mask_LDF.tif" for img_glob in img_globs]

    dates_data_df_Mbal = pd.DataFrame({'dates':dates, 'img':img_globs, 'mask':mask_paths})
    lab_to_val = {'L':1, 'D':2, 'F':3}


    """
    Chargement et gestion des données de Paracou
    """
    
    shp_path = "data/Paracou/230511_species_id_full_buffer25m.shp"
    file_name = shp_path.split('/')[-1].split('\\')[-1]
    date = re.search(r'\d+', file_name).group()

    vector = gpd.read_file(shp_path)   
    for i in range(len(vector)) :
        if vector['geometry'][i].geom_type == 'MultiPolygon':
            vector['geometry'][i] = vector['geometry'][i].geoms[0]
    vector['geom_crowns'] = [Polygon(shapes[0]) for shapes in vector.geometry.interiors]
    vector['geom_buff'] = [shapes for shapes in vector.geometry]
    gdf = vector

    pheno_df = pd.read_excel("data/Paracou/Synthese_Pheno_20230724.xlsx", sheet_name = 'Series', skiprows=2)
    pheno_df.rename(columns={f'{pheno_df.columns[2]}' : 'fid_1'}, inplace=True)
    df_cols = pheno_df.columns
    pheno_df.columns = list(df_cols[:12]) + [dt.date() for dt in df_cols[12:]]
    pheno_df = pheno_df.applymap(lambda x: x.replace(';', '') if type(x)==str else x)
    #pheno_df = pheno_df.loc[pheno_df[pheno_df.columns[68]].isin(['L', 'D', 'F'])]
    merged_df_full_Par = pd.merge(gdf, pheno_df, how = 'inner', on = 'fid_1')
    merged_df_full_Par['bboxes'] = [polygon_to_bbox(geom) for geom in merged_df_full_Par['geom_crowns']]
    merged_df_full_Par['bboxes2'] = [polygon_to_bbox(geom) for geom in merged_df_full_Par['geom_buff']]
    dates = list(merged_df_full_Par.columns[15:80])
    dates = [str(date).replace("-", "") for date in dates]
    merged_df_full_Par.columns = list(merged_df_full_Par.columns[:15]) + dates + list(merged_df_full_Par.columns[80:])
    img_globs = [f"{str(date).replace('-', '')}_ORTHO_aligned_global.tif" for date in dates]
    mask_paths = [f"{img_glob.split('.')[0]}_mask_LDF.tif" for img_glob in img_globs]

    dates_data_df_Par = pd.DataFrame({'dates':dates, 'img':img_globs, 'mask':mask_paths})
    dates_data_df_Par = dates_data_df_Par[~dates_data_df_Par['dates'].isin(["20210517", "20220717"])]
    dates_data_df_Par.index = [i for i in range(len(dates_data_df_Par))]

    merged_dfs = [merged_df_full_Mbal, merged_df_full_Par]
    data_df = [dates_data_df_Mbal, dates_data_df_Par]

    class SegmHead(nn.Module):
        def __init__(self, tile_size, patch_size, embed_size, num_classes, dinov3=False):
            super().__init__()
            self.patch_size = patch_size
            self.num_classes = num_classes
            self.projection = nn.Linear(embed_size, patch_size * patch_size * num_classes)      # after : num_patchs * logits d'un patch 1 dim (on garde la location des patchs)
            self.fold = nn.Fold(output_size=(tile_size, tile_size), kernel_size=patch_size, stride=patch_size)
            self.dinov3 = dinov3
        
        def forward(self, x):
            x = x[0]
            x = x.reshape(x.shape[0], x.shape[1], -1)
            x = x.permute(0, 2, 1)
            x = self.projection(x)
            x = x.permute(0, 2, 1)
            x = self.fold(x)
            return x
        
    class MySegmentationModel(nn.Module):
        def __init__(self, transformer_backbone, seg_head):
            super(MySegmentationModel, self).__init__()
            self.transformer_backbone = transformer_backbone
            self.segmentation_head = seg_head

        def forward(self, x):
            features = self.transformer_backbone.forward(x)
            output = self.segmentation_head(features)
            
            return output  
        
    """
    Chargement et configuration des modèles
    """

    if model_name == "Prithvi":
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
        backbone.load_state_dict(state_dict, strict=True)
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

    elif model_name == "DOFA" :
        try:
            from DOFA.models_dwv import vit_base_patch16
        except ImportError as e:
            raise ImportError("DOFA repository is not installed. Please clone it from https://github.com/zhu-xlab/DOFA.git into this repository.") from e

        targSize = 224
        num_patches = 14
        assert tile_size % num_patches == 0, f"tile_size must be a multiple of the model's number of patches, which is {num_patches} for {model_name}"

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

    elif model_name == "dinov2" :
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

    elif model_name == "dinov3" :
        targSize = 224
        num_patches = 14
        embed_size = 1024
        assert tile_size % num_patches == 0, f"tile_size must be a multiple of the model's number of patches, which is {num_patches} for {model_name}"

        tot_chan = Nb_dates * N_chan

        REPO_DIR = "Z:/users/HadrienTulet/dinov3"
        model_backbone = torch.hub.load(REPO_DIR, 'dinov3_vitl16', source='local', weights=config['model']['checkpoint'])
        model_backbone.patch_embed.proj = nn.Conv2d(tot_chan, embed_size,
                    kernel_size=(16, 16), stride=(16, 16))
        model_backbone.head = nn.Identity()

        if freeze_backbone:
            for name, param in model_backbone.named_parameters():
                param.requires_grad = False

        head = SegmHead(tile_size, int(tile_size // num_patches), embed_size, num_classes, dinov3=True)    #SegmHead(112, 8, 768, 4)
        for name, param in head.named_parameters():
            param.requires_grad = True
        model = MySegmentationModel(model_backbone, head, dinov3=True)

        model.to(device)

    elif model_name=="swinV2" :
        targSize = 224
        num_classes = 4
        tot_chan = Nb_dates * N_chan

        checkpoint = torch.load('models/Skysense/skysense_model_backbone_hr.pth')
        checkpoint = {k.replace('backbone.', ''): v for k, v in checkpoint.items() if k.startswith('backbone.')}
        swinv2_model = SwinTransformerV2(**dict(arch='small'), window_size=7)
        swinv2_model.patch_embed.projection = nn.Conv2d(tot_chan, 96,
            kernel_size=(4, 4), stride=(4, 4))
        swinv2_model.load_state_dict(checkpoint, strict=False)
        # missing_keys=['stages.0.blocks.0.attn.w_msa.relative_coords_table', ...], unexpected_keys=['mask_token']
        head = SegmHead(112, 16, 768, num_classes)              # tile_size, patch_size, embed_size, num_classes
        model = MySegmentationModel(swinv2_model, head)
        model = model.cuda()

    DATA_PARALLEL = False
    if torch.cuda.device_count() > 1:
        print(f"Detected {torch.cuda.device_count()} GPUs!\nUsing DataParallel to utilize all available GPUs.")
        model = nn.DataParallel(model)
        DATA_PARALLEL = True

    """
    Création des datasest / dataloaders
    """

    #mean = [0.485*255]*tot_chan
    #std = [0.229*255]*tot_chan
    mean = [0.485*255, 0.456*255, 0.406*255] * Nb_dates if model_name!="Prithvi" else [0.485*255, 0.456*255, 0.406*255]
    std = [0.229*255, 0.224*255, 0.225*255] * Nb_dates if model_name!="Prithvi" else [0.229*255, 0.224*255, 0.225*255]
    print(mean)
    SEED = config['training']['seed']
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    list_lab = []

    transforms = AugmentationSequential(K.Resize((targSize, targSize)),
                                    K.Normalize(mean=mean, std=std),
                                    K.RandomHorizontalFlip(p=0.5),
                                    K.RandomVerticalFlip(p=0.5),
                                    MultiChannelColorJitter(0.2, 0.2, 0.2, 0.0, p=1.0),
                                    #K.ColorJitter(0.2, 0.2, 0.2, 0.0, p=0.8),
                                    data_keys=["image", "mask"])
    train_dataloaders = []
    test_dataloaders = []

    img_dirs = ["data/Mbalmayo", "data/Paracou"]

    for i in range(len(data_df)) :
        img_dir = img_dirs[i]
        dates_data_df = data_df[i]
        merged_df_full = merged_dfs[i]
        start = int(Nb_dates/2)
        end = len(dates_data_df) - int((Nb_dates-1)/2)
        for k in range(start, end):   
            filepaths = [os.path.join(img_dir, dates_data_df['img'][i]) for i in range(k-int(Nb_dates/2), k+int((Nb_dates+1)/2))]
            date = dates_data_df['dates'][k]

            sel_df = merged_df_full.loc[merged_df_full[date].isin(['L', 'D', 'F'])]
            sel_df = sel_df[['geometry', 'bboxes', 'geom_crowns', date]]
            mask_path = os.path.join(img_dir, dates_data_df['mask'][k])
            # Creates masks if they do not already exist
            if not os.path.exists(mask_path):
                raster = rasterio.open(os.path.join(img_dir, dates_data_df['img'][0]))      
                masks = np.zeros((raster.height, raster.width), dtype=np.uint8)
                #print("len df : ", len(sel_df))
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
            
            dataset.transforms = transforms

            N_entries = config['training']['N_entries']
            if N_entries is None:
                N_entries = 1.25*len(sel_df)    # for 80/20 train/test split, training data has as much entries as there are crowns in the dataset

            train_indexes, test_indexes = train_test_split(np.array([k for k in range(len(sel_df))]), test_size = test_prop)
            train_sampler = RandomInsideRoiGeoSampler(dataset, size=tile_size, length=int(1.25 * len(sel_df)*(1-test_prop)), rois = sel_df['bboxes'][train_indexes])     #length=len(sel_df)    #int(N_entries*(1-test_prop))
            #test_sampler = RandomInsideRoiGeoSampler(dataset, size=tile_size, length=int(1.25 * len(sel_df)*test_prop), rois = sel_df['bboxes'][test_indexes])              #int(N_entries*test_prop)
            test_sampler = MultipleGridGeoSampler(dataset, size = tile_size, stride = tile_size, roi_bounds = sel_df['bboxes'][test_indexes])
            #train_sampler = RandomGeoSampler(dataset, size=tile_size, length=len(sel_df))
            #test_sampler = RandomGeoSampler(dataset, size=tile_size, length=int(len(sel_df)/4))

            train_dataloader = DataLoader(dataset, batch_size=batch_size, sampler=train_sampler, collate_fn=stack_samples, shuffle=False)
            test_dataloader = DataLoader(dataset, batch_size=batch_size, sampler=test_sampler, collate_fn=stack_samples, shuffle=False)
            print("len test indices : ", len(test_indexes))
            print("len train indices : ", len(train_indexes))
            print((len(train_dataloader), len(test_dataloader)))
            train_dataloaders.append(train_dataloader)
            test_dataloaders.append(test_dataloader)
    
    print("Class repartition : ", [(i, list_lab.count(i)) for i in np.unique(list_lab)])
    
    """
    Model training
    """
    model_out_path = os.path.join(out_dir, f"{model_name}_trained{train_id}")

    print("learning rate : ", lr)
    weights = torch.tensor(config['training']['weights']).to(device)
    print("weights : ", weights)
    loss_f = nn.CrossEntropyLoss(weight = weights)
    print(model)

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
                learning_rate=lr,
                Prithvi = config['model']['architecture']=="Prithvi",
                )
        mod = res['model']
        metrics.append(res['metrics'])
        training_losses.append(res['train_loss'])
        val_loss = res['valid_loss']
        val_losses.append(val_loss)
        if val_loss < min_loss:
            min_loss = val_loss
            torch.save(mod.state_dict() if not DATA_PARALLEL else mod.module.state_dict(), f"{model_out_path}_ep{i+1}(best).pkl")
        elif i == N_epochs-1:
            torch.save(mod.state_dict() if not DATA_PARALLEL else mod.module.state_dict(), f"{model_out_path}_final.pkl")

    
    with open(os.path.join(out_dir, f"training_{train_id}_metrics.pkl"), "wb") as fp:
        pickle.dump(metrics, fp)
    plt.plot(np.arange(1, N_epochs+1, 1), np.array(training_losses), label = "Train loss")
    plt.plot(np.arange(1, N_epochs+1, 1), np.array(val_losses), label = "Validation loss")
    plt.legend()
    plt.savefig(os.path.join(out_dir, f"training_loss_{train_id}.png"))

    print("Training complete !")