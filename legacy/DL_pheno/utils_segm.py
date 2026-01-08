import os
import glob
import abc
import rasterio
import numpy as np
from rasterio.crs import CRS
from rasterio.windows import from_bounds
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast, Union
import torch
from collections import defaultdict
from torch.optim import Adam
from torchgeo.datasets.utils import disambiguate_timestamp, BoundingBox
from torch.utils.data import Sampler
from typing import Callable, Iterable, Iterator, Optional, Tuple, Union, cast, Sequence
from rtree.index import Index, Property
from torchmetrics import JaccardIndex
from torchgeo.datasets import RasterDataset, GeoDataset
from torchgeo.samplers.constants import Units
from torchgeo.samplers.utils import _to_tuple, get_random_bounding_box, tile_to_chips
from sklearn.metrics import classification_report, confusion_matrix
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Polygon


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


class ROIDataset(RasterDataset):
    filename_glob = "*"
    filename_regex = ".*"
    date_format = "%Y%m%d"
    is_image = True
    separate_files = False
    all_bands: List[str] = []
    rgb_bands: List[str] = []
    cmap: Dict[int, Tuple[int, int, int, int]] = {}

    def __init__(
            self, 
            root: str,
            gdf: gpd.GeoDataFrame, 
            target_var: str, 
            target_indexes: Optional[List] = None,
            size: Union[Tuple[float, float], float] = 1,
            units: Units = Units.PIXELS,
            normalize_target_var=False,
            crs: Optional[CRS] = None,
            res: Optional[float] = None,
            bands: Optional[Sequence[str]] = None,
            transforms: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
            cache: bool = True,
            ):

        super().__init__(
                root,
                crs,
                res,
                bands,
                transforms,
                cache,
                )
        self.root=root
        self.target_var = target_var
        self.size = _to_tuple(size)
        self.units = units
        # convert to meters
        if units == Units.PIXELS:
            self.size = (self.size[0] * self.res, self.size[1] * self.res)
        self.normalize = normalize_target_var
        print(self.size)
        self.target_indexes = target_indexes
        self.gdf = self._prepare_gdf(gdf)
        self.rois = self.gdf['bboxes']



    def _polygon_to_bbox(self, polygon):
        bounds = list(polygon.bounds)
        bounds[1], bounds[2] = bounds[2], bounds[1]
        # keeping temporal coordinates from raster dataset
        return BoundingBox(*bounds, self.index.bounds[4], self.index.bounds[5])
    
    def _get_intersected_bboxes(self, gdf):
        pathname = os.path.join(self.root, "**", self.filename_glob)
        file_list = []
        for filepath in glob.iglob(pathname, recursive=True):
            file_list.append(filepath)
        return gdf.loc[[intersects_with_img(gdf['bboxes'][i], file_list) for i in gdf.index]]


    def _prepare_gdf(self, gdf):
        # remove false geometries
        print("begin : ", len(gdf['geometry']))
        gdf = gdf.loc[gdf['geometry']!=None]
        print("geom : ", len(gdf['geometry']))
        gdf = gdf.to_crs(self.crs)
        gdf = gdf.drop_duplicates()
        print("drop_duplicates : ", len(gdf['geometry']))
        # remove nas in target variable
        gdf = gdf.dropna(subset=[self.target_var])
        print("dropna : ", len(gdf['geometry']))

        # if geodataframe has points, convert to square with buffer of self.size meters
        if gdf.geom_type.unique() == "Point":
            gdf.geometry = gdf.buffer(self.size[0], cap_style = 3)
        print("buffer : ", len(gdf['geometry']))

        # only conserves rois which intersect with the images from the dataset
        gdf['bboxes'] = [self._polygon_to_bbox(gdf['geometry'][i]) for i in gdf.index]
        gdf = self._get_intersected_bboxes(gdf)
        print("intersect : ", len(gdf['geometry']))

        if self.normalize:
            gdf[self.target_var] = (gdf[self.target_var] - gdf[self.target_var].mean()) / gdf[self.target_var].std()

        gdf.index = [i for i in range(len(gdf))]
        if self.target_indexes is not None:
            gdf = gdf.iloc[self.target_indexes][self.target_var]
        print("Nb roi : ", len(gdf['bboxes']))

        return(gdf)

    def __len__(self):
        return len(self.gdf)

    def __getitem__(self, idx):
        """Retrieve image/mask and metadata indexed by query.

        Args:
            query: (minx, maxx, miny, maxy, mint, maxt) coordinates to index

        Returns:
            sample of image/mask and metadata at that index

        Raises:
            IndexError: if query is not found in the index
        """
        query = self.gdf.iloc[idx]['bboxes']
        gt = self.gdf.iloc[idx][self.target_var]

        sample = super().__getitem__(query)

        if self.transforms is not None:
            sample = self.transforms(sample)
        
        sample["gt"] = gt

        return sample
    


class GeoSampler(Sampler[BoundingBox], abc.ABC):

    def __init__(self, dataset: GeoDataset, rois: Optional[BoundingBox] = None) -> None:
        if rois is None:
            self.index = dataset.index
            rois = [BoundingBox(*self.index.bounds)]
        else:
            self.index = Index(interleaved=False, properties=Property(dimension=3))
            for roi in rois: 
                hits = dataset.index.intersection(tuple(roi), objects=True)
                for hit in hits:
                    bbox = BoundingBox(*hit.bounds) & roi
                    self.index.insert(hit.id, tuple(bbox), hit.object)

        self.res = dataset.res
        self.rois = rois

    @abc.abstractmethod
    def __iter__(self) -> Iterator[BoundingBox]:
        pass


class RoiGeoSampler(GeoSampler):
    """
    Samples only specified regions of interest
    !!! Only returns Bounding Boxes that have the same size as the different rois !!!
    """
    def __init__(
        self,
        dataset: GeoDataset,
        rois: Optional[BoundingBox] = None,
    ) -> None:

        super().__init__(dataset, rois)
        self.global_bounds = BoundingBox(*dataset.index.bounds)

        self.hits = []
        for roi in self.rois :
            for hit in self.index.intersection(tuple(roi), objects=True):
                if list(roi)==hit.bounds:
                    self.hits.append(hit)

        self.length = len(rois)
    
    def __iter__(self) -> Iterator[BoundingBox]:
        for hit in self.hits:
            yield BoundingBox(*hit.bounds) 

    def __len__(self) -> int:
        return self.length

class RandomInsideRoiGeoSampler(GeoSampler):
    """
    Samples random tiles located in the specified regions of interest
    """
    def __init__(
        self,
        dataset: GeoDataset,
        size: Union[Tuple[float, float], float],
        length: Optional[int],
        rois: Optional[BoundingBox] = None,
        units: Units = Units.PIXELS,
        rm_small_rois = True,
    ) -> None:

        super().__init__(dataset, rois)
        self.size = _to_tuple(size)

        self.global_bounds = BoundingBox(*dataset.index.bounds)
        self.paths = dataset.datasets[0].paths

        if units == Units.PIXELS:
            self.size = (self.size[0] * self.res, self.size[1] * self.res)

        self.length = 0
        self.hits = []
        areas = []
        for roi in self.rois:
            for hit in self.index.intersection(tuple(roi), objects=True):
                bounds = BoundingBox(*hit.bounds)

                if bounds.area > 0:
                    rows, cols = tile_to_chips(bounds, self.size)
                    self.length += rows * cols
                else:
                    self.length += 1
                self.hits.append(hit)
                areas.append(bounds.area)

        if length is not None:
            self.length = length

        # torch.multinomial requires float probabilities > 0
        self.areas = torch.tensor(areas, dtype=torch.float)
        if torch.sum(self.areas) == 0:
            self.areas += 1
            
        
    def __iter__(self) -> Iterator[BoundingBox]:
        valid_ind = []
        for i in range(len(self.hits)) :
            box = BoundingBox(*self.hits[i].bounds)
            if (box.maxx-box.minx) > self.size[1] and (box.maxy-box.miny) > self.size[0] :
                #TODO :add condition : must be intersection between all bounds of imgs
                valid_ind.append(i)

        for i in range(len(self)):  
            ind = np.random.randint(len(valid_ind), dtype=np.int64)
            box = BoundingBox(*self.hits[valid_ind[ind]].bounds)
            bounding_box = get_random_bounding_box(box, self.size, self.res)
            #print(bounding_box)
            yield bounding_box

    def __len__(self) -> int:
        return self.length

class MultipleGridGeoSampler(GeoSampler):

    def __init__(
        self,
        dataset: GeoDataset,
        size: Union[tuple[float, float], float],
        stride: Union[tuple[float, float], float],
        roi_bounds: List[BoundingBox] = None,
        units: Units = Units.PIXELS,
    ) -> None:

        super().__init__(dataset, None)
        self.size = _to_tuple(size)
        self.stride = _to_tuple(stride)

        if units == Units.PIXELS:
            self.size = (self.size[0] * self.res, self.size[1] * self.res)
            self.stride = (self.stride[0] * self.res, self.stride[1] * self.res)

        self.hits = roi_bounds

        self.length = 0
        for hit in self.hits:
            bounds = hit
            rows, cols = tile_to_chips(bounds, self.size, self.stride)
            self.length += rows * cols

    def __iter__(self) -> Iterator[BoundingBox]:
        # For each tile...
        for hit in self.hits:
            bounds = hit
            rows, cols = tile_to_chips(bounds, self.size, self.stride)
            mint = bounds.mint
            maxt = bounds.maxt

            # For each row...
            for i in range(rows):
                miny = bounds.miny + i * self.stride[0]
                maxy = miny + self.size[0]

                # For each column...
                for j in range(cols):
                    minx = bounds.minx + j * self.stride[1]
                    maxx = minx + self.size[1]

                    yield BoundingBox(minx, maxx, miny, maxy, mint, maxt)

    def __len__(self) -> int:
        return self.length
    

def create_bbox_shp(long0, lat0, lat1, long1):
    return Polygon([[long0, lat0], [long1, lat0], [long1, lat1], [long0, lat1]])

def aggregate_overlapping_polygons_with_same_label(gdf, attribute_name, attribute_value):
    polygons = gdf.loc[(gdf[attribute_name] == attribute_value)]
    single_multi_polygon = polygons['geometry'].unary_union
    try:
        polygons = single_multi_polygon.geoms
    except:
        polygons = [single_multi_polygon]
    return polygons

def export_on_map(
        labels, 
        bboxes, 
        crs, 
        out_path='out/test.shp',
        aggregate=False,
        ):  

    fullpathname_cluster_shp = os.path.join(os.getcwd(), out_path)

    bboxes_shp = [create_bbox_shp(bboxes[i][0], 
                                  bboxes[i][2], 
                                  bboxes[i][3], 
                                  bboxes[i][1]
                                  ) for i in range(len(bboxes))]
    labels_shp = labels
    d = {'label': labels_shp, 'geometry': bboxes_shp}
    gdf = gpd.GeoDataFrame(d, crs = crs)
    gdf = gdf[gdf['label'] != -1]

    if aggregate:
        d = {'label': [], 'geometry': []}
        for label in gdf['label'].unique():
            current_polygons = aggregate_overlapping_polygons_with_same_label(gdf, 'label', label)
            for polygon in current_polygons:
                d['label'].append(label)
                d['geometry'].append(polygon)

        gdf = gpd.GeoDataFrame(d, crs = crs)
        print(gdf)
    gdf.to_file(fullpathname_cluster_shp, driver='ESRI Shapefile')


def polygon_to_bbox(polygon, buffer=None):
    bounds = list(polygon.bounds)
    if buffer is not None:
        if not isinstance(buffer, tuple):
            buffer = (buffer, buffer)
        buffx, buffy = buffer[0], buffer[1]
        bounds[0]-=buffx
        bounds[1]-=buffy
        bounds[2]+=buffx
        bounds[3]+=buffy
    bounds[1], bounds[2] = bounds[2], bounds[1]
    return BoundingBox(*bounds, 0.0, 9.223372036854776e+18)

def remove_black_tiles(current_rgb_tiles, current_bbox_tiles, current_labels):
    # print(current_rgb_tiles.shape)
    bs, channels, height, width = current_rgb_tiles.shape
    channel_sum = torch.sum(current_rgb_tiles, dim=1)
    mins = torch.amin(channel_sum, dim=1)
    mins = torch.amin(mins, dim=1)
    indices = mins.nonzero()
    is_non_empty = False
    new_current_bbox_tiles = []
    new_current_labels = []
    if len(indices) > 0:
        is_non_empty = True
        current_rgb_tiles = current_rgb_tiles[indices, :, :, :]
        current_rgb_tiles = current_rgb_tiles.reshape(len(indices), channels, height, width)
        for i in indices:
            new_current_bbox_tiles.append(current_bbox_tiles[i])
            new_current_labels.append(current_labels[i][0].numpy())
    return current_rgb_tiles, new_current_bbox_tiles, torch.tensor(new_current_labels, dtype = torch.int64), is_non_empty


def do_train_cont(
        train_dataloader, 
        test_dataloader, 
        model,
        loss_f, 
        learning_rate = 1e-5,
        target_variable='C_id',
        TempMAE = False,
        ):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = Adam(model.parameters(), lr=learning_rate)
    train_loss = 0
    valid_loss = 0
    max_dim = 5 if TempMAE else 4
    model.train()
    j = 0
    for loader in train_dataloader:
        j+=1
        print(j)
        print(loader.dataset.datasets[0].paths)
        for batch in loader:
            bboxes = batch['bbox']
            imgs_tensor = batch['image']
            imgs_tensor = imgs_tensor.type(torch.float32)
            labels = torch.tensor(batch['mask'], dtype = torch.int64)[:, 0]
            if len(imgs_tensor.shape) > max_dim:
                ## data aug with kornia may create empty dim ?
                imgs_tensor = imgs_tensor.squeeze(1)
            do_forward = True
            #imgs_tensor, bboxes, labels, is_non_empty = remove_black_tiles(imgs_tensor, bboxes, labels)
            is_non_empty = True
            if is_non_empty == False:
                do_forward = False
            if do_forward:
                imgs_tensor = torch.nan_to_num(imgs_tensor, nan=0)
                if TempMAE:
                    _, output, _ = model(imgs_tensor.to(device))
                else:
                    output = model(imgs_tensor.to(device))
                loss = loss_f(output.type(torch.float32).to(device), labels.to(device))
                """
                if torch.isnan(loss.item()):
                    im = imgs_tensor.detach().cpu().numpy()[0]
                    plt.imshow(np.transpose(im, (1,2,0)))
                    plt.show()
                """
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
                    if TempMAE:
                        _, preds, _ = model(imgs_tensor.to(device))
                        print("pred shape : ", preds.shape)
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


def do_train_cont_dates(
        train_dataloader, 
        test_dataloader, 
        model,
        loss_f, 
        Nb_dates = 1,
        learning_rate = 10**-5,
        target_variable='C_id',
        ):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = Adam(model.parameters(), lr=learning_rate)
    train_loss = 0
    valid_loss = 0
    model.train()
    start = int(Nb_dates/2)
    end = -int((Nb_dates-1)/2) if Nb_dates>2 else len(train_dataloader)
    for j in range(start, end):
        merged_im = 0
        for ind_date in (j-start, j-end):
            loader = train_dataloader[ind_date]
        for batch in loader:
            bboxes = batch['bbox']
            imgs_tensor = batch['image']
            labels = torch.tensor(batch['mask'], dtype = torch.int64)[:, 0]
            if len(imgs_tensor.shape) > 4:
                ## data aug with kornia may create empty dim ?
                imgs_tensor = imgs_tensor.squeeze(1)
            do_forward = True
            #imgs_tensor, bboxes, labels, is_non_empty = remove_black_tiles(imgs_tensor, bboxes, labels)
            is_non_empty = True
            if is_non_empty == False:
                do_forward = False
            if do_forward:
                imgs_tensor = torch.nan_to_num(imgs_tensor, nan=0)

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
    start = int(Nb_dates/2)
    end = -int((Nb_dates-1)/2) if Nb_dates>2 else len(test_dataloader)
    for loader in test_dataloader[start:end]:
        for batch in loader:
            bboxes = batch['bbox']
            imgs_tensor = batch['image']
            labels = torch.tensor(batch['mask'], dtype = torch.int64)[:, 0]
            b_size_test = imgs_tensor.shape[0]
            ## data aug with kornia may create empty dim ?
            if len(imgs_tensor.shape) > 4:
                imgs_tensor = imgs_tensor.squeeze(1)
            do_forward = True
            imgs_tensor, bboxes, labels, is_non_empty = remove_black_tiles(imgs_tensor, bboxes, labels)
            if is_non_empty == False:
                do_forward = False

            if do_forward:
                imgs_tensor = torch.nan_to_num(imgs_tensor, nan=0)
                with torch.no_grad():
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
        learning_rate = 10**-5,
        target_variable='C_id',
        ):
    optimizer = Adam(model.parameters(), lr=learning_rate)
    train_loss = 0
    valid_loss = 0
    model.train()
    for loader in train_dataloader:
        for batch in loader:
            bboxes = batch['bbox']
            imgs_tensor = batch['image']
            labels = torch.tensor(batch['mask'], dtype = torch.int64)[:, 0]
            if len(imgs_tensor.shape) > 4:
                ## data aug with kornia may create empty dim ?
                imgs_tensor = imgs_tensor.squeeze(1)
            
            do_forward = True
            imgs_tensor, bboxes, labels, is_non_empty = remove_black_tiles(imgs_tensor, bboxes, labels)
            is_non_empty = True
            if is_non_empty == False:
                do_forward = False
            if do_forward:
                imgs_tensor = torch.nan_to_num(imgs_tensor, nan=0)
                output = model(imgs_tensor.cuda())
                loss = loss_f(output.type(torch.float32).cuda(), labels.cuda())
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
            labels = torch.tensor(batch['mask'], dtype = torch.int64)[:, 0]
            ## data aug with kornia may create empty dim ?
            if len(imgs_tensor.shape) > 4:
                imgs_tensor = imgs_tensor.squeeze(1)
            do_forward = True
            #imgs_tensor, bboxes, labels, is_non_empty = remove_black_tiles(imgs_tensor, bboxes, labels)
            if is_non_empty == False:
                do_forward = False

            if do_forward:
                imgs_tensor = torch.nan_to_num(imgs_tensor, nan=0)
                with torch.no_grad():
                    preds = model(imgs_tensor.cuda())
                    pred_arr = torch.flatten(preds.argmax(1)).detach().cpu().numpy()
                    pred_arr = pred_arr[pred_arr!=0]
                    list_y_pred_val.append(np.argmax(np.bincount(pred_arr)))

                    lab_arr = torch.flatten(labels).numpy()
                    lab_arr = lab_arr[lab_arr!=0]
                    if lab_arr.size == 0 :
                        lab_arr = np.array([0])   
                    list_y_val.append(np.argmax(np.bincount(lab_arr)))
                    list_bbox += bboxes
                    loss = loss_f(preds.type(torch.float32), labels.cuda())
                    valid_loss += loss.item()

    len_val = len(test_dataloader)*loader.batch_size*len(loader)
    print("Train len : ", len_train)
    print("Val len : ", len_val)
    train_loss /= len_train
    valid_loss /= len_val
    print(f"Avg loss Train: {train_loss:>4f} \t Avg loss Validation: {valid_loss:>4f}")
     
    #print(classification_report(list_y_val, list_y_pred_val, labels=np.unique(list_y_val)))
    print(confusion_matrix(list_y_val, list_y_pred_val, labels=np.unique(list_y_val)))
    

    out_dict = {
            'model' : model,
            'train_loss' : train_loss,
            'valid_loss' : valid_loss,
            'predictions' : list_y_pred_val,
            'gt' : list_y_val,
            'bboxes':list_bbox
            }

    return out_dict



def merge_tiles(tiles, map_bboxes, og_img_meta):

    tf = og_img_meta['transform']

    blank_data = np.full((og_img_meta['height'], og_img_meta['width']), 255, dtype='uint8')

    for tile, tile_bb in zip(tiles, map_bboxes):
        #print(tile_bb)
        window = rasterio.windows.from_bounds(
            tile_bb.minx, tile_bb.miny, tile_bb.maxx, tile_bb.maxy,
            transform=tf
        )
        #print(window)
        blank_data[int(window.row_off):int(window.row_off + window.height), int(window.col_off):int(window.col_off + window.width)] = tile

    return blank_data


