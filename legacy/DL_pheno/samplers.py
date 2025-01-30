import abc
import numpy as np
from typing import List, Optional, Tuple, cast, Union, Iterator
import torch
from torchgeo.datasets.utils import BoundingBox
from torch.utils.data import Sampler
from rtree.index import Index, Property
from torchgeo.datasets import GeoDataset
from torchgeo.samplers.constants import Units
from torchgeo.samplers.utils import _to_tuple, get_random_bounding_box, tile_to_chips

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
    Samples tiles located outside the specified regions of interest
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
                valid_ind.append(i)

        for i in range(len(self)):  
            box = BoundingBox(*self.hits[valid_ind[np.random.randint(len(valid_ind))]].bounds)
            bounding_box = get_random_bounding_box(box, self.size, self.res)
                
            yield bounding_box

    def __len__(self) -> int:
        return self.length

class MultipleGridGeoSampler(GeoSampler):
    """
    Returns a grid of Bounding Boxes over each specified ROI
    """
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