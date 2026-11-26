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

def _clip(box: BoundingBox, roi: BoundingBox) -> Optional[BoundingBox]:
    """Intersection of two boxes, or None if they don't overlap."""
    minx, maxx = max(box.minx, roi.minx), min(box.maxx, roi.maxx)
    miny, maxy = max(box.miny, roi.miny), min(box.maxy, roi.maxy)
    if minx > maxx or miny > maxy:
        return None
    return BoundingBox(minx, maxx, miny, maxy, box.mint, box.maxt)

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

class RandomIntersectingRoiGeoSampler(GeoSampler):
    """
    Randomly samples boxes that overlap the given ROIs by at least `min_overlap`
    (fraction of the *box* area lying inside the ROI).

    min_overlap = 1.0 -> box fully inside the ROI (original behaviour)
    min_overlap = 0.5 -> at least 50% of the box inside the ROI
    min_overlap -> 0  -> any non-empty intersection
    """

    def __init__(
        self,
        dataset: GeoDataset,
        size: Union[Tuple[float, float], float],
        length: Optional[int],
        rois: Optional[List[BoundingBox]] = None,
        units: Units = Units.PIXELS,
        min_overlap: float = 0.5,
        clip_to_dataset: bool = True,
        max_tries: int = 100,
    ) -> None:
        super().__init__(dataset, rois)
        if not 0.0 <= min_overlap <= 1.0:
            raise ValueError("min_overlap must be in [0, 1]")

        self.size = _to_tuple(size)
        if units == Units.PIXELS:
            self.size = (self.size[0] * self.res, self.size[1] * self.res)

        self.min_overlap = min_overlap
        self.clip_to_dataset = clip_to_dataset
        self.max_tries = max_tries
        self.global_bounds = BoundingBox(*dataset.index.bounds)

        h, w = self.size
        eps = 1e-9
        self.regions: List[BoundingBox] = []
        areas = []
        self.length = 0

        for roi in self.rois:
            for hit in self.index.intersection(tuple(roi), objects=True):
                # make sure we work on (tile ∩ ROI), not on the whole tile
                region = _clip(BoundingBox(*hit.bounds), roi)
                if region is None:
                    continue

                rw, rh = region.maxx - region.minx, region.maxy - region.miny
                # best overlap fraction a box can possibly reach in this region
                max_frac = min(1.0, rw / w) * min(1.0, rh / h)
                if max_frac < max(min_overlap, eps) - eps:
                    continue  # region too small to ever satisfy the constraint

                if region.area > 0:
                    rows, cols = tile_to_chips(region, self.size)
                    self.length += rows * cols
                else:
                    self.length += 1
                self.regions.append(region)
                areas.append(max(region.area, eps))

        if not self.regions:
            raise RuntimeError("No ROI region can satisfy the size / min_overlap constraint.")

        if length is not None:
            self.length = length

        areas = np.asarray(areas, dtype=float)
        self.p = areas / areas.sum()  # area-weighted choice of region

    def _random_box(self, region: BoundingBox) -> BoundingBox:
        h, w = self.size
        f = self.min_overlap

        # range allowed for the box's min corner
        x_lo, x_hi = region.minx - w * (1 - f), region.maxx - w * f
        y_lo, y_hi = region.miny - h * (1 - f), region.maxy - h * f

        if self.clip_to_dataset:  # keep the box inside the dataset extent
            g = self.global_bounds
            x_lo, x_hi = max(x_lo, g.minx), min(x_hi, g.maxx - w)
            y_lo, y_hi = max(y_lo, g.miny), min(y_hi, g.maxy - h)

        nx = max(0, int((x_hi - x_lo) // self.res))
        ny = max(0, int((y_hi - y_lo) // self.res))

        for _ in range(self.max_tries):
            minx = x_lo + np.random.randint(0, nx) * self.res
            miny = y_lo + np.random.randint(0, ny) * self.res

            # exact fraction of the box area inside the region
            ix = min(minx + w, region.maxx) - max(minx, region.minx)
            iy = min(miny + h, region.maxy) - max(miny, region.miny)
            if ix <= 0 or iy <= 0:
                continue
            if (ix * iy) / (w * h) >= f - 1e-9:
                return BoundingBox(minx, minx + w, miny, miny + h, region.mint, region.maxt)

        raise RuntimeError(
            f"Could not find a box with >= {f:.0%} overlap after {self.max_tries} tries."
        )

    def __iter__(self) -> Iterator[BoundingBox]:
        for _ in range(len(self)):
            region = self.regions[np.random.choice(len(self.regions), p=self.p)]
            yield self._random_box(region)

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
    
class MultipleGridGeoSamplerT(GeoSampler):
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
        self.dataset_bounds = dataset.bounds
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
            for _ in range(1, rows-1):
                for _ in range(1, cols-1):
                    self.length += 1

    def __iter__(self) -> Iterator[BoundingBox]:
        # For each tile...
        for hit in self.hits:
            bounds = hit
            rows, cols = tile_to_chips(bounds, self.size, self.stride)
            mint = bounds.mint
            maxt = bounds.maxt

            # For each row...
            for i in range(1, rows-1):
                miny = bounds.miny + i * self.stride[0]
                maxy = miny + self.size[0]

                # For each column...
                for j in range(1, cols-1):
                    minx = bounds.minx + j * self.stride[1]
                    maxx = minx + self.size[1]
                    if self.dataset_bounds.minx <= minx and self.dataset_bounds.miny <= miny and self.dataset_bounds.maxx >= maxx and self.dataset_bounds.maxy >= maxy :
                        yield BoundingBox(minx, maxx, miny, maxy, mint, maxt)

    def __len__(self) -> int:
        return self.length