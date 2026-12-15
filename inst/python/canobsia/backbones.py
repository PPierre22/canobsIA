"""
Frozen vision backbones used to compute feature maps.

Each entry gives the timm model, its patch size, the size of its input tiles and the normalisation of its inputs.
Pretrained weights are downloaded by timm from the Hugging Face Hub at first use (then cached), or read from a
local file (`weights=`) for computers without internet access.
"""
from dataclasses import dataclass

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class BackboneSpec:
    timm_name: str
    patch_size: int
    tile_size: int       # pixels of the input tiles (multiple of patch_size)
    embed_dim: int
    licence: str
    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD


BACKBONES = {
    # backbone of the feature maps of DL_pheno (feature_maps_gen.py), used by the deciduousness regression
    "dinov2_vits14": BackboneSpec("vit_small_patch14_dinov2.lvd142m", 14, 518, 384, "Apache-2.0"),
    "dinov2_vitb14": BackboneSpec("vit_base_patch14_dinov2.lvd142m", 14, 518, 768, "Apache-2.0"),
}


def spec(name):
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; available: {', '.join(BACKBONES)}")
    return BACKBONES[name]


def load(name, weights=None, device="cpu"):
    """Frozen model (eval mode, no gradients) on `device`, and its BackboneSpec."""
    import os
    import warnings
    # the weights of DINOv2 are public: no Hugging Face account / token is needed, the notice about
    # "unauthenticated requests" is only about rate limits. Downloaded once (~90 MB), then read from the cache.
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
    import timm
    import torch
    s = spec(name)
    model = timm.create_model(s.timm_name, pretrained=weights is None, img_size=s.tile_size)
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False).to(device)
    return model, s
