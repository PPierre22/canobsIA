"""
Frozen vision backbones used to compute feature maps.

Each entry gives the timm model, its patch size, the default size of its input tiles and stride, the
normalisation of its inputs, its licence and where its weights come from.

Weights are found, in this order:
  1. the file given with `weights=` (a .pth / .pth.tar / .safetensors state dict);
  2. `<weights_dir>/<backbone>.safetensors` (or .pth), weights_dir being the argument, or the environment variable
     CANOBSIA_WEIGHTS_DIR: this is how computers without internet (ADASTRA nodes) are used, after
     `python -m canobsia weights --out <dir>` on a computer with internet;
  3. the Hugging Face Hub, through timm (downloaded once, then read from the cache), for public weights.
Backbones with `hub=False` (PlantNet) only exist as local files.

Some local backbones are not timm models: their architecture is defined in a Python file given with their
weights (`timm_module`). That file is looked for next to the weights file, then in weights_dir; importing it
registers the model in timm.
"""
import dataclasses
import hashlib
import os
from dataclasses import dataclass

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# DINOv3 satellite (SAT-493M) models were trained on Maxar RGB with their own statistics (timm pretrained_cfg)
SAT493M_MEAN = (0.430, 0.411, 0.296)
SAT493M_STD = (0.213, 0.156, 0.143)
# Pl@ntNet DINOv3 ViT-L/16 (unpublished foundation model): statistics of its pretrained_cfg
PLANTNET_D3_MEAN = (0.442, 0.469, 0.326)
PLANTNET_D3_STD = (0.235, 0.221, 0.232)


@dataclass(frozen=True)
class BackboneSpec:
    timm_name: str
    patch_size: int
    tile_size: int       # default pixels of the input tiles (multiple of patch_size)
    embed_dim: int
    licence: str
    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD
    hub: bool = True     # pretrained weights available from the Hugging Face Hub through timm
    description: str = ""
    timm_module: str = ""  # Python file that defines (and registers in timm) a model that timm does not have

    @property
    def stride(self):
        """Default stride: about a quarter of the tile, in whole patches (126 px for 518 / 14, 128 for 512 / 16)."""
        return max(1, round(self.tile_size / 4 / self.patch_size)) * self.patch_size


_D2 = "DINOv2 (Meta, LVD-142M, 2023)"
_D3 = "DINOv3 (Meta, LVD-1689M web images, 2025)"
_D3S = "DINOv3 (Meta, SAT-493M Maxar satellite images 0.6 m, 2025)"
_LIC3 = "DINOv3 License (Meta; commercial use allowed, read its terms)"

BACKBONES = {
    # backbone of the feature maps of DL_pheno (feature_maps_gen.py) and of the article: the deciduousness
    # regression was trained on it
    "dinov2_vits14": BackboneSpec("vit_small_patch14_dinov2.lvd142m", 14, 518, 384, "Apache-2.0",
                                  description=_D2 + ", ViT-S/14, 21 M parameters. Reference of the article."),
    "dinov2_vitb14": BackboneSpec("vit_base_patch14_dinov2.lvd142m", 14, 518, 768, "Apache-2.0",
                                  description=_D2 + ", ViT-B/14, 86 M parameters."),
    "dinov2_vitl14": BackboneSpec("vit_large_patch14_dinov2.lvd142m", 14, 518, 1024, "Apache-2.0",
                                  description=_D2 + ", ViT-L/14, 300 M parameters."),
    # with 4 register tokens: cleaner feature maps (no high-norm artefact tokens), Darcet et al. 2024
    "dinov2_vits14_reg4": BackboneSpec("vit_small_patch14_reg4_dinov2.lvd142m", 14, 518, 384, "Apache-2.0",
                                       description=_D2 + " with registers, ViT-S/14."),
    "dinov2_vitb14_reg4": BackboneSpec("vit_base_patch14_reg4_dinov2.lvd142m", 14, 518, 768, "Apache-2.0",
                                       description=_D2 + " with registers, ViT-B/14."),
    # Pl@ntNet PlantCLEF 2024: DINOv2 ViT-B/14 reg4 fine-tuned on 1.4 M plant photos (7806 species).
    # Weights: zenodo.org/records/10848263 (CC BY 4.0), file .../model_best.pth.tar (classification head dropped)
    "dinov2_vitb14_reg4_plantnet": BackboneSpec(
        "vit_base_patch14_reg4_dinov2.lvd142m", 14, 518, 768, "CC-BY-4.0 (Pl@ntNet, PlantCLEF 2024)", hub=False,
        description="DINOv2 ViT-B/14 reg4 fine-tuned on plant photos by Pl@ntNet (PlantCLEF 2024). "
                    "Local weights only (weights=)."),
    # DINOv3: patch 16, so tiles of 512 px and strides that are multiples of 16; 4 registers
    "dinov3_vits16": BackboneSpec("vit_small_patch16_dinov3.lvd1689m", 16, 512, 384, _LIC3,
                                  description=_D3 + ", ViT-S/16, 21 M parameters."),
    "dinov3_vits16plus": BackboneSpec("vit_small_plus_patch16_dinov3.lvd1689m", 16, 512, 384, _LIC3,
                                      description=_D3 + ", ViT-S+/16, 29 M parameters."),
    "dinov3_vitb16": BackboneSpec("vit_base_patch16_dinov3.lvd1689m", 16, 512, 768, _LIC3,
                                  description=_D3 + ", ViT-B/16, 86 M parameters."),
    "dinov3_vitl16": BackboneSpec("vit_large_patch16_dinov3.lvd1689m", 16, 512, 1024, _LIC3,
                                  description=_D3 + ", ViT-L/16, 300 M parameters."),
    "dinov3_vitl16_sat": BackboneSpec("vit_large_patch16_dinov3.sat493m", 16, 512, 1024, _LIC3,
                                      SAT493M_MEAN, SAT493M_STD,
                                      description=_D3S + ", ViT-L/16, 300 M parameters."),
    # Pl@ntNet: early version of their coming foundation model, DINOv3 ViT-L/16 (4 registers, RoPE) trained on
    # plant photos; not published. Files from Pl@ntNet: plantnet_dinov3_290m_timm.pth (weights) and
    # plantnet_dinov3_models.py (architecture), kept together in one folder. Internal use only.
    "dinov3_vitl16_plantnet": BackboneSpec(
        "plantnet_dinov3_vit_large_patch16_290m", 16, 512, 1024, "Pl@ntNet, unpublished: internal use only",
        PLANTNET_D3_MEAN, PLANTNET_D3_STD, hub=False, timm_module="plantnet_dinov3_models.py",
        description="Pl@ntNet foundation model (early version), DINOv3 ViT-L/16 trained on plant photos, "
                    "about 300 M parameters. Local weights only (weights=), with plantnet_dinov3_models.py "
                    "in the same folder."),
}


def spec(name, tile_size=None):
    """BackboneSpec of `name`, with another tile size if given."""
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; available: {', '.join(BACKBONES)}")
    s = BACKBONES[name]
    if tile_size is not None and int(tile_size) != s.tile_size:
        tile_size = int(tile_size)
        if tile_size % s.patch_size:
            raise ValueError(f"tile_size ({tile_size}) must be a multiple of the patch size of {name} "
                             f"({s.patch_size}): e.g. {round(tile_size / s.patch_size) * s.patch_size}")
        s = dataclasses.replace(s, tile_size=tile_size)
    return s


def table():
    """List of dicts describing the backbones (for cia_backbones())."""
    out = []
    for k, s in BACKBONES.items():
        out.append({"backbone": k, "timm_name": s.timm_name, "patch_size": s.patch_size, "tile_size": s.tile_size,
                    "stride": s.stride, "embed_dim": s.embed_dim, "weights": "hub" if s.hub else "local file",
                    "licence": s.licence, "description": s.description})
    return out


def _weights_dir(weights_dir=None):
    return weights_dir or os.environ.get("CANOBSIA_WEIGHTS_DIR") or None


def local_weights(name, weights_dir=None):
    """Path of the exported weights of `name` in weights_dir (or $CANOBSIA_WEIGHTS_DIR), or None."""
    d = _weights_dir(weights_dir)
    if not d:
        return None
    for ext in (".safetensors", ".pth"):
        p = os.path.join(d, name + ext)
        if os.path.exists(p):
            return p
    return None


def _read_state(path):
    import torch
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=False)
    # checkpoints of training scripts (timm train.py): {"state_dict": ..., "state_dict_ema": ...}. The raw weights
    # ("state_dict") are used, as the usage example of Pl@ntNet does; the key used is recorded.
    key = None
    if isinstance(state, dict):
        for k in ("state_dict", "model", "state_dict_ema", "model_ema"):
            if k in state and isinstance(state[k], dict):
                state, key = state[k], k
                break
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    return {k: v for k, v in state.items() if not k.startswith("head.")}, key


def _drop_unknown_kwargs(mod):
    """
    Recent timm versions call attention modules with keyword arguments (e.g. is_causal) that the forward of a
    model file written for an older timm does not accept: those arguments are dropped (left at their default).
    """
    import functools
    import inspect
    import torch
    for obj in vars(mod).values():
        if not (inspect.isclass(obj) and issubclass(obj, torch.nn.Module) and obj.__module__ == mod.__name__):
            continue
        fwd = obj.__dict__.get("forward")
        if fwd is None:
            continue
        params = inspect.signature(fwd).parameters
        if any(p.kind == p.VAR_KEYWORD for p in params.values()):
            continue

        def make(f, names):
            @functools.wraps(f)
            def forward(self, *args, **kwargs):
                return f(self, *args, **{k: v for k, v in kwargs.items() if k in names})
            return forward
        obj.forward = make(fwd, set(params))


def _import_module(s, weights, weights_dir=None):
    """Import the Python file that defines the architecture of `s` (registers it in timm)."""
    import importlib.util
    import sys
    places = [os.path.dirname(os.path.abspath(weights))] if weights else []
    if _weights_dir(weights_dir):
        places.append(_weights_dir(weights_dir))
    for d in places:
        f = os.path.join(d, s.timm_module)
        if os.path.exists(f):
            name = os.path.splitext(s.timm_module)[0]
            if name not in sys.modules:
                spec_ = importlib.util.spec_from_file_location(name, f)
                mod = importlib.util.module_from_spec(spec_)
                sys.modules[name] = mod
                spec_.loader.exec_module(mod)
                _drop_unknown_kwargs(mod)
            return f
    raise ValueError(f"{s.timm_module} not found next to the weights ({', '.join(places) or 'no weights given'}): "
                     f"put the architecture file sent with the weights in the same folder")


def _hub(env):
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import warnings
    # public weights (DINOv2): no account / token needed, the notice is only about rate limits
    warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")


def fingerprint(model):
    """SHA-256 of the parameters and buffers of the model (identifies the weights actually used)."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().float().numpy().tobytes())
    return h.hexdigest()


def load(name, weights=None, device="cpu", tile_size=None, weights_dir=None):
    """
    Frozen model (eval mode, no gradients) on `device`, its BackboneSpec, and a dict describing where its
    weights come from (source, file, sha256 of the parameters).
    """
    _hub(os.environ)
    import timm
    s = spec(name, tile_size)
    weights = weights or local_weights(name, weights_dir)
    if weights is None and not s.hub:
        raise ValueError(f"backbone {name!r} has no public weights: give the file of its weights (weights=). "
                         f"{s.description}")
    module_file = _import_module(s, weights, weights_dir) if s.timm_module else None
    model = timm.create_model(s.timm_name, pretrained=weights is None, img_size=s.tile_size, num_classes=0)
    if weights is not None:
        state, key = _read_state(weights)
        pe = getattr(model, "pos_embed", None)
        if pe is not None and "pos_embed" in state and tuple(state["pos_embed"].shape) != tuple(pe.shape):
            # weights saved for another tile size: position embeddings resampled as timm does for hub weights
            from timm.layers import resample_abs_pos_embed
            npt = 0 if getattr(model, "no_embed_class", False) else model.num_prefix_tokens
            state["pos_embed"] = resample_abs_pos_embed(state["pos_embed"], new_size=model.patch_embed.grid_size,
                                                        num_prefix_tokens=npt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("head")]
        if missing or unexpected:
            raise ValueError(f"weights {weights} do not match {s.timm_name}: missing {missing[:5]}, "
                             f"unexpected {unexpected[:5]}")
        source = {"source": "file", "file": os.path.abspath(weights), "checkpoint_key": key}
        if module_file:
            source["module_file"] = os.path.abspath(module_file)
    else:
        cfg = getattr(model, "pretrained_cfg", {}) or {}
        source = {"source": "hub", "hf_hub_id": cfg.get("hf_hub_id"), "tag": cfg.get("tag")}
    model.eval().requires_grad_(False).to(device)
    source["sha256"] = fingerprint(model)
    return model, s, source


def export(names, out_dir):
    """Download the public weights of `names` and save them in out_dir as <name>.safetensors (for offline use)."""
    _hub(os.environ)
    import timm
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    res = []
    for n in names:
        s = spec(n)
        if not s.hub:
            res.append({"backbone": n, "status": "local only", "file": None})
            continue
        out = os.path.join(out_dir, n + ".safetensors")
        model = timm.create_model(s.timm_name, pretrained=True, img_size=s.tile_size, num_classes=0)
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, out)
        res.append({"backbone": n, "status": "saved", "file": out, "sha256": fingerprint(model)})
        print(f"[canobsia] {n}: {out}", flush=True)
    return res
