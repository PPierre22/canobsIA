"""Choice of the torch device (CUDA GPU, Apple GPU or CPU)."""


def resolve(device="auto"):
    """'auto' -> 'cuda' if a CUDA GPU is usable, else 'mps' (Apple), else 'cpu'. Other values are checked."""
    import torch
    device = (device or "auto").lower()
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("device='cuda' asked, but torch sees no CUDA GPU (CPU build of torch, or driver problem). "
                         "Use device='cpu', or reinstall the environment with canobsIA::cia_setup(gpu = 'cuda').")
    return device


def describe():
    """Torch build and GPUs seen (for info / diagnosis)."""
    import torch
    out = {"torch_cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(), "gpus": []}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out["gpus"].append({"name": p.name, "memory_gb": round(p.total_memory / 1024 ** 3, 1)})
    out["device_auto"] = resolve("auto")
    return out
