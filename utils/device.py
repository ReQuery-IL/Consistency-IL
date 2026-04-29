from __future__ import annotations

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_device_info() -> None:
    if DEVICE.type == "cuda":
        name = torch.cuda.get_device_name(0)
        mem  = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"Device: CUDA — {name} ({mem:.1f} GB)")
    else:
        print("Device: CPU")
