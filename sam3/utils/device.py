# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import torch
import os

def is_cuda_available():
    return torch.cuda.is_available()

def is_mps_available():
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

def get_device(device_id=None):
    if is_cuda_available():
        if device_id is None:
            return torch.device("cuda")
        return torch.device(f"cuda:{device_id}")
    elif is_mps_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def get_device_type():
    if is_cuda_available():
        return "cuda"
    elif is_mps_available():
        return "mps"
    else:
        return "cpu"
