import os

import torch
from transformers import PretrainedConfig, PreTrainedModel

from .base_pe import PE, PEConfig


def build_pe(model_type_or_path: str, config: PretrainedConfig) -> PreTrainedModel:
    if model_type_or_path is None:
        return None

    ## load from pretrained model
    if config.resume_path and os.path.exists(model_type_or_path):
        assert os.path.exists(model_type_or_path), f"Resume PE path {model_type_or_path} does not exist!"
        return PE.from_pretrained(model_type_or_path, config, torch_dtype=eval(config.model_dtype))
    ## build from scratch
    else:
        print("WARNING: Building PE from scratch!")
        pe_cfg = PEConfig(model_type_or_path)
        pe = PE(pe_cfg, config).to(eval(config.model_dtype))
        return pe
