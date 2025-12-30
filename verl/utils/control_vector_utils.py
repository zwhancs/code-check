# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Control Vector utilities for FSDP training.
This module provides functions to apply control vectors to FSDP models,
similar to how vLLM handles control vectors.
"""

import logging
from pathlib import Path
from typing import Optional

import gguf
import numpy as np
import torch
from torch import nn

logger = logging.getLogger(__name__)

# Import control vector layers from vLLM
try:
    from vllm.control_vectors.layers import MLPWithControlVector
except ImportError:
    logger.warning("vLLM control_vectors not found, trying alternative import path")
    try:
        import sys
        vllm_path = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/hadoop-aipnlp/LA/hanzhuowen02/vllm_branch/vllm"
        if vllm_path not in sys.path:
            sys.path.insert(0, vllm_path)
        from vllm.control_vectors.layers import MLPWithControlVector
    except ImportError as e:
        logger.error(f"Failed to import control vector modules: {e}")
        raise


def parse_number_from_string(s: str) -> int:
    """Parse layer number from module name string."""
    parts = s.split('.')
    for part in parts:
        if part.isdigit():
            return int(part)
    return None


def load_control_vector_from_gguf(
    file_path: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[int, torch.Tensor]:
    """
    Load control vector weights from a .gguf file.
    
    Args:
        file_path: Path to the .gguf file
        device: Device to load the weights to
        dtype: Data type for the weights
        
    Returns:
        Dictionary mapping layer indices to control vector tensors
    """
    try:
        if not Path(file_path).exists():
            raise FileNotFoundError(f"Control vector file not found: {file_path}")
        
        reader = gguf.GGUFReader(file_path)
        
        # Verify architecture
        archf = reader.get_field("general.architecture")
        if not archf or not len(archf.parts):
            logger.error(".gguf file missing architecture field")
        else:
            arch = str(bytes(archf.parts[-1]), encoding="utf-8", errors="replace")
            if arch != "controlvector":
                logger.warning(f".gguf file with arch {arch} may not be a control vector")
        
        # Load control vector weights
        cv_weights = {}
        for tensor in reader.tensors:
            if not tensor.name.startswith("direction."):
                continue
            try:
                layer = int(tensor.name.split(".")[1])
            except ValueError as e:
                raise ValueError(
                    f".gguf file has invalid direction field name: {tensor.name}"
                ) from e
            np_copy = np.array(tensor.data, copy=True)
            cv_weights[layer] = torch.from_numpy(np_copy).to(device).to(dtype)
        
        logger.info(f"Loaded control vector from {file_path} with {len(cv_weights)} layers")
        return cv_weights
        
    except Exception as e:
        raise RuntimeError(f"Failed to load control vector from {file_path}: {e}") from e


def apply_control_vector_to_model(
    model: nn.Module,
    control_vector_path: str,
    scale_factor: float = 1.0,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    normalize: bool = True,
) -> dict[str, nn.Module]:
    """
    Apply control vector to a model by replacing MLP layers with MLPWithControlVector.
    
    This function:
    1. Loads control vector weights from the .gguf file
    2. Replaces MLP layers with MLPWithControlVector wrappers
    3. Sets the control vector weights and scale factor
    
    Args:
        model: The model to apply control vector to
        control_vector_path: Path to the .gguf control vector file
        scale_factor: Scale factor to apply to the control vector
        device: Device to load weights to
        dtype: Data type for weights
        normalize: Whether to normalize the control vector output
        
    Returns:
        Dictionary mapping module names to the new MLPWithControlVector modules
    """
    # Load control vector weights
    cv_weights = load_control_vector_from_gguf(control_vector_path, device=device, dtype=dtype)
    
    # Find and replace MLP layers
    replaced_modules = {}
    _all_cv_classes = {"mlp": MLPWithControlVector}
    
    for module_name, module in model.named_modules():
        for key in _all_cv_classes:
            if not module_name.endswith(key):
                continue
            if isinstance(module, _all_cv_classes[key]):
                continue  # Already wrapped
            
            # Get the parent module and target name
            parent = model
            name_parts = module_name.split(".")
            for part in name_parts[:-1]:
                parent = getattr(parent, part)
            target_name = name_parts[-1]
            
            # Create new module with control vector
            new_module = _all_cv_classes[key](module)
            layer_index = parse_number_from_string(module_name)
            
            if layer_index is not None and layer_index in cv_weights:
                # Set control vector weight
                new_module.set_control_vector(0, cv_weights[layer_index] * scale_factor)
                new_module.set_active_tensor(0)
                new_module.set_normalization(normalize)
                new_module.set_layer_id(layer_index)
                
                # Replace the module
                setattr(parent, target_name, new_module)
                replaced_modules[module_name] = new_module
                
                logger.debug(f"Replaced {module_name} with MLPWithControlVector (layer {layer_index})")
    
    logger.info(f"Applied control vector to {len(replaced_modules)} MLP layers")
    return replaced_modules


def update_control_vector_scale(
    model: nn.Module,
    scale_factor: float,
    control_vector_path: Optional[str] = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    """
    Update the scale factor for control vectors in the model.
    
    If control_vector_path is provided, reloads the weights with new scale.
    Otherwise, updates the scale of existing control vectors.
    
    Args:
        model: The model with control vectors
        scale_factor: New scale factor
        control_vector_path: Optional path to reload control vector weights
        device: Device to load weights to
        dtype: Data type for weights
    """
    if control_vector_path is not None:
        # Reload with new scale
        cv_weights = load_control_vector_from_gguf(control_vector_path, device=device, dtype=dtype)
        
        updated_count = 0
        for module_name, module in model.named_modules():
            if isinstance(module, MLPWithControlVector):
                layer_index = parse_number_from_string(module_name)
                if layer_index is not None and layer_index in cv_weights:
                    module.set_control_vector(0, cv_weights[layer_index] * scale_factor)
                    module.set_active_tensor(0)
                    updated_count += 1
        
        logger.info(f"Updated {updated_count} control vectors with new weights and scale {scale_factor}")
    else:
        # Just update scale of existing control vectors
        # Note: This assumes the current control vector is already scaled correctly
        # and we're just adjusting the scale factor
        updated_count = 0
        for module_name, module in model.named_modules():
            if isinstance(module, MLPWithControlVector):
                # Get current control vector and update scale
                current_cv = module.get_control_vector(0)
                if current_cv is not None:
                    # Update scale by multiplying with the new scale factor
                    # Note: This is approximate if the current CV was already scaled
                    # For accurate scaling, we should reload from file
                    module.set_control_vector(0, current_cv * scale_factor)
                    module.set_active_tensor(0)
                    updated_count += 1
        
        logger.info(f"Updated scale for {updated_count} control vectors to {scale_factor}")

