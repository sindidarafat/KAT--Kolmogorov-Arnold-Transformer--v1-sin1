"""
Training utilities and helper functions.
"""

import os
import random
import yaml
import json
import torch
import numpy as np
from typing import Dict, Any, Optional, List
from pathlib import Path


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: Optional[str] = None) -> str:
    """
    Get the device to use for training.
    
    Args:
        device: Specific device to use ("cuda", "cpu", "mps"), or None for auto-detect
    
    Returns:
        Device string
    """
    if device is not None:
        return device
    
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file
    
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def ensure_dirs(paths: List[str]):
    """Ensure directories exist."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str,
    metadata: Optional[Dict[str, Any]] = None,
):
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer to save
        epoch: Current epoch
        loss: Current loss
        path: Path to save checkpoint
        metadata: Additional metadata to save
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    
    if metadata:
        checkpoint.update(metadata)
    
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, Any]:
    """
    Load model checkpoint.
    
    Args:
        path: Path to checkpoint
        model: Model to load state into
        optimizer: Optional optimizer to load state into
    
    Returns:
        Checkpoint dictionary
    """
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded from {path}")
    return checkpoint


class MetricsLogger:
    """Simple metrics logger for tracking training progress."""
    
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        self.metrics = {}
        ensure_dirs([log_dir])
    
    def log(self, epoch: int, metrics: Dict[str, float]):
        """Log metrics for an epoch."""
        if epoch not in self.metrics:
            self.metrics[epoch] = {}
        self.metrics[epoch].update(metrics)
    
    def save(self, filename: str = "metrics.json"):
        """Save metrics to JSON file."""
        path = os.path.join(self.log_dir, filename)
        with open(path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        print(f"Metrics saved to {path}")
    
    def load(self, filename: str = "metrics.json"):
        """Load metrics from JSON file."""
        path = os.path.join(self.log_dir, filename)
        if os.path.exists(path):
            with open(path, 'r') as f:
                self.metrics = json.load(f)
            print(f"Metrics loaded from {path}")
        else:
            print(f"No metrics file found at {path}")
    
    def get_history(self, metric_name: str) -> List[float]:
        """Get history of a specific metric."""
        return [
            self.metrics[epoch].get(metric_name, 0)
            for epoch in sorted(self.metrics.keys(), key=int)
        ]


def print_model_summary(model: torch.nn.Module, model_name: str = "Model"):
    """Print model summary."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n{'='*60}")
    print(f"{model_name} Summary")
    print(f"{'='*60}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"{'='*60}\n")


def get_experiment_name(config: Dict[str, Any], model_type: str) -> str:
    """Generate experiment name from config."""
    task = config.get('task', 'sequence')
    pattern = config.get('pattern', 'default')
    return f"{model_type}_{task}_{pattern}"


def create_causal_mask(seq_len: int, device: str) -> torch.Tensor:
    """
    Create causal (autoregressive) attention mask.
    
    Args:
        seq_len: Sequence length
        device: Device to create tensor on
    
    Returns:
        Causal mask of shape (1, 1, seq_len, seq_len)
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)  # Add batch and head dimensions


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Count model parameters.
    
    Returns:
        Dictionary with total, trainable, and non-trainable parameter counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable
    
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': non_trainable,
    }
