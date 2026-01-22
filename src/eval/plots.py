"""
Plotting utilities for visualization.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from typing import List, Optional, Dict
import seaborn as sns


def plot_loss_curve(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Optional[str] = None,
    title: str = "Training and Validation Loss",
):
    """
    Plot training and validation loss curves.
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        save_path: Path to save the plot
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, 'b-o', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-s', label='Validation Loss', linewidth=2)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved loss curve to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_attention_heatmap(
    attention_weights: torch.Tensor,
    save_path: Optional[str] = None,
    title: str = "Attention Weights",
    tokens: Optional[List[str]] = None,
):
    """
    Plot attention weight heatmap.
    
    Args:
        attention_weights: Attention weights of shape (seq_len, seq_len) or (heads, seq_len, seq_len)
        save_path: Path to save the plot
        title: Plot title
        tokens: Optional list of token strings for labels
    """
    # If multi-head, average across heads
    if len(attention_weights.shape) == 4:  # (batch, heads, seq, seq)
        attention_weights = attention_weights[0].mean(dim=0)  # Take first sample, average heads
    elif len(attention_weights.shape) == 3:  # (heads, seq, seq)
        attention_weights = attention_weights.mean(dim=0)
    
    # Convert to numpy
    if isinstance(attention_weights, torch.Tensor):
        attention_weights = attention_weights.detach().cpu().numpy()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(
        attention_weights,
        cmap='viridis',
        annot=False,
        fmt='.2f',
        cbar=True,
        square=True,
        ax=ax,
    )
    
    ax.set_xlabel('Key Position', fontsize=12)
    ax.set_ylabel('Query Position', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    if tokens:
        ax.set_xticklabels(tokens, rotation=45, ha='right')
        ax.set_yticklabels(tokens, rotation=0)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved attention heatmap to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_comparison_bar(
    metrics_dict: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    title: str = "Model Comparison",
):
    """
    Plot bar chart comparing metrics across models.
    
    Args:
        metrics_dict: Dictionary of {model_name: {metric_name: value}}
        save_path: Path to save the plot
        title: Plot title
    """
    models = list(metrics_dict.keys())
    metric_names = list(next(iter(metrics_dict.values())).keys())
    
    x = np.arange(len(metric_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, model in enumerate(models):
        values = [metrics_dict[model].get(metric, 0) for metric in metric_names]
        offset = width * (i - len(models) / 2 + 0.5)
        ax.bar(x + offset, values, width, label=model)
    
    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison chart to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_sequence_predictions(
    inputs: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
    num_examples: int = 5,
    save_path: Optional[str] = None,
    title: str = "Sequence Predictions",
):
    """
    Plot input sequences with their targets and predictions.
    
    Args:
        inputs: Input sequences of shape (batch, seq_len)
        targets: Target sequences
        predictions: Predicted sequences
        num_examples: Number of examples to plot
        save_path: Path to save the plot
        title: Plot title
    """
    num_examples = min(num_examples, len(inputs))
    
    fig, axes = plt.subplots(num_examples, 1, figsize=(12, 2 * num_examples))
    if num_examples == 1:
        axes = [axes]
    
    for i in range(num_examples):
        ax = axes[i]
        
        # Plot input, target, and prediction
        seq_len = len(inputs[i])
        x = np.arange(seq_len)
        
        ax.plot(x, inputs[i], 'b-o', label='Input', markersize=4)
        
        if len(targets.shape) == 1:  # Classification
            ax.axhline(y=targets[i], color='g', linestyle='--', label=f'Target: {targets[i]}')
            ax.axhline(y=predictions[i], color='r', linestyle=':', label=f'Pred: {predictions[i]}')
        else:  # Sequence
            target_x = np.arange(len(targets[i]))
            ax.plot(target_x, targets[i], 'g-s', label='Target', markersize=4)
            ax.plot(target_x, predictions[i], 'r-^', label='Prediction', markersize=4)
        
        ax.set_xlabel('Position')
        ax.set_ylabel('Value')
        ax.set_title(f'Example {i+1}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved predictions plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    title: str = "Training History",
):
    """
    Plot multiple metrics from training history.
    
    Args:
        history: Dictionary of {metric_name: [values_per_epoch]}
        save_path: Path to save the plot
        title: Plot title
    """
    num_metrics = len(history)
    fig, axes = plt.subplots((num_metrics + 1) // 2, 2, figsize=(15, 4 * ((num_metrics + 1) // 2)))
    axes = axes.flatten() if num_metrics > 1 else [axes]
    
    for idx, (metric_name, values) in enumerate(history.items()):
        ax = axes[idx]
        epochs = range(1, len(values) + 1)
        ax.plot(epochs, values, 'b-o', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel(metric_name, fontsize=10)
        ax.set_title(metric_name.replace('_', ' ').title(), fontsize=12)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(num_metrics, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training history to {save_path}")
    else:
        plt.show()
    
    plt.close()
