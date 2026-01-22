"""
Metrics computation for sequence tasks.
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from typing import Dict, Tuple


def compute_sequence_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    task: str = "next_token",
) -> Dict[str, float]:
    """
    Compute metrics for sequence tasks.
    
    Args:
        predictions: Model predictions
        targets: Ground truth targets
        task: Task type ("next_token", "classification")
    
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    if task == "next_token":
        # For next token prediction, compute accuracy
        if len(predictions.shape) == 3:  # (batch, seq_len, vocab_size)
            pred_tokens = predictions.argmax(axis=-1)
        else:
            pred_tokens = predictions
        
        accuracy = (pred_tokens == targets).mean()
        metrics['accuracy'] = float(accuracy)
        
        # Per-position accuracy
        if len(pred_tokens.shape) == 2:
            per_position_acc = (pred_tokens == targets).mean(axis=0)
            metrics['per_position_accuracy'] = per_position_acc.tolist()
        
        # Perplexity (if we have logits)
        if len(predictions.shape) == 3:
            # Convert logits to probabilities
            probs = torch.softmax(torch.tensor(predictions), dim=-1).numpy()
            # Get probability of correct token
            correct_probs = np.take_along_axis(
                probs,
                targets[..., np.newaxis],
                axis=-1
            ).squeeze(-1)
            # Avoid log(0)
            correct_probs = np.clip(correct_probs, 1e-10, 1.0)
            # Compute perplexity
            perplexity = np.exp(-np.log(correct_probs).mean())
            metrics['perplexity'] = float(perplexity)
    
    elif task == "classification":
        # Binary or multi-class classification
        if len(predictions.shape) == 2:  # (batch, num_classes)
            pred_classes = predictions.argmax(axis=-1)
        else:
            pred_classes = predictions
        
        accuracy = accuracy_score(targets, pred_classes)
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets,
            pred_classes,
            average='binary' if len(np.unique(targets)) == 2 else 'macro',
            zero_division=0,
        )
        
        metrics['accuracy'] = float(accuracy)
        metrics['precision'] = float(precision)
        metrics['recall'] = float(recall)
        metrics['f1'] = float(f1)
    
    else:
        # Generic metrics
        mse = np.mean((predictions - targets) ** 2)
        mae = np.mean(np.abs(predictions - targets))
        metrics['mse'] = float(mse)
        metrics['mae'] = float(mae)
    
    return metrics


def compute_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> float:
    """
    Compute cross-entropy loss for sequence prediction.
    
    Args:
        logits: Model logits of shape (batch, seq_len, vocab_size)
        targets: Target token indices of shape (batch, seq_len)
        ignore_index: Index to ignore in loss computation
    
    Returns:
        Average cross-entropy loss
    """
    criterion = torch.nn.CrossEntropyLoss(ignore_index=ignore_index)
    
    # Reshape for loss computation
    batch_size, seq_len, vocab_size = logits.shape
    logits_flat = logits.view(-1, vocab_size)
    targets_flat = targets.view(-1)
    
    loss = criterion(logits_flat, targets_flat)
    return loss.item()
