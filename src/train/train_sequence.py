"""
Training script for sequence prediction experiments.

This script trains both KAT (Kolmogorov-Arnold Transformer) and 
standard Transformer models on sequence tasks and compares their performance.

Supports:
- Next token prediction
- Sequence classification
- Customizable sequence patterns

Usage:
    python -m src.train.train_sequence --config configs/sequence.yaml
"""

import argparse
import json
import os
import sys
from typing import Dict, Tuple
import time

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.kat import KATTransformer
from src.models.mlp import StandardTransformer
from src.data.sequence import get_sequence_dataloaders
from src.eval.metrics import compute_sequence_metrics, compute_cross_entropy_loss
from src.eval.plots import (
    plot_loss_curve,
    plot_attention_heatmap,
    plot_comparison_bar,
    plot_training_history,
)
from src.train.utils import (
    set_seed,
    get_device,
    load_config,
    ensure_dirs,
    save_checkpoint,
    MetricsLogger,
    print_model_summary,
    get_experiment_name,
    create_causal_mask,
)


def train_one_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: str,
    task: str,
    use_causal_mask: bool = False,
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for sequences, targets in train_loader:
        sequences = sequences.to(device)
        targets = targets.to(device)
        
        # Create causal mask if needed
        mask = None
        if use_causal_mask:
            seq_len = sequences.size(1)
            mask = create_causal_mask(seq_len, device)
        
        optimizer.zero_grad()
        
        # Forward pass
        logits, _ = model(sequences, mask=mask)
        
        # Compute loss
        if task == "next_token":
            # Reshape for cross-entropy loss
            batch_size, seq_len, vocab_size = logits.shape
            logits_flat = logits.view(-1, vocab_size)
            targets_flat = targets.view(-1)
            loss = criterion(logits_flat, targets_flat)
        elif task == "classification":
            # Use only the last token's output for classification
            logits_last = logits[:, -1, :]  # (batch, num_classes)
            loss = criterion(logits_last, targets)
        else:
            loss = criterion(logits, targets)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


def validate(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: str,
    task: str,
    use_causal_mask: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for sequences, targets in val_loader:
            sequences = sequences.to(device)
            targets = targets.to(device)
            
            # Create causal mask if needed
            mask = None
            if use_causal_mask:
                seq_len = sequences.size(1)
                mask = create_causal_mask(seq_len, device)
            
            # Forward pass
            logits, _ = model(sequences, mask=mask)
            
            # Compute loss
            if task == "next_token":
                batch_size, seq_len, vocab_size = logits.shape
                logits_flat = logits.view(-1, vocab_size)
                targets_flat = targets.view(-1)
                loss = criterion(logits_flat, targets_flat)
                
                # Get predictions
                preds = logits.argmax(dim=-1)  # (batch, seq_len)
                all_preds.append(preds.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
                
            elif task == "classification":
                logits_last = logits[:, -1, :]
                loss = criterion(logits_last, targets)
                
                # Get predictions
                preds = logits_last.argmax(dim=-1)
                all_preds.append(preds.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
            
            total_loss += loss.item()
            n_batches += 1
    
    avg_loss = total_loss / n_batches
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    return avg_loss, all_preds, all_targets


def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    config: Dict,
    device: str,
    model_name: str,
    save_dir: str,
) -> Dict[str, any]:
    """Train a model and return results."""
    
    # Setup
    task = config.get('task', 'next_token')
    num_epochs = config.get('num_epochs', 50)
    learning_rate = config.get('learning_rate', 0.001)
    use_causal_mask = config.get('use_causal_mask', True)
    
    # Loss function
    if task == "classification":
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
    )
    
    # Metrics logger
    logger = MetricsLogger(save_dir)
    
    # Training loop
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}\n")
    
    start_time = time.time()
    
    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        
        # Train
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, task, use_causal_mask
        )
        
        # Validate
        val_loss, val_preds, val_targets = validate(
            model, val_loader, criterion, device, task, use_causal_mask
        )
        
        # Compute metrics
        metrics = compute_sequence_metrics(val_preds, val_targets, task=task)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Log metrics
        epoch_metrics = {
            'train_loss': train_loss,
            'val_loss': val_loss,
            **metrics,
        }
        logger.log(epoch, epoch_metrics)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        # Print progress
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch}/{num_epochs} ({epoch_time:.1f}s) - "
              f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
              f"Accuracy: {metrics.get('accuracy', 0):.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(save_dir, f"{model_name}_best.pt")
            save_checkpoint(
                model, optimizer, epoch, val_loss, checkpoint_path,
                metadata={'metrics': metrics}
            )
    
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.1f}s")
    
    # Save final metrics
    logger.save(f"{model_name}_metrics.json")
    
    # Final evaluation
    final_loss, final_preds, final_targets = validate(
        model, val_loader, criterion, device, task, use_causal_mask
    )
    final_metrics = compute_sequence_metrics(final_preds, final_targets, task=task)
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'final_metrics': final_metrics,
        'best_val_loss': best_val_loss,
        'training_time': total_time,
    }


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Train KAT and baseline models")
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")
    print(json.dumps(config, indent=2))
    
    # Set seed
    seed = config.get('seed', 42)
    set_seed(seed)
    
    # Get device
    device = get_device(config.get('device'))
    print(f"\nUsing device: {device}")
    
    # Create output directories
    output_dir = config.get('output_dir', 'outputs')
    save_dir = os.path.join(output_dir, 'checkpoints')
    plot_dir = os.path.join(output_dir, 'plots')
    ensure_dirs([save_dir, plot_dir])
    
    # Load data
    print("\nLoading data...")
    train_loader, val_loader = get_sequence_dataloaders(
        num_train=config.get('num_train', 10000),
        num_val=config.get('num_val', 2000),
        seq_len=config.get('seq_len', 32),
        vocab_size=config.get('vocab_size', 20),
        batch_size=config.get('batch_size', 64),
        task=config.get('task', 'next_token'),
        pattern=config.get('pattern', 'simple'),
        seed=seed,
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Model hyperparameters
    model_config = {
        'vocab_size': config.get('vocab_size', 20),
        'd_model': config.get('d_model', 128),
        'num_heads': config.get('num_heads', 4),
        'num_layers': config.get('num_layers', 3),
        'd_ff': config.get('d_ff', 512),
        'max_seq_len': config.get('seq_len', 32),
        'dropout': config.get('dropout', 0.1),
        'grid_size': config.get('grid_size', 5),
    }
    
    # Add output_dim for classification
    if config.get('task') == 'classification':
        model_config['output_dim'] = config.get('num_classes', 2)
    
    # Train KAT model
    print("\n" + "="*60)
    print("Creating KAT (Kolmogorov-Arnold Transformer)")
    print("="*60)
    kat_model = KATTransformer(**model_config, use_kan=True).to(device)
    print_model_summary(kat_model, "KAT")
    
    kat_results = train_model(
        kat_model, train_loader, val_loader, config, device, "KAT", save_dir
    )
    
    # Train baseline Transformer
    print("\n" + "="*60)
    print("Creating Standard Transformer (Baseline)")
    print("="*60)
    baseline_model = StandardTransformer(**model_config).to(device)
    print_model_summary(baseline_model, "Standard Transformer")
    
    baseline_results = train_model(
        baseline_model, train_loader, val_loader, config, device, "Baseline", save_dir
    )
    
    # Plot comparisons
    print("\n" + "="*60)
    print("Generating plots...")
    print("="*60)
    
    # Loss curves
    plot_loss_curve(
        kat_results['train_losses'],
        kat_results['val_losses'],
        save_path=os.path.join(plot_dir, 'kat_loss.png'),
        title='KAT Training Curve',
    )
    
    plot_loss_curve(
        baseline_results['train_losses'],
        baseline_results['val_losses'],
        save_path=os.path.join(plot_dir, 'baseline_loss.png'),
        title='Baseline Training Curve',
    )
    
    # Comparison
    comparison_metrics = {
        'KAT': kat_results['final_metrics'],
        'Baseline': baseline_results['final_metrics'],
    }
    plot_comparison_bar(
        comparison_metrics,
        save_path=os.path.join(plot_dir, 'comparison.png'),
        title='Model Comparison',
    )
    
    # Print final results
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    
    print(f"\nKAT Model:")
    print(f"  Parameters: {kat_model.count_parameters():,}")
    print(f"  Best Val Loss: {kat_results['best_val_loss']:.4f}")
    print(f"  Training Time: {kat_results['training_time']:.1f}s")
    for metric, value in kat_results['final_metrics'].items():
        if isinstance(value, (int, float)):
            print(f"  {metric}: {value:.4f}")
    
    print(f"\nBaseline Model:")
    print(f"  Parameters: {baseline_model.count_parameters():,}")
    print(f"  Best Val Loss: {baseline_results['best_val_loss']:.4f}")
    print(f"  Training Time: {baseline_results['training_time']:.1f}s")
    for metric, value in baseline_results['final_metrics'].items():
        if isinstance(value, (int, float)):
            print(f"  {metric}: {value:.4f}")
    
    # Save summary
    summary = {
        'config': config,
        'kat': {
            'parameters': kat_model.count_parameters(),
            'best_val_loss': kat_results['best_val_loss'],
            'training_time': kat_results['training_time'],
            'final_metrics': kat_results['final_metrics'],
        },
        'baseline': {
            'parameters': baseline_model.count_parameters(),
            'best_val_loss': baseline_results['best_val_loss'],
            'training_time': baseline_results['training_time'],
            'final_metrics': baseline_results['final_metrics'],
        },
    }
    
    summary_path = os.path.join(output_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")
    
    print("\n" + "="*60)
    print("Training complete!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
