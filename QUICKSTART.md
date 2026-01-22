# KAT Quick Start Guide

Welcome to KAT (Kolmogorov-Arnold Transformer)! This guide will get you up and running in 5 minutes.

## What is KAT?

KAT is a transformer model that uses **KAN (Kolmogorov-Arnold Network) layers** instead of standard linear layers. This makes it:
- 🔍 **More Interpretable**: Spline-based functions you can visualize
- 🎯 **Better for Smooth Patterns**: Learns continuous functions naturally
- 📊 **Easy to Compare**: Built-in baseline transformer for comparison

## Installation (2 minutes)

```bash
# 1. Navigate to KAT directory
cd c:\Users\User\Downloads\thesis\KAT

# 2. Create virtual environment
python -m venv venv

# 3. Activate environment
.\venv\Scripts\Activate.ps1   # Windows PowerShell
# source venv/bin/activate     # Linux/Mac

# 4. Install dependencies
pip install -r requirements.txt
```

## Run Your First Experiment (1 minute)

### Option 1: Using Scripts (Easiest)

```bash
# Windows
.\scripts\run_sequence.bat

# Linux/Mac
chmod +x scripts/run_sequence.sh
./scripts/run_sequence.sh
```

### Option 2: Using Python Directly

```bash
python -m src.train.train_sequence --config configs/sequence.yaml
```

This will:
1. ✅ Train a KAT model
2. ✅ Train a baseline Transformer
3. ✅ Compare performance
4. ✅ Generate plots in `outputs/plots/`
5. ✅ Save models in `outputs/checkpoints/`

## Understanding the Output

After running, you'll see:

```
outputs/
├── plots/
│   ├── kat_loss.png          # KAT training curves
│   ├── baseline_loss.png     # Baseline training curves
│   └── comparison.png        # Side-by-side comparison
├── checkpoints/
│   ├── KAT_best.pt          # Best KAT model
│   └── Baseline_best.pt     # Best baseline model
└── summary.json             # Detailed results
```

## Try Different Tasks

### 1. Repeating Pattern (Default)
```bash
python -m src.train.train_sequence --config configs/sequence.yaml
```
Task: Learn sequences like [1,2,3,1,2,3,1,2,3...]

### 2. Classification
```bash
python -m src.train.train_sequence --config configs/classification.yaml
```
Task: Classify sequences by sum parity (even/odd)

### 3. Arithmetic Progression
```bash
python -m src.train.train_sequence --config configs/arithmetic.yaml
```
Task: Learn arithmetic sequences like [2,4,6,8,10...]

### 4. Run All Experiments
```bash
# Windows
.\scripts\run_all.bat

# Linux/Mac
./scripts/run_all.sh
```

## Customize Your Experiment

Edit any config file in `configs/`:

```yaml
# configs/sequence.yaml

# Change these to experiment
num_train: 10000        # More data = better learning
num_epochs: 50          # More epochs = longer training
d_model: 128           # Larger = more capacity
grid_size: 5           # Larger = more expressive KAN
learning_rate: 0.001   # Adjust if not converging
```

## Common Issues

### Issue: CUDA out of memory
**Solution**: In config file, set:
```yaml
batch_size: 32   # Reduce from 64
d_model: 64      # Reduce from 128
```

### Issue: Slow training
**Solution**: 
```yaml
grid_size: 3     # Reduce from 5
num_layers: 2    # Reduce from 3
```

### Issue: Training not converging
**Solution**:
```yaml
learning_rate: 0.0005   # Reduce learning rate
num_epochs: 100         # Train longer
```

## Next Steps

1. **Check the main README**: `README.md` has detailed documentation
2. **Modify patterns**: Edit `src/data/sequence.py` for custom data
3. **Visualize attention**: Use `plot_attention_heatmap()` from `src/eval/plots.py`
4. **Experiment with architecture**: Adjust layers, heads, dimensions in configs

## Key Files to Know

- `configs/` - Experiment settings (START HERE)
- `src/models/kat.py` - KAT model implementation
- `src/models/mlp.py` - Baseline transformer
- `src/train/train_sequence.py` - Training loop
- `outputs/summary.json` - Results after training

## Getting Help

1. Check `README.md` for detailed docs
2. Look at example configs in `configs/`
3. Read code comments in source files
4. Compare with `KAN-sin/` project structure

## What Makes KAT Different?

**Standard Transformer:**
```
Q = W_q @ X + b_q    # Linear projection
```

**KAT:**
```
Q = KAN(X)           # Learnable spline function
  = spline(X) + W@X  # Both flexible AND linear
```

This hybrid approach gives you:
- Flexibility of neural networks
- Interpretability of splines
- Performance on smooth patterns

---

**You're ready to go! Run your first experiment now! 🚀**

```bash
.\scripts\run_sequence.bat
```
