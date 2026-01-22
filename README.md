# KAT (Kolmogorov-Arnold Transformer)

A transformer architecture that replaces standard linear layers with **Kolmogorov-Arnold Network (KAN)** layers using learnable B-spline functions. This provides better interpretability and potentially improved performance on sequence tasks with smooth patterns.

## 🔄 System Flowchart

```mermaid
flowchart TB
    Start([Start]) --> Config[Load Configuration<br/>configs/*.yaml]
    Config --> SetupEnv[Setup Environment<br/>- Set random seed<br/>- Initialize device<br/>- Create directories]
    
    SetupEnv --> DataGen{Data Generation}
    DataGen -->|Next Token| GenSeq[Generate Sequences<br/>patterns: repeating,<br/>arithmetic, simple]
    DataGen -->|Classification| GenClass[Generate Labeled<br/>Sequences<br/>parity, contains, etc.]
    
    GenSeq --> DataLoader[Create DataLoaders<br/>Train & Validation]
    GenClass --> DataLoader
    
    DataLoader --> ModelInit{Initialize Models}
    
    ModelInit --> KAT[KAT Model]
    ModelInit --> Baseline[Baseline Transformer]
    
    KAT --> KATArch[KAT Architecture<br/>━━━━━━━━━━━━━━━<br/>Input Tokens<br/>↓<br/>Embedding + Pos Encoding<br/>↓<br/>KAT Block 1..N:<br/>├─ KAN Attention<br/>│  ├─ KAN Q/K/V Proj<br/>│  ├─ Scaled Dot Product<br/>│  └─ KAN Output Proj<br/>├─ LayerNorm<br/>├─ KAN Feed-Forward<br/>└─ Residual Connection<br/>↓<br/>KAN Output Projection<br/>↓<br/>Logits]
    
    Baseline --> BaseArch[Standard Transformer<br/>━━━━━━━━━━━━━━━<br/>Same structure but<br/>Linear layers instead<br/>of KAN layers]
    
    KATArch --> TrainKAT[Train KAT Model]
    BaseArch --> TrainBase[Train Baseline Model]
    
    TrainKAT --> TrainLoop1[Training Loop<br/>━━━━━━━━━━━━━━━<br/>For each epoch:<br/>├─ Forward pass<br/>├─ Compute loss<br/>├─ Backward pass<br/>├─ Update weights<br/>├─ Validate<br/>└─ Save best model]
    
    TrainBase --> TrainLoop2[Training Loop<br/>Same as KAT]
    
    TrainLoop1 --> EvalKAT[Evaluate KAT<br/>- Accuracy<br/>- Perplexity<br/>- Loss curves]
    TrainLoop2 --> EvalBase[Evaluate Baseline<br/>- Accuracy<br/>- Perplexity<br/>- Loss curves]
    
    EvalKAT --> Compare[Compare Results<br/>━━━━━━━━━━━━━━━<br/>├─ Performance metrics<br/>├─ Parameter count<br/>├─ Training time<br/>└─ Convergence speed]
    EvalBase --> Compare
    
    Compare --> Visualize[Generate Visualizations<br/>━━━━━━━━━━━━━━━<br/>├─ Loss curves<br/>├─ Attention heatmaps<br/>├─ Comparison charts<br/>└─ Training history]
    
    Visualize --> SaveResults[Save Results<br/>━━━━━━━━━━━━━━━<br/>├─ Model checkpoints<br/>├─ Metrics JSON<br/>├─ Plots PNG<br/>└─ Summary report]
    
    SaveResults --> End([End])
    
    style Start fill:#90EE90
    style End fill:#FFB6C1
    style KAT fill:#87CEEB
    style Baseline fill:#DDA0DD
    style Compare fill:#FFD700
    style Visualize fill:#FFA07A
    style SaveResults fill:#98FB98
```

### KAN Layer Detail

```mermaid
flowchart LR
    Input[Input x] --> Split{KAN Layer}
    
    Split --> Path1[Spline Path<br/>━━━━━━━━━━━━━━━]
    Split --> Path2[Linear Path<br/>━━━━━━━━━━━━━━━]
    
    Path1 --> BSpline[B-Spline Basis<br/>- Grid points<br/>- Cubic splines<br/>- Learnable coeffs]
    Path2 --> Linear[Linear Transform<br/>W @ x]
    
    BSpline --> SplineOut[Spline Output]
    Linear --> LinearOut[Linear Output]
    
    SplineOut --> Add((+))
    LinearOut --> Add
    
    Add --> Output[Output y]
    
    style Input fill:#E6F3FF
    style Output fill:#E6FFE6
    style BSpline fill:#FFE6E6
    style Linear fill:#FFFFE6
```

## 📊 Data & Dataset

This project uses **synthetically generated sequence data** for training and evaluation. The data is created programmatically in `src/data/sequence.py` based on configurable patterns.

### Data Generation

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_train` | 10,000 | Number of training samples |
| `num_val` | 2,000 | Number of validation samples |
| `seq_len` | 32 | Length of each sequence |
| `vocab_size` | 20 | Size of token vocabulary (0 to vocab_size-1) |
| `batch_size` | 64 | Training batch size |

### Supported Data Patterns

#### Next Token Prediction (Language Modeling)
| Pattern | Description | Example |
|---------|-------------|---------|
| `simple` | Random token sequences | `[5, 12, 3, 18, 7, ...]` |
| `repeating` | Periodic repeating patterns | `[1, 2, 3, 1, 2, 3, 1, 2, 3, ...]` |
| `arithmetic` | Arithmetic progressions | `[2, 4, 6, 8, 10, 12, ...]` |
| `copy` | Copy the previous token | Input: `[3, 7, 2]` → Target: `[3, 7, 2]` |

#### Sequence Classification (Binary Labels)
| Pattern | Description | Label Logic |
|---------|-------------|-------------|
| `parity` | Sum parity detection | 0 if sum is even, 1 if odd |
| `sum_threshold` | Sum magnitude check | 1 if sum > threshold, else 0 |
| `contains` | Token presence detection | 1 if special token exists, else 0 |
| `length_pattern` | Longest consecutive run | 1 if long runs detected, else 0 |

### Data Flow

```
Configuration (YAML) → Data Generator → PyTorch Dataset → DataLoader → Model Training
```

### Configuration Files

Data parameters are specified in YAML config files:

- **`configs/sequence.yaml`**: Next token prediction with repeating patterns
- **`configs/classification.yaml`**: Sequence classification with parity detection  
- **`configs/arithmetic.yaml`**: Arithmetic progression learning

### Why Synthetic Data?

✅ **Reproducibility**: Same seed generates identical data  
✅ **Controllable complexity**: Adjust pattern difficulty  
✅ **Ground truth available**: Known patterns enable precise evaluation  
✅ **No external dependencies**: No dataset downloads required  
✅ **Fast iteration**: Generate new data instantly  

## Overview

KAT extends the transformer architecture by:
- **Replacing linear projections** (Q, K, V, output) in attention with KAN layers
- **Using KAN in feed-forward networks** instead of standard MLPs
- **Maintaining full transformer capabilities** (multi-head attention, positional encoding, etc.)
- **Enabling interpretability** through spline-based transformations

## Key Features

✨ **KAN-Enhanced Attention**: Multi-head attention with learnable spline-based projections  
✨ **Flexible Architecture**: Easy to switch between KAN and standard linear layers  
✨ **Multiple Tasks**: Supports next token prediction, classification, and time series  
✨ **Comprehensive Baseline**: Includes standard Transformer for fair comparison  
✨ **Full Visualization**: Attention heatmaps, loss curves, and comparison plots  

## Project Structure

```
KAT/
├── configs/              # Experiment configurations
│   ├── sequence.yaml     # Next token prediction (repeating pattern)
│   ├── classification.yaml  # Sequence classification (parity)
│   └── arithmetic.yaml   # Arithmetic sequence learning
├── src/
│   ├── models/
│   │   ├── kat.py        # KAT model implementation
│   │   └── mlp.py        # Standard Transformer baseline
│   ├── data/
│   │   └── sequence.py   # Sequence data generation
│   ├── train/
│   │   ├── train_sequence.py  # Main training script
│   │   └── utils.py      # Training utilities
│   └── eval/
│       ├── metrics.py    # Evaluation metrics
│       └── plots.py      # Visualization functions
├── scripts/              # Batch/shell scripts to run experiments
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Activate (Linux/Mac)
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Experiments

```bash
# Next token prediction (repeating pattern)
python -m src.train.train_sequence --config configs/sequence.yaml

# Sequence classification (parity detection)
python -m src.train.train_sequence --config configs/classification.yaml

# Arithmetic progression learning
python -m src.train.train_sequence --config configs/arithmetic.yaml
```

Or use the provided scripts:

```bash
# Windows
.\scripts\run_sequence.bat

# Linux/Mac
chmod +x scripts/run_sequence.sh
./scripts/run_sequence.sh
```

## Configuration

Edit YAML files in `configs/` to customize experiments:

### Data Configuration
```yaml
task: "next_token"           # or "classification"
pattern: "repeating"         # Data pattern to learn
num_train: 10000            # Training samples
num_val: 2000               # Validation samples
seq_len: 32                 # Sequence length
vocab_size: 20              # Vocabulary size
batch_size: 64              # Batch size
```

### Model Configuration
```yaml
d_model: 128                # Model dimension
num_heads: 4                # Number of attention heads
num_layers: 3               # Number of transformer blocks
d_ff: 512                   # Feed-forward dimension
dropout: 0.1                # Dropout rate
grid_size: 5                # B-spline grid size (KAN parameter)
use_causal_mask: true       # Use autoregressive masking
```

### Training Configuration
```yaml
num_epochs: 50              # Training epochs
learning_rate: 0.001        # Learning rate
```

## Supported Tasks

### Next Token Prediction
Predict the next token in a sequence. Patterns include:
- **simple**: Random sequences
- **repeating**: Periodic patterns (1,2,3,1,2,3,...)
- **arithmetic**: Arithmetic progressions
- **copy**: Copy previous token

### Sequence Classification
Classify entire sequences. Patterns include:
- **parity**: Classify by sum parity (even/odd)
- **sum_threshold**: Classify by sum magnitude
- **contains**: Detect specific token presence
- **length_pattern**: Classify by longest run

## Model Comparison

KAT automatically trains both architectures and compares:
- **Training/validation curves**
- **Final accuracy and metrics**
- **Parameter count**
- **Training time**

Results are saved in `outputs/`:
```
outputs/
├── checkpoints/          # Model checkpoints
│   ├── KAT_best.pt
│   └── Baseline_best.pt
├── plots/               # Visualizations
│   ├── kat_loss.png
│   ├── baseline_loss.png
│   └── comparison.png
└── summary.json         # Comprehensive results
```

## Architecture Details

### KAT Transformer Block

```
Input → Embedding → Positional Encoding
  ↓
  ├─→ LayerNorm → KAN Multi-Head Attention → Add & Residual
  ├─→ LayerNorm → KAN Feed-Forward → Add & Residual
  ↓
  (repeat for N layers)
  ↓
  LayerNorm → KAN Output Projection → Logits
```

### KAN Layer

Each KAN layer uses B-spline basis functions:
```python
output = spline_activation(input) + linear(input)
```

This replaces standard `output = W @ input + b` with learnable, interpretable splines.

## Expected Results

### Next Token Prediction (Repeating Pattern)
- KAT should achieve near-perfect accuracy (~99%+) as the pattern is smooth
- Standard Transformer should also perform well but may need more parameters
- KAT may converge faster due to inductive bias

### Sequence Classification (Parity)
- Both models should perform well (>95% accuracy)
- KAT may show advantage if the classification boundary is smooth

### Arithmetic Sequences
- KAT excels at learning arithmetic progressions
- Demonstrates symbolic learning capabilities

## Advanced Usage

### Custom Patterns

Extend `src/data/sequence.py` to add your own patterns:

```python
def _generate_next_token_data(num_samples, seq_len, vocab_size, pattern):
    if pattern == "my_pattern":
        # Your custom logic here
        sequences = ...
        targets = ...
        return sequences, targets
```

### Visualize Attention

```python
from src.models.kat import KATTransformer
from src.eval.plots import plot_attention_heatmap

model = KATTransformer(...)
output, attention_weights = model(x, return_attention=True)

# Visualize first layer attention
plot_attention_heatmap(
    attention_weights[0],
    save_path="attention_layer1.png"
)
```

### Fine-tune KAN Grid Size

Larger `grid_size` in config → more expressive but more parameters:
- `grid_size=3`: Fast, fewer parameters
- `grid_size=5`: Balanced (default)
- `grid_size=7`: More expressive, slower

## Comparison with KAN-sin

This project follows the same structure as `KAN-sin/` but applies KAN to:
- **Transformers** (instead of feedforward networks)
- **Sequence tasks** (instead of regression/tabular)
- **Attention mechanisms** (in addition to feed-forward)

## Citation

If you use this code, please cite:
- **KAN Paper**: [Kolmogorov-Arnold Networks](https://arxiv.org/abs/2404.19756)
- **Transformer Paper**: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

## Troubleshooting

### CUDA Out of Memory
- Reduce `batch_size` in config
- Reduce `d_model`, `d_ff`, or `num_layers`
- Use `device: "cpu"` in config

### Slow Training
- Reduce `grid_size` (KAN parameter)
- Use smaller model dimensions
- Enable CUDA if available

### Poor Performance
- Increase `num_epochs`
- Try different learning rates
- Adjust model size to task complexity

## License

MIT License

## Acknowledgments

- KAN implementation inspired by `pykan` library
- Transformer architecture based on "Attention Is All You Need"
- Project structure mirrors `KAN-sin/` for consistency

---

**Happy Training! 🚀**
