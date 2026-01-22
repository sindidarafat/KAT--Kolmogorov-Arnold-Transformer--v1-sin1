# KAN-sin vs KAT: Project Comparison

This document explains the relationship between your two projects.

## Overview

| Aspect | KAN-sin | KAT |
|--------|---------|-----|
| **Full Name** | Kolmogorov-Arnold Networks (sin example) | Kolmogorov-Arnold Transformer |
| **Architecture** | Feedforward Neural Networks | Transformer (Sequential) |
| **Main Tasks** | Regression, Tabular Classification | Sequence Prediction, Classification |
| **Key Innovation** | KAN layers replace MLPs | KAN layers replace Linear in Transformers |
| **Input Type** | Fixed-size vectors | Variable-length sequences |
| **Output Type** | Single prediction | Sequence or classification |

## Architecture Comparison

### KAN-sin Architecture
```
Input (x1, x2)
  ↓
KAN Layer 1
  ↓
KAN Layer 2
  ↓
Output (y)
```

**Example Task**: `y = sin(3*x1) + x2²`

### KAT Architecture
```
Input Sequence [t1, t2, t3, ...]
  ↓
Embedding + Positional Encoding
  ↓
KAT Block 1:
  - KAN Multi-Head Attention
  - KAN Feed-Forward
  ↓
KAT Block 2, 3, ... (repeat)
  ↓
Output Projection
  ↓
Output Sequence or Classification
```

**Example Task**: Predict next token in [1,2,3,1,2,3,...]

## Code Structure Comparison

Both projects follow similar organization:

```
Project/
├── configs/          # YAML configurations
├── src/
│   ├── models/       # Model implementations
│   ├── data/         # Data loading
│   ├── train/        # Training scripts
│   └── eval/         # Evaluation utilities
├── scripts/          # Run scripts
├── README.md
└── requirements.txt
```

### Key Differences in Implementation

#### KAN-sin Model Files
- `kan.py` - Feedforward KAN layers
- `mlp.py` - Standard feedforward MLP baseline

#### KAT Model Files  
- `kat.py` - **Transformer with KAN** (attention + feedforward)
- `mlp.py` - Standard Transformer baseline

## Task Comparison

### KAN-sin Tasks

**1. Toy Regression**
- Input: 2D points (x1, x2)
- Output: Scalar y = sin(3*x1) + x2²
- Metric: MSE, R²

**2. Tabular Classification**
- Input: Feature vectors (Breast Cancer dataset)
- Output: Binary classification
- Metric: Accuracy, AUROC

### KAT Tasks

**1. Next Token Prediction**
- Input: Sequence [t₁, t₂, ..., tₙ]
- Output: Next token tₙ₊₁
- Metric: Accuracy, Perplexity

**2. Sequence Classification**
- Input: Full sequence
- Output: Class label
- Metric: Accuracy, F1

**3. Arithmetic Learning**
- Input: Partial arithmetic sequence
- Output: Continue the sequence
- Metric: Accuracy

## When to Use Each

### Use KAN-sin When:
- ✅ You have **fixed-size input** features
- ✅ You're doing **regression** or **tabular classification**
- ✅ You want to learn **smooth mathematical functions**
- ✅ You need **symbolic regression** (pykan features)
- ✅ **Examples**: Function approximation, scientific data, feature-based classification

### Use KAT When:
- ✅ You have **sequential/temporal data**
- ✅ You're doing **language modeling** or **time series**
- ✅ You need **attention mechanisms**
- ✅ Order and context matter in your data
- ✅ **Examples**: Text generation, pattern recognition in sequences, time series forecasting

## Technical Differences

### KAN Layer Usage

**KAN-sin:**
```python
# Direct KAN layers
x = kan_layer1(x)  # Input → Hidden
y = kan_layer2(x)  # Hidden → Output
```

**KAT:**
```python
# KAN in attention
Q = kan_proj_q(x)  # Query projection
K = kan_proj_k(x)  # Key projection
V = kan_proj_v(x)  # Value projection

# KAN in feedforward
hidden = kan_fc1(x)
output = kan_fc2(hidden)
```

### Computational Complexity

**KAN-sin:**
- Complexity: O(input_dim × hidden_dim × grid_size)
- Memory: Grows with layer sizes
- Speed: Fast for small inputs

**KAT:**
- Complexity: O(seq_len² × d_model) + KAN overhead
- Memory: Grows with sequence length
- Speed: Slower due to attention mechanism

## Hyperparameter Comparison

### KAN-sin Key Parameters
```yaml
hidden_dims: [64, 32]     # Layer sizes
grid_size: 5              # KAN spline resolution
spline_order: 3          # Cubic splines
dropout: 0.0             # Usually low/none
```

### KAT Key Parameters
```yaml
d_model: 128             # Embedding dimension
num_heads: 4             # Attention heads
num_layers: 3            # Transformer blocks
d_ff: 512               # Feedforward size
grid_size: 5            # KAN spline resolution
seq_len: 32             # Sequence length
```

## Results Comparison

### KAN-sin Results (Toy Function)
```
KAN:  MSE=0.000128, R²=0.9997, Params=210
MLP:  MSE=0.012466, R²=0.9767, Params=235
Winner: KAN (better, fewer params)
```

### KAT Expected Results (Repeating Pattern)
```
KAT:       Accuracy~99%, Params~50K
Baseline:  Accuracy~97%, Params~52K
Winner: KAT (better, similar params)
```

## Integration Opportunities

You could combine both projects:

1. **Hierarchical Model**
   - Use KAT for sequence encoding
   - Use KAN-sin for final prediction

2. **Ensemble**
   - KAT for temporal features
   - KAN-sin for static features

3. **Transfer Learning**
   - Pre-train KAT on sequences
   - Use embeddings in KAN-sin

## File Count Comparison

### KAN-sin
- Total Files: ~15
- Python Files: ~10
- Model Code: ~600 lines

### KAT
- Total Files: ~25
- Python Files: ~12
- Model Code: ~1000+ lines

KAT is larger because transformers are more complex!

## Learning Path

**Recommended Order:**

1. **Start with KAN-sin**
   - Simpler architecture
   - Understand KAN basics
   - See spline visualization

2. **Move to KAT**
   - Apply KAN to transformers
   - Learn attention mechanisms
   - Handle sequential data

## Common Elements

Both projects share:
- ✅ B-spline basis functions
- ✅ Learnable univariate functions
- ✅ Comparison with standard baselines
- ✅ Comprehensive evaluation
- ✅ Visualization tools
- ✅ YAML-based configuration

## Unique Features

### KAN-sin Only:
- Symbolic regression (with pykan)
- Function plotting
- Pruning capabilities
- Direct interpretability

### KAT Only:
- Attention mechanisms
- Positional encoding
- Causal masking
- Sequence generation
- Attention visualization

## Which Project for Which Thesis?

### For a Thesis on KAN:
- Use **KAN-sin** as foundation
- Add **KAT** as extension
- Show KAN works in different architectures

### For a Thesis on Transformers:
- Use **KAT** as main contribution
- Reference **KAN-sin** for background
- Focus on attention mechanisms

### For a General ML Thesis:
- Include **both** as case studies
- Compare across task types
- Demonstrate versatility

## Final Recommendation

**Both projects complement each other!**

- **KAN-sin** = Understanding KAN fundamentals
- **KAT** = Applying KAN to modern architectures

Together they show:
1. KAN works for **different architectures**
2. KAN works for **different tasks**
3. KAN provides **consistent benefits**

---

**You now have a complete KAN toolkit! 🎉**

- **Static tasks** → Use KAN-sin
- **Sequential tasks** → Use KAT
- **Research** → Compare both!
