"""
Kolmogorov-Arnold Transformer (KAT) implementation.

This module implements a transformer architecture where linear layers
are replaced with KAN (Kolmogorov-Arnold Network) layers using learnable
spline-based activation functions.

Key components:
- KATAttention: Multi-head attention with KAN projections
- KATFeedForward: Feed-forward network using KAN layers
- KATTransformerBlock: Complete transformer block with KAN
- KATTransformer: Full transformer model for sequence tasks
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import warnings


class BSplineBasis(nn.Module):
    """
    B-spline basis functions for KAN layers.
    
    This implements learnable univariate functions using B-splines,
    which are the core building blocks of KAN.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple = (-1, 1),
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        
        # Create grid points for B-splines
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.linspace(
            grid_range[0] - spline_order * h,
            grid_range[1] + spline_order * h,
            grid_size + 2 * spline_order + 1,
        )
        self.register_buffer("grid", grid)
        
        # Learnable spline coefficients for each input-output connection
        self.coefficients = nn.Parameter(
            torch.randn(out_features, in_features, grid_size + spline_order) * 0.1
        )
        
        # Base linear transformation (residual connection)
        self.base_weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
    
    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute B-spline basis functions.
        
        Args:
            x: Input tensor of shape (..., in_features)
        
        Returns:
            Basis tensor of shape (..., in_features, grid_size + spline_order)
        """
        # Ensure x is in the valid range
        x = torch.clamp(x, self.grid[self.spline_order], self.grid[-(self.spline_order+1)])
        
        # Find the grid interval for each x value
        # Using a simplified approach for efficiency
        x_expanded = x.unsqueeze(-1)  # (..., in_features, 1)
        grid = self.grid.view(1, 1, -1)  # (1, 1, grid_points)
        
        # Compute distances to grid points
        distances = torch.abs(x_expanded - grid)
        
        # Simple cubic B-spline approximation
        basis = torch.zeros(*x.shape, self.grid_size + self.spline_order, device=x.device)
        for i in range(self.grid_size + self.spline_order):
            # Cubic B-spline kernel
            d = torch.abs(x_expanded - self.grid[i]) / ((self.grid[1] - self.grid[0]) + 1e-8)
            mask = d < 2.0
            kernel = torch.zeros_like(d)
            
            # Cubic B-spline formula
            mask1 = (d >= 0) & (d < 1)
            mask2 = (d >= 1) & (d < 2)
            kernel[mask1] = (2/3) - d[mask1]**2 + 0.5 * d[mask1]**3
            kernel[mask2] = (2 - d[mask2])**3 / 6
            
            basis[..., i] = kernel.squeeze(-1)
        
        return basis
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through KAN layer.
        
        Args:
            x: Input tensor of shape (batch, ..., in_features)
        
        Returns:
            Output tensor of shape (batch, ..., out_features)
        """
        original_shape = x.shape
        x = x.view(-1, self.in_features)  # (batch, in_features)
        
        # Compute B-spline basis
        basis = self.b_splines(x)  # (batch, in_features, num_basis)
        
        # Apply spline transformation
        # basis: (batch, in_features, num_basis)
        # coefficients: (out_features, in_features, num_basis)
        spline_output = torch.einsum('bik,oik->bo', basis, self.coefficients)
        
        # Add base linear transformation
        base_output = F.linear(x, self.base_weight)
        
        output = spline_output + base_output
        
        # Reshape back to original shape
        output = output.view(*original_shape[:-1], self.out_features)
        return output


class KANLinear(nn.Module):
    """
    A KAN layer that replaces standard linear transformation.
    Uses learnable spline-based activation functions.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
    ):
        super().__init__()
        self.spline = BSplineBasis(
            in_features=in_features,
            out_features=out_features,
            grid_size=grid_size,
            spline_order=spline_order,
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spline(x)


class KATAttention(nn.Module):
    """
    Multi-head attention mechanism with KAN projections.
    
    Replaces linear projections for Q, K, V, and output with KAN layers.
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        grid_size: int = 5,
        use_kan: bool = True,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5
        self.use_kan = use_kan
        
        # Q, K, V projections
        if use_kan:
            self.q_proj = KANLinear(d_model, d_model, grid_size=grid_size)
            self.k_proj = KANLinear(d_model, d_model, grid_size=grid_size)
            self.v_proj = KANLinear(d_model, d_model, grid_size=grid_size)
            self.out_proj = KANLinear(d_model, d_model, grid_size=grid_size)
        else:
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through attention.
        
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask of shape (batch, seq_len, seq_len)
            return_attention: Whether to return attention weights
        
        Returns:
            output: Output tensor of shape (batch, seq_len, d_model)
            attention_weights: Optional attention weights if return_attention=True
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        Q = self.q_proj(x)  # (batch, seq_len, d_model)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # Now: (batch, num_heads, seq_len, head_dim)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        # scores: (batch, num_heads, seq_len, seq_len)
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Compute attention weights
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)
        # attn_output: (batch, num_heads, seq_len, head_dim)
        
        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.d_model)
        
        # Final output projection
        output = self.out_proj(attn_output)
        
        if return_attention:
            return output, attn_weights
        return output, None


class KATFeedForward(nn.Module):
    """
    Feed-forward network using KAN layers.
    
    Replaces the standard 2-layer MLP with KAN transformations.
    """
    
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        grid_size: int = 5,
        use_kan: bool = True,
    ):
        super().__init__()
        self.use_kan = use_kan
        
        if use_kan:
            self.fc1 = KANLinear(d_model, d_ff, grid_size=grid_size)
            self.fc2 = KANLinear(d_ff, d_model, grid_size=grid_size)
        else:
            self.fc1 = nn.Linear(d_model, d_ff)
            self.fc2 = nn.Linear(d_ff, d_model)
            self.activation = nn.GELU()
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through feed-forward network.
        
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
        
        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        x = self.fc1(x)
        if not self.use_kan:
            x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return self.dropout(x)


class KATTransformerBlock(nn.Module):
    """
    A single transformer block with KAN layers.
    
    Architecture:
        LayerNorm -> KAT Attention -> Residual
        LayerNorm -> KAT FeedForward -> Residual
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        grid_size: int = 5,
        use_kan: bool = True,
    ):
        super().__init__()
        
        self.attention = KATAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            grid_size=grid_size,
            use_kan=use_kan,
        )
        self.feed_forward = KATFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            grid_size=grid_size,
            use_kan=use_kan,
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through transformer block.
        
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask
            return_attention: Whether to return attention weights
        
        Returns:
            output: Output tensor of shape (batch, seq_len, d_model)
            attention_weights: Optional attention weights
        """
        # Self-attention with residual
        attn_output, attn_weights = self.attention(
            self.norm1(x),
            mask=mask,
            return_attention=return_attention,
        )
        x = x + self.dropout(attn_output)
        
        # Feed-forward with residual
        ff_output = self.feed_forward(self.norm2(x))
        x = x + ff_output
        
        return x, attn_weights


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer.
    Uses sinusoidal position embeddings.
    """
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # Create positional encodings
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
        
        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class KATTransformer(nn.Module):
    """
    Complete KAT (Kolmogorov-Arnold Transformer) model.
    
    A transformer architecture where all linear layers are replaced
    with KAN layers for better interpretability and potentially better
    performance on smooth sequence patterns.
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 2048,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        grid_size: int = 5,
        use_kan: bool = True,
        output_dim: Optional[int] = None,
    ):
        """
        Initialize KAT Transformer.
        
        Args:
            vocab_size: Size of vocabulary (for embedding)
            d_model: Model dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer blocks
            d_ff: Feed-forward dimension
            max_seq_len: Maximum sequence length
            dropout: Dropout rate
            grid_size: Grid size for B-splines in KAN
            use_kan: Whether to use KAN layers (False uses standard linear layers)
            output_dim: Output dimension (None means use vocab_size for LM)
        """
        super().__init__()
        
        self.d_model = d_model
        self.use_kan = use_kan
        
        # Input embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            KATTransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout,
                grid_size=grid_size,
                use_kan=use_kan,
            )
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        
        # Output projection
        output_size = output_dim if output_dim is not None else vocab_size
        if use_kan:
            self.output_proj = KANLinear(d_model, output_size, grid_size=grid_size)
        else:
            self.output_proj = nn.Linear(d_model, output_size)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        nn.init.normal_(self.embedding.weight, mean=0, std=self.d_model ** -0.5)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Forward pass through KAT Transformer.
        
        Args:
            x: Input token indices of shape (batch, seq_len)
            mask: Optional attention mask
            return_attention: Whether to return attention weights from all layers
        
        Returns:
            output: Output logits of shape (batch, seq_len, vocab_size)
            attention_weights: Optional list of attention weights from each layer
        """
        # Embed and add positional encoding
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        
        # Pass through transformer blocks
        attention_weights = [] if return_attention else None
        for block in self.blocks:
            x, attn = block(x, mask=mask, return_attention=return_attention)
            if return_attention:
                attention_weights.append(attn)
        
        # Final normalization and projection
        x = self.norm(x)
        output = self.output_proj(x)
        
        return output, attention_weights
    
    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
