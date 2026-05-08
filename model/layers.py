"""
Transformer Layers
===================
Core building blocks for the GPT-style Transformer:
- RMSNorm: Root Mean Square Layer Normalization
- FeedForwardNetwork: Position-wise two-layer MLP with GELU activation
- TransformerBlock: Pre-norm decoder block combining Attention + FFN + Residuals

Architecture follows the pre-norm pattern (norm before sublayer) used in
modern Transformers like GPT-2/3, LLaMA, etc:
    x = x + Attention(Norm(x))
    x = x + FFN(Norm(x))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import MultiHeadSelfAttention


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    A simpler and slightly more efficient alternative to standard LayerNorm.
    Used in LLaMA and other modern architectures.

    Formula:
        RMSNorm(x) = x / RMS(x) * gamma
        where RMS(x) = sqrt(mean(x^2) + eps)

    Args:
        d_model: Feature dimension to normalize over
        eps: Small constant for numerical stability
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))  # Learnable scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalization."""
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class FeedForwardNetwork(nn.Module):
    """Position-wise Feed-Forward Network.

    Two-layer MLP applied independently to each position:
        FFN(x) = Dropout(Linear_2(Activation(Linear_1(x))))

    The inner dimension (d_ff) is typically 4x the model dimension,
    allowing the network to project to a higher-dimensional space,
    apply a non-linearity, and project back.

    Args:
        d_model: Input and output dimension
        d_ff: Inner (hidden) dimension
        dropout: Dropout probability
        activation: Activation function ('gelu' or 'relu')
        bias: Whether to use bias in linear layers
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        bias: bool = False,
    ):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

        if activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the FFN."""
        x = self.fc1(x)           # (B, T, d_model) -> (B, T, d_ff)
        x = self.activation(x)     # Apply non-linearity
        x = self.fc2(x)           # (B, T, d_ff) -> (B, T, d_model)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Single Transformer Decoder Block (Pre-Norm Architecture).

    Implements:
        1. Pre-norm Multi-Head Self-Attention with residual connection:
           x = x + Attention(RMSNorm(x))

        2. Pre-norm Feed-Forward Network with residual connection:
           x = x + FFN(RMSNorm(x))

    Pre-norm is preferred in modern Transformers for more stable training.

    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        d_ff: Feed-forward inner dimension
        dropout: Dropout probability
        bias: Whether to use bias
        max_seq_len: Maximum sequence length
        activation: Activation function for FFN
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        bias: bool = False,
        max_seq_len: int = 256,
        activation: str = "gelu",
    ):
        super().__init__()

        # Layer normalization (applied BEFORE each sublayer)
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)

        # Multi-Head Self-Attention sublayer
        self.attention = MultiHeadSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            bias=bias,
            max_seq_len=max_seq_len,
        )

        # Feed-Forward Network sublayer
        self.ffn = FeedForwardNetwork(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the Transformer block."""
        # Sublayer 1: Self-Attention with residual
        x = x + self.attention(self.norm1(x))
        # Sublayer 2: Feed-Forward with residual
        x = x + self.ffn(self.norm2(x))
        return x
