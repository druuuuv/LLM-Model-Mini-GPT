"""
Positional Encodings
=====================
Implementations of positional encoding schemes for Transformer models.

Since Transformers have no inherent notion of token position (unlike RNNs),
we must explicitly inject positional information into the token embeddings.

Two approaches are implemented:
1. Sinusoidal (fixed) — from "Attention Is All You Need" (Vaswani et al., 2017)
2. Learned — trainable embedding table (used in GPT-2)

Mathematics of Sinusoidal Encoding:
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Where pos is the position index and i is the dimension index.
"""

import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding from the original Transformer paper.

    Generates position encodings using sin and cos functions at different
    frequencies. These encodings are NOT learned — they are fixed mathematical
    functions that provide each position with a unique signature.

    Args:
        d_model: Dimension of the model embeddings
        max_seq_len: Maximum sequence length to pre-compute encodings for
        dropout: Dropout probability applied after adding positional encoding
    """

    def __init__(self, d_model: int, max_seq_len: int = 256, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Create positional encoding matrix: (max_seq_len, d_model)
        pe = torch.zeros(max_seq_len, d_model)

        # Position indices: (max_seq_len, 1)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)

        # Division term using log space for numerical stability:
        # exp(2i * -log(10000) / d_model) = 1/10000^(2i/d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )

        # Apply sin to even indices, cos to odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add batch dimension: (1, max_seq_len, d_model)
        pe = pe.unsqueeze(0)

        # Register as buffer (not a parameter, but moves with model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings.

        Args:
            x: Token embeddings of shape (batch_size, seq_len, d_model)

        Returns:
            Positionally-encoded embeddings of same shape
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class LearnedPositionalEncoding(nn.Module):
    """Learned (trainable) positional encoding used in GPT-2.

    Each position gets a learnable embedding vector that is trained
    alongside the rest of the model.

    Args:
        d_model: Dimension of the model embeddings
        max_seq_len: Maximum sequence length
        dropout: Dropout probability
    """

    def __init__(self, d_model: int, max_seq_len: int = 256, dropout: float = 0.1):
        super().__init__()
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        # Pre-compute position indices and register as buffer
        position_ids = torch.arange(max_seq_len).unsqueeze(0)
        self.register_buffer("position_ids", position_ids)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add learned positional encoding to input embeddings.

        Args:
            x: Token embeddings of shape (batch_size, seq_len, d_model)

        Returns:
            Positionally-encoded embeddings of same shape
        """
        seq_len = x.size(1)
        positions = self.position_ids[:, :seq_len]
        pos_emb = self.position_embedding(positions)
        x = x + pos_emb
        return self.dropout(x)
