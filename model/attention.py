"""
Multi-Head Self-Attention
==========================
Manual implementation of scaled dot-product Multi-Head Self-Attention
with causal masking for autoregressive (decoder-only) language modeling.

Mathematics:
    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

    Where Q, K, V are projected from the input:
        Q = X @ W_q,  K = X @ W_k,  V = X @ W_v

    Multi-head splits d_model into h heads of dimension d_k = d_model / h,
    computes attention independently per head, then concatenates and projects.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention with causal masking.

    This is a from-scratch implementation — we do NOT use nn.MultiheadAttention.
    Every linear projection and the attention computation itself is explicit.

    Args:
        d_model: Total model dimension
        n_heads: Number of attention heads
        dropout: Dropout probability for attention weights
        bias: Whether to include bias in projection layers
        max_seq_len: Maximum sequence length (for causal mask buffer)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        bias: bool = False,
        max_seq_len: int = 256,
    ):
        super().__init__()

        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = math.sqrt(self.d_head)

        # Separate Q, K, V projections for clarity
        # (Could be fused into a single linear for efficiency, but kept separate
        #  for educational purposes to show exactly what's happening)
        self.W_q = nn.Linear(d_model, d_model, bias=bias)
        self.W_k = nn.Linear(d_model, d_model, bias=bias)
        self.W_v = nn.Linear(d_model, d_model, bias=bias)

        # Output projection: concatenated heads back to d_model
        self.W_o = nn.Linear(d_model, d_model, bias=bias)

        # Dropout on attention weights
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask — lower triangular matrix
        # Registered as a buffer so it moves with the model to GPU/CPU
        # but is not a learnable parameter
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer(
            "causal_mask",
            causal_mask.view(1, 1, max_seq_len, max_seq_len)  # (1, 1, T, T)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of Multi-Head Self-Attention.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        B, T, C = x.shape  # batch, sequence length, d_model

        # --- Step 1: Linear projections ---
        # Project input into Q, K, V
        # Each has shape: (B, T, d_model)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # --- Step 2: Reshape into multiple heads ---
        # Split d_model into n_heads x d_head
        # (B, T, d_model) -> (B, T, n_heads, d_head) -> (B, n_heads, T, d_head)
        Q = Q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        K = K.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = V.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # --- Step 3: Scaled Dot-Product Attention ---
        # Compute attention scores: Q @ K^T / sqrt(d_k)
        # (B, n_heads, T, d_head) @ (B, n_heads, d_head, T) -> (B, n_heads, T, T)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # --- Step 4: Apply causal mask ---
        # Mask future positions by setting them to -inf before softmax
        # This ensures each position can only attend to itself and previous positions
        mask = self.causal_mask[:, :, :T, :T]
        attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))

        # --- Step 5: Softmax + Dropout ---
        # Convert scores to probabilities
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # --- Step 6: Weighted sum of values ---
        # (B, n_heads, T, T) @ (B, n_heads, T, d_head) -> (B, n_heads, T, d_head)
        attn_output = torch.matmul(attn_weights, V)

        # --- Step 7: Concatenate heads ---
        # (B, n_heads, T, d_head) -> (B, T, n_heads, d_head) -> (B, T, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)

        # --- Step 8: Output projection ---
        output = self.W_o(attn_output)
        output = self.resid_dropout(output)

        return output
