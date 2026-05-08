"""
GPT Model — Full Decoder-Only Transformer
===========================================
Assembles all components into a complete GPT-style language model:
    Token Embedding → Positional Encoding → N × TransformerBlock → LayerNorm → Linear Head

This is a decoder-only architecture (no encoder, no cross-attention),
identical in structure to GPT-2, with the only difference being scale.
"""

import torch
import torch.nn as nn

from .config import ModelConfig
from .layers import TransformerBlock, RMSNorm
from .positional import SinusoidalPositionalEncoding, LearnedPositionalEncoding


class GPTModel(nn.Module):
    """Complete GPT-style Decoder-Only Transformer Language Model.

    Architecture:
        1. Token Embedding: Maps token IDs to dense vectors
        2. Positional Encoding: Adds position information (sinusoidal or learned)
        3. Transformer Blocks: Stack of N decoder blocks (attention + FFN)
        4. Final Norm: RMSNorm before the output projection
        5. Language Model Head: Projects hidden states to vocabulary logits

    Optionally ties the weights of the token embedding and the LM head,
    which reduces parameter count and often improves performance.

    Args:
        config: ModelConfig containing all hyperparameters
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # --- Token Embedding ---
        # Maps each token ID to a d_model-dimensional vector
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)

        # --- Positional Encoding ---
        if config.pos_encoding == "sinusoidal":
            self.pos_encoding = SinusoidalPositionalEncoding(
                d_model=config.d_model,
                max_seq_len=config.max_seq_len,
                dropout=config.dropout,
            )
        else:
            self.pos_encoding = LearnedPositionalEncoding(
                d_model=config.d_model,
                max_seq_len=config.max_seq_len,
                dropout=config.dropout,
            )

        # --- Transformer Decoder Blocks ---
        # Stack of N identical decoder blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
                bias=config.bias,
                max_seq_len=config.max_seq_len,
                activation=config.activation,
            )
            for _ in range(config.n_layers)
        ])

        # --- Final Layer Norm ---
        self.final_norm = RMSNorm(config.d_model)

        # --- Language Model Head ---
        # Projects from d_model to vocab_size to produce logits
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # --- Weight Tying ---
        # Share weights between token embedding and output projection
        # This is a common technique that:
        #   1. Reduces parameter count
        #   2. Semantically, ties input and output representations
        #   3. Often improves performance
        if config.weight_tying:
            self.lm_head.weight = self.token_embedding.weight

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights using Xavier/Glorot uniform initialization.

        Following GPT-2 conventions:
        - Normal initialization for embeddings and linear layers
        - Special scaled initialization for residual projections
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass through the complete GPT model.

        Args:
            input_ids: Token IDs of shape (batch_size, seq_len)
                       Values should be in range [0, vocab_size)

        Returns:
            logits: Raw (unnormalized) predictions for next token
                    Shape: (batch_size, seq_len, vocab_size)
        """
        B, T = input_ids.shape

        # Validate sequence length
        assert T <= self.config.max_seq_len, (
            f"Sequence length {T} exceeds maximum {self.config.max_seq_len}"
        )

        # Step 1: Token embedding
        # (B, T) -> (B, T, d_model)
        x = self.token_embedding(input_ids)

        # Step 2: Add positional encoding
        # (B, T, d_model) -> (B, T, d_model)
        x = self.pos_encoding(x)

        # Step 3: Pass through all Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Step 4: Final layer norm
        x = self.final_norm(x)

        # Step 5: Project to vocabulary logits
        # (B, T, d_model) -> (B, T, vocab_size)
        logits = self.lm_head(x)

        return logits

    def count_parameters(self) -> dict:
        """Count model parameters.

        Returns:
            Dictionary with total, trainable, and non-trainable parameter counts
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            "total": total,
            "trainable": trainable,
            "non_trainable": total - trainable,
            "total_millions": round(total / 1e6, 2),
        }
