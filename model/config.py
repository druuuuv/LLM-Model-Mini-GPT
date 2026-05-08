"""
Model Configuration
====================
Dataclass holding all hyperparameters for the GPT-style Transformer model.
Default values produce a ~25M parameter model suitable for training on a single GPU.
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Configuration for the GPT-style Transformer model.

    Attributes:
        vocab_size: Size of the token vocabulary (GPT-2 tokenizer = 50257)
        n_layers: Number of Transformer decoder blocks
        n_heads: Number of attention heads in Multi-Head Attention
        d_model: Dimensionality of the model (embedding size)
        d_ff: Dimensionality of the feed-forward network inner layer
        max_seq_len: Maximum sequence length the model can process
        dropout: Dropout probability used throughout the model
        bias: Whether to use bias in linear projections
        pos_encoding: Type of positional encoding ('sinusoidal' or 'learned')
        activation: Activation function for FFN ('gelu' or 'relu')
        weight_tying: Whether to tie input embedding and output projection weights
    """

    # Vocabulary
    vocab_size: int = 50257  # GPT-2 tokenizer vocabulary size

    # Architecture
    n_layers: int = 6        # Number of Transformer blocks
    n_heads: int = 8         # Number of attention heads
    d_model: int = 512       # Model/embedding dimension
    d_ff: int = 2048         # Feed-forward inner dimension (4 * d_model)
    max_seq_len: int = 256   # Maximum sequence length

    # Regularization
    dropout: float = 0.1     # Dropout probability

    # Options
    bias: bool = False                 # Use bias in linear layers
    pos_encoding: str = "learned"      # 'sinusoidal' or 'learned'
    activation: str = "gelu"           # 'gelu' or 'relu'
    weight_tying: bool = True          # Tie embedding and output weights

    def __post_init__(self):
        """Validate configuration parameters."""
        assert self.d_model % self.n_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        )
        assert self.pos_encoding in ("sinusoidal", "learned"), (
            f"pos_encoding must be 'sinusoidal' or 'learned', got '{self.pos_encoding}'"
        )
        assert self.activation in ("gelu", "relu"), (
            f"activation must be 'gelu' or 'relu', got '{self.activation}'"
        )

    @property
    def d_head(self) -> int:
        """Dimension of each attention head."""
        return self.d_model // self.n_heads

    def __repr__(self) -> str:
        return (
            f"ModelConfig(\n"
            f"  vocab_size={self.vocab_size}, n_layers={self.n_layers},\n"
            f"  n_heads={self.n_heads}, d_model={self.d_model}, d_ff={self.d_ff},\n"
            f"  max_seq_len={self.max_seq_len}, dropout={self.dropout},\n"
            f"  pos_encoding='{self.pos_encoding}', activation='{self.activation}',\n"
            f"  weight_tying={self.weight_tying}\n"
            f")"
        )
