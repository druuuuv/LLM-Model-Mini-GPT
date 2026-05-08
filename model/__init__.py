"""
GPT-Style Decoder-Only Transformer Model
=========================================
A complete implementation of a GPT-style language model built from scratch
using PyTorch. Includes Multi-Head Self-Attention, Feed-Forward Networks,
Positional Encodings, and text generation utilities.
"""

from .config import ModelConfig
from .transformer import GPTModel
from .generate import TextGenerator

__all__ = ["ModelConfig", "GPTModel", "TextGenerator"]
