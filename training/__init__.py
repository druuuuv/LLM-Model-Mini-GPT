"""
Training Pipeline
==================
Custom training components for the GPT-style Transformer model:
- TextDataset: Data loading and tokenization
- Training loop with AdamW + CrossEntropy
- Checkpointing and metrics utilities
"""

from .dataset import TextDataset
from .train import Trainer
from .utils import save_checkpoint, load_checkpoint

__all__ = ["TextDataset", "Trainer", "save_checkpoint", "load_checkpoint"]
