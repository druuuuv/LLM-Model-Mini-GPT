"""
Training Utilities
===================
Checkpoint management, learning rate scheduling, and training metrics.
"""

import os
import torch
import torch.nn as nn
from typing import Optional


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    loss: float,
    config: dict,
    path: str,
):
    """Save a training checkpoint.

    Saves the complete training state so training can be resumed exactly
    from where it left off.

    Args:
        model: The model to save
        optimizer: The optimizer state to save
        epoch: Current epoch number
        step: Current global step number
        loss: Current loss value
        config: Model configuration dictionary
        path: File path to save the checkpoint
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "loss": loss,
        "config": config,
    }

    torch.save(checkpoint, path)
    print(f"Checkpoint saved: {path} (epoch={epoch}, step={step}, loss={loss:.4f})")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> dict:
    """Load a training checkpoint.

    Args:
        path: Path to the checkpoint file
        model: Model to load weights into
        optimizer: Optional optimizer to restore state
        device: Device to map tensors to

    Returns:
        Dictionary with epoch, step, loss, and config from the checkpoint
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Model weights loaded from: {path}")

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print("Optimizer state restored")

    return {
        "epoch": checkpoint.get("epoch", 0),
        "step": checkpoint.get("step", 0),
        "loss": checkpoint.get("loss", float("inf")),
        "config": checkpoint.get("config", {}),
    }


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
):
    """Create a cosine annealing learning rate scheduler with linear warmup.

    The learning rate:
    1. Linearly increases from 0 to base_lr during warmup
    2. Cosine decays from base_lr to min_lr after warmup

    This schedule is widely used in Transformer training (GPT-3, LLaMA, etc.)

    Args:
        optimizer: The optimizer to schedule
        warmup_steps: Number of warmup steps
        total_steps: Total number of training steps
        min_lr_ratio: Minimum LR as a fraction of the base LR

    Returns:
        torch.optim.lr_scheduler.LambdaLR scheduler
    """
    import math

    def lr_lambda(current_step: int) -> float:
        # Linear warmup phase
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))

        # Cosine decay phase
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))

        # Scale between min_lr_ratio and 1.0
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class TrainingMetrics:
    """Track and display training metrics.

    Provides running averages for loss and other metrics,
    with formatted logging output.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all metrics."""
        self.total_loss = 0.0
        self.total_tokens = 0
        self.num_batches = 0
        self.best_loss = float("inf")

    def update(self, loss: float, num_tokens: int = 1):
        """Update metrics with a new batch.

        Args:
            loss: Loss value for the current batch
            num_tokens: Number of tokens in the batch
        """
        self.total_loss += loss
        self.total_tokens += num_tokens
        self.num_batches += 1

    @property
    def avg_loss(self) -> float:
        """Average loss over all tracked batches."""
        if self.num_batches == 0:
            return 0.0
        return self.total_loss / self.num_batches

    def is_best(self, loss: float) -> bool:
        """Check if the given loss is the best so far.

        Args:
            loss: Loss to compare

        Returns:
            True if this is a new best loss
        """
        if loss < self.best_loss:
            self.best_loss = loss
            return True
        return False

    def format_log(self, epoch: int, step: int, lr: float) -> str:
        """Format a training log line.

        Args:
            epoch: Current epoch
            step: Current step
            lr: Current learning rate

        Returns:
            Formatted log string
        """
        return (
            f"Epoch {epoch:3d} | "
            f"Step {step:6d} | "
            f"Loss {self.avg_loss:.4f} | "
            f"LR {lr:.2e} | "
            f"Tokens {self.total_tokens:,}"
        )
