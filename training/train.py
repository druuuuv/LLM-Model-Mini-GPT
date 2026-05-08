"""
Training Loop
==============
Custom training loop for the GPT-style Transformer model.

Features:
- AdamW optimizer with configurable weight decay
- CrossEntropyLoss with optional label smoothing
- Cosine annealing LR scheduler with linear warmup
- Gradient clipping for training stability
- Mixed precision training (FP16) support
- Periodic checkpointing
- Training and validation splits
- Comprehensive logging
"""

import os
import time
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from typing import Optional

from .utils import (
    save_checkpoint,
    get_cosine_schedule_with_warmup,
    TrainingMetrics,
)


class Trainer:
    """Custom training loop for GPT-style models.

    Implements a complete training pipeline with all modern best practices
    for Transformer language model training.

    Args:
        model: GPTModel to train
        dataset: TextDataset containing training data
        config: Training configuration dictionary with keys:
            - learning_rate (float): Peak learning rate (default: 3e-4)
            - weight_decay (float): AdamW weight decay (default: 0.1)
            - batch_size (int): Training batch size (default: 32)
            - epochs (int): Number of training epochs (default: 10)
            - warmup_steps (int): LR warmup steps (default: 100)
            - grad_clip (float): Max gradient norm (default: 1.0)
            - val_split (float): Fraction for validation (default: 0.1)
            - log_interval (int): Steps between log outputs (default: 10)
            - save_interval (int): Steps between checkpoints (default: 500)
            - checkpoint_dir (str): Directory for checkpoints
            - label_smoothing (float): Label smoothing factor (default: 0.0)
            - use_amp (bool): Use mixed precision training (default: False)
        device: Device to train on ('cuda' or 'cpu')
    """

    def __init__(
        self,
        model: nn.Module,
        dataset,
        config: dict,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.device = device
        self.config = config

        # Training hyperparameters
        self.learning_rate = config.get("learning_rate", 3e-4)
        self.weight_decay = config.get("weight_decay", 0.1)
        self.batch_size = config.get("batch_size", 32)
        self.epochs = config.get("epochs", 10)
        self.warmup_steps = config.get("warmup_steps", 100)
        self.grad_clip = config.get("grad_clip", 1.0)
        self.val_split = config.get("val_split", 0.1)
        self.log_interval = config.get("log_interval", 10)
        self.save_interval = config.get("save_interval", 500)
        self.checkpoint_dir = config.get("checkpoint_dir", "checkpoints")
        self.label_smoothing = config.get("label_smoothing", 0.0)
        self.use_amp = config.get("use_amp", False) and device == "cuda"

        # Split dataset into train and validation
        val_size = int(len(dataset) * self.val_split)
        train_size = len(dataset) - val_size

        self.train_dataset, self.val_dataset = random_split(
            dataset, [train_size, val_size]
        )

        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(device == "cuda"),
            drop_last=True,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device == "cuda"),
        )

        # --- Optimizer: AdamW ---
        # AdamW decouples weight decay from the gradient update,
        # which is crucial for proper regularization in Transformers
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            betas=(0.9, 0.95),   # GPT-3 style betas
            weight_decay=self.weight_decay,
            eps=1e-8,
        )

        # --- Loss Function: Cross-Entropy ---
        # Standard next-token prediction loss
        # With optional label smoothing for regularization
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=self.label_smoothing,
        )

        # --- Learning Rate Scheduler ---
        total_steps = len(self.train_loader) * self.epochs
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            warmup_steps=self.warmup_steps,
            total_steps=total_steps,
        )

        # Mixed precision scaler
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        # Metrics
        self.train_metrics = TrainingMetrics()
        self.global_step = 0

        # Print training info
        self._print_training_info(total_steps)

    def _print_training_info(self, total_steps: int):
        """Print training configuration summary."""
        params = self.model.count_parameters()
        print("\n" + "=" * 60)
        print("TRAINING CONFIGURATION")
        print("=" * 60)
        print(f"Device:           {self.device}")
        print(f"Model parameters: {params['total_millions']}M ({params['total']:,})")
        print(f"Training samples: {len(self.train_dataset):,}")
        print(f"Validation samples: {len(self.val_dataset):,}")
        print(f"Batch size:       {self.batch_size}")
        print(f"Epochs:           {self.epochs}")
        print(f"Total steps:      {total_steps:,}")
        print(f"Learning rate:    {self.learning_rate}")
        print(f"Weight decay:     {self.weight_decay}")
        print(f"Warmup steps:     {self.warmup_steps}")
        print(f"Gradient clip:    {self.grad_clip}")
        print(f"Mixed precision:  {self.use_amp}")
        print(f"Label smoothing:  {self.label_smoothing}")
        print("=" * 60 + "\n")

    def train(self) -> dict:
        """Run the full training loop.

        Returns:
            Dictionary with training history (losses, best_val_loss, etc.)
        """
        history = {
            "train_losses": [],
            "val_losses": [],
            "learning_rates": [],
        }

        best_val_loss = float("inf")
        start_time = time.time()

        for epoch in range(1, self.epochs + 1):
            # --- Training epoch ---
            train_loss = self._train_epoch(epoch)
            history["train_losses"].append(train_loss)

            # --- Validation ---
            val_loss = self._validate()
            history["val_losses"].append(val_loss)

            # Current learning rate
            current_lr = self.scheduler.get_last_lr()[0]
            history["learning_rates"].append(current_lr)

            # Elapsed time
            elapsed = time.time() - start_time
            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

            # Print epoch summary
            print(f"\n{'─' * 60}")
            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"LR: {current_lr:.2e} | "
                f"Time: {elapsed_str}"
            )
            print(f"{'─' * 60}\n")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    step=self.global_step,
                    loss=val_loss,
                    config=vars(self.model.config),
                    path=os.path.join(self.checkpoint_dir, "best_model.pt"),
                )
                print(f">>> New best model! Val loss: {val_loss:.4f}")

            # Save periodic checkpoint
            save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                step=self.global_step,
                loss=val_loss,
                config=vars(self.model.config),
                path=os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pt"),
            )

        # Final summary
        total_time = time.time() - start_time
        print(f"\nTraining complete! Total time: {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
        print(f"Best validation loss: {best_val_loss:.4f}")

        history["best_val_loss"] = best_val_loss
        return history

    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        self.train_metrics.reset()

        for batch_idx, batch in enumerate(self.train_loader):
            # Move data to device
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)

            # Forward pass (with optional mixed precision)
            if self.use_amp:
                with torch.amp.autocast("cuda"):
                    logits = self.model(input_ids)
                    # Reshape for cross-entropy: (B*T, vocab_size) vs (B*T,)
                    loss = self.criterion(
                        logits.view(-1, logits.size(-1)),
                        labels.view(-1),
                    )
            else:
                logits = self.model(input_ids)
                loss = self.criterion(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                )

            # Backward pass
            self.optimizer.zero_grad()

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                # Gradient clipping for training stability
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip
                )
                self.optimizer.step()

            # Update scheduler
            self.scheduler.step()

            # Update metrics
            self.global_step += 1
            batch_tokens = input_ids.numel()
            self.train_metrics.update(loss.item(), batch_tokens)

            # Log progress
            if self.global_step % self.log_interval == 0:
                current_lr = self.scheduler.get_last_lr()[0]
                log_msg = self.train_metrics.format_log(
                    epoch, self.global_step, current_lr
                )
                print(log_msg)

        return self.train_metrics.avg_loss

    @torch.no_grad()
    def _validate(self) -> float:
        """Run validation and compute average loss.

        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in self.val_loader:
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)

            logits = self.model(input_ids)
            loss = self.criterion(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
