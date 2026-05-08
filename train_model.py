"""
Train the GPT Model
====================
CLI entry point for training the GPT-style Transformer model from scratch.

Usage:
    python train_model.py                          # Train with defaults
    python train_model.py --epochs 20 --lr 1e-4    # Custom settings
    python train_model.py --download-data           # Download sample data first

The model trains on text files placed in the data/ directory.
If no data exists, it will download a Shakespeare corpus as sample training data.
"""

import os
import sys
import argparse
import urllib.request

import torch

from model.config import ModelConfig
from model.transformer import GPTModel
from training.dataset import TextDataset
from training.train import Trainer


SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")


def download_sample_data():
    """Download the Tiny Shakespeare dataset as sample training data."""
    os.makedirs(DATA_DIR, exist_ok=True)
    output_path = os.path.join(DATA_DIR, "shakespeare.txt")

    if os.path.exists(output_path):
        print(f"Training data already exists: {output_path}")
        return output_path

    print(f"Downloading Tiny Shakespeare dataset...")
    print(f"URL: {SHAKESPEARE_URL}")

    try:
        urllib.request.urlretrieve(SHAKESPEARE_URL, output_path)
        file_size = os.path.getsize(output_path) / 1024
        print(f"Downloaded: {output_path} ({file_size:.1f} KB)")
    except Exception as e:
        print(f"Failed to download: {e}")
        print("Please manually place .txt files in the data/ directory.")
        sys.exit(1)

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Train a GPT-style Transformer model from scratch",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_model.py                           # Train with defaults (downloads Shakespeare data)
  python train_model.py --epochs 20 --batch-size 16
  python train_model.py --d-model 256 --n-layers 4 --n-heads 4   # Smaller model
  python train_model.py --resume checkpoints/checkpoint_epoch_5.pt
        """,
    )

    # Data
    parser.add_argument("--data-dir", type=str, default=DATA_DIR,
                        help="Directory containing .txt training files")
    parser.add_argument("--download-data", action="store_true",
                        help="Download sample Shakespeare training data")

    # Model architecture
    parser.add_argument("--d-model", type=int, default=512,
                        help="Model dimension (default: 512)")
    parser.add_argument("--n-layers", type=int, default=6,
                        help="Number of Transformer layers (default: 6)")
    parser.add_argument("--n-heads", type=int, default=8,
                        help="Number of attention heads (default: 8)")
    parser.add_argument("--d-ff", type=int, default=2048,
                        help="Feed-forward dimension (default: 2048)")
    parser.add_argument("--max-seq-len", type=int, default=256,
                        help="Maximum sequence length (default: 256)")
    parser.add_argument("--pos-encoding", type=str, default="learned",
                        choices=["sinusoidal", "learned"],
                        help="Positional encoding type (default: learned)")

    # Training
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs (default: 10)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Training batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate (default: 3e-4)")
    parser.add_argument("--weight-decay", type=float, default=0.1,
                        help="Weight decay (default: 0.1)")
    parser.add_argument("--warmup-steps", type=int, default=100,
                        help="LR warmup steps (default: 100)")
    parser.add_argument("--grad-clip", type=float, default=1.0,
                        help="Gradient clipping max norm (default: 1.0)")
    parser.add_argument("--dropout", type=float, default=0.1,
                        help="Dropout probability (default: 0.1)")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Label smoothing factor (default: 0.0)")

    # Mixed precision
    parser.add_argument("--amp", action="store_true",
                        help="Enable mixed precision training (FP16)")

    # Checkpointing
    parser.add_argument("--checkpoint-dir", type=str, default=CHECKPOINT_DIR,
                        help="Directory to save checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training from")

    # Logging
    parser.add_argument("--log-interval", type=int, default=10,
                        help="Steps between log outputs (default: 10)")
    parser.add_argument("--save-interval", type=int, default=500,
                        help="Steps between checkpoint saves (default: 500)")

    args = parser.parse_args()

    # ─── Ensure training data exists ──────────────────────
    if args.download_data or not os.listdir(args.data_dir if os.path.exists(args.data_dir) else "."):
        download_sample_data()

    if not os.path.exists(args.data_dir):
        print(f"Data directory not found: {args.data_dir}")
        print("Downloading sample data...")
        download_sample_data()

    txt_files = [f for f in os.listdir(args.data_dir) if f.endswith(".txt")]
    if not txt_files:
        print(f"No .txt files found in {args.data_dir}")
        print("Downloading sample data...")
        download_sample_data()

    # ─── Device selection ─────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"GPT-FROM-SCRATCH TRAINING")
    print(f"{'='*60}")
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # ─── Model configuration ─────────────────────────────
    model_config = ModelConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
        pos_encoding=args.pos_encoding,
    )
    print(f"\nModel Config:\n{model_config}")

    # ─── Dataset ──────────────────────────────────────────
    print(f"\nLoading dataset from: {args.data_dir}")
    dataset = TextDataset(
        data_dir=args.data_dir,
        max_seq_len=args.max_seq_len,
    )

    # ─── Model ────────────────────────────────────────────
    model = GPTModel(model_config)
    params = model.count_parameters()
    print(f"\nModel Parameters: {params['total_millions']}M ({params['total']:,} total)")

    # Resume from checkpoint if specified
    if args.resume:
        from training.utils import load_checkpoint
        info = load_checkpoint(args.resume, model, device=device)
        print(f"Resumed from epoch {info['epoch']}, step {info['step']}")

    # ─── Training ─────────────────────────────────────────
    training_config = {
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "warmup_steps": args.warmup_steps,
        "grad_clip": args.grad_clip,
        "val_split": 0.1,
        "log_interval": args.log_interval,
        "save_interval": args.save_interval,
        "checkpoint_dir": args.checkpoint_dir,
        "label_smoothing": args.label_smoothing,
        "use_amp": args.amp,
    }

    trainer = Trainer(
        model=model,
        dataset=dataset,
        config=training_config,
        device=device,
    )

    # Run training
    history = trainer.train()

    print(f"\nTraining complete!")
    print(f"Best validation loss: {history['best_val_loss']:.4f}")
    print(f"Checkpoints saved to: {args.checkpoint_dir}")
    print(f"\nTo serve the model, run:")
    print(f"  python -m uvicorn api.main:app --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    main()
