"""
Text Dataset
=============
Custom PyTorch Dataset for next-token prediction training.

Uses the Hugging Face GPT-2 tokenizer to convert raw text into
token sequences, then creates overlapping chunks of fixed length
for training the language model.

The target for each position is simply the next token:
    Input:  [t_0, t_1, t_2, ..., t_{n-1}]
    Target: [t_1, t_2, t_3, ..., t_n]
"""

import os
import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer
from typing import Optional


class TextDataset(Dataset):
    """Dataset for autoregressive language model training.

    Loads text files, tokenizes them using GPT-2 tokenizer, and creates
    fixed-length chunks for training. Each sample is a pair of:
    - input_ids: tokens [0 .. seq_len-2]
    - target_ids: tokens [1 .. seq_len-1]

    Args:
        data_dir: Directory containing .txt training files
        max_seq_len: Maximum sequence length for each training sample
        tokenizer_name: Hugging Face tokenizer to use
        stride: Stride for the sliding window (overlap = max_seq_len - stride)
    """

    def __init__(
        self,
        data_dir: str,
        max_seq_len: int = 256,
        tokenizer_name: str = "gpt2",
        stride: Optional[int] = None,
    ):
        self.max_seq_len = max_seq_len
        self.stride = stride or max_seq_len  # Default: no overlap

        # Load tokenizer
        print(f"Loading tokenizer: {tokenizer_name}")
        self.tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_name)

        # Load and tokenize all text files
        self.tokens = self._load_and_tokenize(data_dir)

        # Create training chunks using sliding window
        self.chunks = self._create_chunks()

        print(f"Dataset created: {len(self.tokens):,} tokens, {len(self.chunks):,} training samples")
        print(f"Sequence length: {max_seq_len}, Stride: {self.stride}")

    def _load_and_tokenize(self, data_dir: str) -> list:
        """Load all .txt files from the data directory and tokenize them.

        Args:
            data_dir: Path to directory containing text files

        Returns:
            List of all token IDs concatenated
        """
        all_tokens = []

        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        txt_files = sorted([
            f for f in os.listdir(data_dir)
            if f.endswith(".txt")
        ])

        if not txt_files:
            raise FileNotFoundError(
                f"No .txt files found in {data_dir}. "
                f"Please add training text files to this directory."
            )

        for filename in txt_files:
            filepath = os.path.join(data_dir, filename)
            print(f"  Loading: {filename}")

            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()

            # Tokenize text
            tokens = self.tokenizer.encode(text)
            all_tokens.extend(tokens)

            # Add EOS token between files
            if self.tokenizer.eos_token_id is not None:
                all_tokens.append(self.tokenizer.eos_token_id)

        return all_tokens

    def _create_chunks(self) -> list:
        """Create fixed-length chunks from the tokenized text using a sliding window.

        Each chunk has length max_seq_len + 1 (to create input/target pairs).

        Returns:
            List of (start_idx, end_idx) tuples
        """
        chunks = []
        chunk_size = self.max_seq_len + 1  # +1 for the target offset

        for start in range(0, len(self.tokens) - chunk_size + 1, self.stride):
            chunks.append((start, start + chunk_size))

        return chunks

    def __len__(self) -> int:
        """Number of training samples."""
        return len(self.chunks)

    def __getitem__(self, idx: int) -> dict:
        """Get a single training sample.

        Args:
            idx: Sample index

        Returns:
            Dictionary with 'input_ids' and 'labels' tensors
        """
        start, end = self.chunks[idx]
        tokens = self.tokens[start:end]

        token_tensor = torch.tensor(tokens, dtype=torch.long)

        return {
            "input_ids": token_tensor[:-1],   # All tokens except last
            "labels": token_tensor[1:],        # All tokens except first (shifted by 1)
        }

    @property
    def vocab_size(self) -> int:
        """Vocabulary size from the tokenizer."""
        return len(self.tokenizer)
