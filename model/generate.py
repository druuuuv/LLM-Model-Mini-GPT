"""
Text Generation
================
Implements various decoding strategies for autoregressive text generation:
- Greedy decoding: Always pick the highest-probability token
- Top-k sampling: Sample from the k most likely tokens
- Top-p (nucleus) sampling: Sample from the smallest set of tokens
  whose cumulative probability exceeds p
- Temperature scaling: Control randomness of sampling

Also provides a token-by-token generator for streaming output.
"""

import torch
import torch.nn.functional as F
from typing import Generator, Optional

from .transformer import GPTModel
from .config import ModelConfig


class TextGenerator:
    """Text generation engine for the GPT model.

    Supports multiple decoding strategies and streaming generation.

    Args:
        model: Trained GPTModel instance
        tokenizer: Hugging Face tokenizer (e.g., GPT2Tokenizer)
        device: Device to run generation on ('cuda' or 'cpu')
    """

    def __init__(self, model: GPTModel, tokenizer, device: str = "cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        strategy: str = "top_p",
    ) -> str:
        """Generate text given a prompt.

        Args:
            prompt: Input text prompt
            max_new_tokens: Maximum number of tokens to generate
            temperature: Temperature for scaling logits (higher = more random)
            top_k: Number of top tokens to consider for top-k sampling
            top_p: Cumulative probability threshold for nucleus sampling
            strategy: Decoding strategy ('greedy', 'top_k', or 'top_p')

        Returns:
            Generated text string (including the original prompt)
        """
        tokens = []
        for token in self._generate_tokens(
            prompt, max_new_tokens, temperature, top_k, top_p, strategy
        ):
            tokens.append(token)

        # Decode all tokens together for proper detokenization
        input_ids = self.tokenizer.encode(prompt)
        all_ids = input_ids + tokens
        return self.tokenizer.decode(all_ids, skip_special_tokens=True)

    @torch.no_grad()
    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        strategy: str = "top_p",
    ) -> Generator[str, None, None]:
        """Stream generated text token by token.

        Yields individual decoded tokens as they are generated,
        enabling real-time streaming to a frontend.

        Args:
            prompt: Input text prompt
            max_new_tokens: Maximum number of tokens to generate
            temperature: Temperature for scaling logits
            top_k: Number of top tokens for top-k sampling
            top_p: Cumulative probability for nucleus sampling
            strategy: Decoding strategy ('greedy', 'top_k', or 'top_p')

        Yields:
            Individual decoded token strings
        """
        for token_id in self._generate_tokens(
            prompt, max_new_tokens, temperature, top_k, top_p, strategy
        ):
            # Decode individual token
            token_str = self.tokenizer.decode([token_id])
            yield token_str

    def _generate_tokens(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        strategy: str,
    ) -> Generator[int, None, None]:
        """Core token generation loop.

        Generates token IDs one at a time using the specified strategy.

        Yields:
            Individual token IDs
        """
        # Encode the prompt
        input_ids = self.tokenizer.encode(prompt)
        ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)

        max_seq_len = self.model.config.max_seq_len

        for _ in range(max_new_tokens):
            # Truncate to max_seq_len if necessary (sliding window)
            context = ids[:, -max_seq_len:]

            # Forward pass to get logits
            logits = self.model(context)

            # Take logits for the last position only
            # (B, T, vocab_size) -> (B, vocab_size)
            next_logits = logits[:, -1, :]

            # Apply temperature scaling
            if temperature != 1.0:
                next_logits = next_logits / temperature

            # Select next token based on strategy
            if strategy == "greedy":
                next_token = self._greedy_decode(next_logits)
            elif strategy == "top_k":
                next_token = self._top_k_sample(next_logits, top_k)
            elif strategy == "top_p":
                next_token = self._top_p_sample(next_logits, top_p)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            # Check for EOS token
            if next_token.item() == self.tokenizer.eos_token_id:
                break

            # Append to sequence
            ids = torch.cat([ids, next_token.unsqueeze(0)], dim=1)

            yield next_token.item()

    @staticmethod
    def _greedy_decode(logits: torch.Tensor) -> torch.Tensor:
        """Greedy decoding: select the token with highest probability.

        Args:
            logits: Logits of shape (B, vocab_size)

        Returns:
            Selected token ID of shape (B,)
        """
        return torch.argmax(logits, dim=-1)

    @staticmethod
    def _top_k_sample(logits: torch.Tensor, k: int) -> torch.Tensor:
        """Top-k sampling: sample from the k most likely tokens.

        Sets all logits outside the top-k to -inf before sampling.

        Args:
            logits: Logits of shape (B, vocab_size)
            k: Number of top tokens to keep

        Returns:
            Sampled token ID of shape (B,)
        """
        # Get the top-k values and their indices
        top_k_values, _ = torch.topk(logits, k, dim=-1)

        # Get the minimum value in top-k (threshold)
        threshold = top_k_values[:, -1].unsqueeze(-1)

        # Zero out everything below the threshold
        logits = logits.masked_fill(logits < threshold, float("-inf"))

        # Convert to probabilities and sample
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    @staticmethod
    def _top_p_sample(logits: torch.Tensor, p: float) -> torch.Tensor:
        """Top-p (nucleus) sampling: sample from the smallest set of tokens
        whose cumulative probability exceeds p.

        This adaptively selects the number of tokens to consider based on
        the shape of the probability distribution.

        Args:
            logits: Logits of shape (B, vocab_size)
            p: Cumulative probability threshold (0.0 to 1.0)

        Returns:
            Sampled token ID of shape (B,)
        """
        # Sort logits in descending order
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)

        # Compute cumulative probabilities
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Create mask for tokens to remove (cumulative prob > p)
        # Shift right by 1 to keep at least one token
        sorted_mask = cumulative_probs - sorted_probs > p

        # Set filtered logits to -inf
        sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))

        # Restore original ordering
        logits = torch.zeros_like(logits).scatter_(
            dim=-1, index=sorted_indices, src=sorted_logits
        )

        # Convert to probabilities and sample
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
