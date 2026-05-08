"""
API Schemas
============
Pydantic models for request/response validation in the FastAPI server.
"""

from pydantic import BaseModel, Field
from typing import Optional


class GenerateRequest(BaseModel):
    """Request body for text generation endpoints.

    Attributes:
        prompt: The input text to continue generating from
        max_tokens: Maximum number of new tokens to generate
        temperature: Sampling temperature (higher = more random)
        top_k: Number of top tokens to consider for top-k sampling
        top_p: Cumulative probability threshold for nucleus sampling
        strategy: Decoding strategy ('greedy', 'top_k', or 'top_p')
    """
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Input text prompt",
        examples=["Once upon a time"],
    )
    max_tokens: int = Field(
        default=100,
        ge=1,
        le=500,
        description="Maximum number of tokens to generate",
    )
    temperature: float = Field(
        default=0.8,
        ge=0.01,
        le=2.0,
        description="Sampling temperature",
    )
    top_k: int = Field(
        default=50,
        ge=1,
        le=200,
        description="Top-k sampling parameter",
    )
    top_p: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Top-p (nucleus) sampling parameter",
    )
    strategy: str = Field(
        default="top_p",
        description="Decoding strategy: 'greedy', 'top_k', or 'top_p'",
    )


class GenerateResponse(BaseModel):
    """Response body for the non-streaming generation endpoint.

    Attributes:
        generated_text: The full generated text (including prompt)
        prompt: The original input prompt
        tokens_generated: Number of tokens that were generated
        generation_time_ms: Time taken for generation in milliseconds
    """
    generated_text: str
    prompt: str
    tokens_generated: int
    generation_time_ms: float


class ModelInfoResponse(BaseModel):
    """Response body for the model info endpoint.

    Attributes:
        model_name: Name of the model
        total_parameters: Total number of parameters
        parameters_millions: Parameters in millions
        n_layers: Number of transformer layers
        n_heads: Number of attention heads
        d_model: Model dimension
        max_seq_len: Maximum sequence length
        vocab_size: Vocabulary size
        device: Device the model is running on
        pos_encoding: Type of positional encoding
    """
    model_name: str = "GPT-From-Scratch"
    total_parameters: int
    parameters_millions: float
    n_layers: int
    n_heads: int
    d_model: int
    max_seq_len: int
    vocab_size: int
    device: str
    pos_encoding: str


class HealthResponse(BaseModel):
    """Response for health check endpoint."""
    status: str = "healthy"
    model_loaded: bool
    device: str
