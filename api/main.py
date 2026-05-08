"""
FastAPI Server
===============
REST API for serving the GPT model with:
- POST /api/generate — Full text generation
- POST /api/generate/stream — SSE streaming token-by-token
- GET /api/model/info — Model architecture details
- GET /api/health — Health check

Also serves the frontend static files.
"""

import os
import sys
import time
import json
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse
from transformers import GPT2Tokenizer

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model.config import ModelConfig
from model.transformer import GPTModel
from model.generate import TextGenerator
from api.schemas import (
    GenerateRequest,
    GenerateResponse,
    ModelInfoResponse,
    HealthResponse,
)


# ─── Global state ─────────────────────────────────────────────
generator: TextGenerator = None
model_config: ModelConfig = None
device: str = "cpu"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load model on startup, cleanup on shutdown."""
    global generator, model_config, device

    print("\n" + "=" * 60)
    print("STARTING GPT MODEL SERVER")
    print("=" * 60)

    # Detect device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load model configuration
    model_config = ModelConfig()

    # Check for trained checkpoint
    checkpoint_path = PROJECT_ROOT / "checkpoints" / "best_model.pt"
    fallback_checkpoints = sorted(
        (PROJECT_ROOT / "checkpoints").glob("checkpoint_epoch_*.pt"),
        reverse=True,
    ) if (PROJECT_ROOT / "checkpoints").exists() else []

    # Initialize model
    model = GPTModel(model_config)
    params = model.count_parameters()
    print(f"Model initialized: {params['total_millions']}M parameters")

    # Load weights if checkpoint exists
    if checkpoint_path.exists():
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Trained model weights loaded!")
    elif fallback_checkpoints:
        latest = fallback_checkpoints[0]
        print(f"Loading fallback checkpoint: {latest}")
        checkpoint = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Trained model weights loaded!")
    else:
        print("WARNING: No checkpoint found. Using randomly initialized model.")
        print("Train the model first with: python train_model.py")

    # Load tokenizer
    print("Loading GPT-2 tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    # Create generator
    generator = TextGenerator(model=model, tokenizer=tokenizer, device=device)

    print("=" * 60)
    print("SERVER READY")
    print("=" * 60 + "\n")

    yield  # Server runs here

    # Cleanup
    print("Shutting down server...")


# ─── App creation ─────────────────────────────────────────────
app = FastAPI(
    title="GPT-From-Scratch API",
    description="REST API for a decoder-only Transformer language model built from scratch",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── API Endpoints ────────────────────────────────────────────

@app.post("/api/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    """Generate text from a prompt (non-streaming).

    Returns the complete generated text at once.
    """
    if generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.time()

    try:
        # Run generation in a thread pool to not block the event loop
        generated = await asyncio.to_thread(
            generator.generate,
            prompt=request.prompt,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
            top_p=request.top_p,
            strategy=request.strategy,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    generation_time = (time.time() - start_time) * 1000  # ms

    # Count generated tokens (approximate)
    prompt_tokens = len(generator.tokenizer.encode(request.prompt))
    total_tokens = len(generator.tokenizer.encode(generated))
    new_tokens = total_tokens - prompt_tokens

    return GenerateResponse(
        generated_text=generated,
        prompt=request.prompt,
        tokens_generated=new_tokens,
        generation_time_ms=round(generation_time, 2),
    )


@app.post("/api/generate/stream")
async def generate_stream(request: GenerateRequest):
    """Stream generated text token-by-token using Server-Sent Events (SSE).

    Each event contains a single generated token. The stream ends with
    a [DONE] event.
    """
    if generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    async def event_stream():
        try:
            # Create the token generator
            token_gen = generator.generate_stream(
                prompt=request.prompt,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                strategy=request.strategy,
            )

            # Stream tokens as SSE events
            for token in token_gen:
                data = json.dumps({"token": token})
                yield f"data: {data}\n\n"
                # Small delay to allow the event loop to process other requests
                await asyncio.sleep(0)

            # Signal completion
            yield f"data: {json.dumps({'done': True})}\n\n"

        except Exception as e:
            error_data = json.dumps({"error": str(e)})
            yield f"data: {error_data}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/model/info", response_model=ModelInfoResponse)
async def get_model_info():
    """Get model architecture information."""
    if generator is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    params = generator.model.count_parameters()
    config = generator.model.config

    return ModelInfoResponse(
        total_parameters=params["total"],
        parameters_millions=params["total_millions"],
        n_layers=config.n_layers,
        n_heads=config.n_heads,
        d_model=config.d_model,
        max_seq_len=config.max_seq_len,
        vocab_size=config.vocab_size,
        device=device,
        pos_encoding=config.pos_encoding,
    )


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        model_loaded=generator is not None,
        device=device,
    )


# ─── Serve Frontend ───────────────────────────────────────────
frontend_dir = PROJECT_ROOT / "frontend"
if frontend_dir.exists():
    @app.get("/", response_class=HTMLResponse)
    async def serve_frontend():
        """Serve the main frontend page."""
        index_path = frontend_dir / "index.html"
        if index_path.exists():
            return index_path.read_text(encoding="utf-8")
        return "<h1>Frontend not found</h1>"

    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


# ─── Run with uvicorn ─────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
