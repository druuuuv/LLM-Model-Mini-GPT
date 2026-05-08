# 🧠 GPT-From-Scratch

A **decoder-only Transformer language model** (GPT-style architecture) built entirely from scratch using **PyTorch**. No high-level abstractions — every component from Multi-Head Self-Attention to the training loop is manually implemented.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────┐
│              Token Embedding                 │
│         (nn.Embedding: vocab → d_model)      │
├─────────────────────────────────────────────┤
│          Positional Encoding                 │
│     (Sinusoidal / Learned Embeddings)        │
├─────────────────────────────────────────────┤
│                                             │
│   ┌─────────────────────────────────────┐   │
│   │        Transformer Block ×N         │   │
│   │  ┌──────────────────────────────┐   │   │
│   │  │    RMSNorm + Residual        │   │   │
│   │  │    Multi-Head Self-Attention  │   │   │
│   │  │    (Causal Masked)           │   │   │
│   │  └──────────────────────────────┘   │   │
│   │  ┌──────────────────────────────┐   │   │
│   │  │    RMSNorm + Residual        │   │   │
│   │  │    Feed-Forward Network      │   │   │
│   │  │    (GELU Activation)         │   │   │
│   │  └──────────────────────────────┘   │   │
│   └─────────────────────────────────────┘   │
│                                             │
├─────────────────────────────────────────────┤
│            Final RMSNorm                     │
├─────────────────────────────────────────────┤
│         Language Model Head                  │
│     (Linear: d_model → vocab_size)           │
│        (Weight Tying)                        │
└─────────────────────────────────────────────┘
```

### Key Components (All From Scratch)
- **Multi-Head Self-Attention** — Separate Q/K/V projections, scaled dot-product attention, causal masking
- **Feed-Forward Network** — Two-layer MLP with GELU activation
- **RMS Layer Normalization** — Modern alternative to LayerNorm
- **Positional Encodings** — Both sinusoidal (Vaswani et al.) and learned (GPT-2 style)
- **Pre-Norm Architecture** — LayerNorm applied before each sublayer

### Default Configuration (~25M Parameters)
| Parameter | Value |
|-----------|-------|
| `d_model` | 512 |
| `n_layers` | 6 |
| `n_heads` | 8 |
| `d_ff` | 2048 |
| `max_seq_len` | 256 |
| `vocab_size` | 50,257 (GPT-2) |

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
# Downloads Shakespeare data automatically and starts training
python train_model.py

# Custom training settings
python train_model.py --epochs 20 --batch-size 16 --lr 1e-4

# Smaller model (faster training)
python train_model.py --d-model 256 --n-layers 4 --n-heads 4

# Resume training
python train_model.py --resume checkpoints/checkpoint_epoch_5.pt
```

### 3. Serve the Model
```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 4. Open the Chat Interface
Navigate to [http://localhost:8000](http://localhost:8000) in your browser.

---

## 📁 Project Structure

```
├── model/
│   ├── config.py          # Model hyperparameters (ModelConfig dataclass)
│   ├── attention.py       # Multi-Head Self-Attention (from scratch)
│   ├── layers.py          # FFN, RMSNorm, TransformerBlock
│   ├── positional.py      # Sinusoidal & Learned positional encodings
│   ├── transformer.py     # Full GPT model assembly
│   └── generate.py        # Text generation (greedy, top-k, top-p)
│
├── training/
│   ├── dataset.py         # TextDataset with GPT-2 tokenizer
│   ├── train.py           # Training loop (AdamW + CrossEntropy)
│   └── utils.py           # Checkpointing, LR scheduling, metrics
│
├── api/
│   ├── main.py            # FastAPI server with SSE streaming
│   └── schemas.py         # Pydantic request/response models
│
├── frontend/
│   ├── index.html         # Chat interface
│   ├── style.css          # Premium dark glassmorphism theme
│   └── script.js          # Streaming fetch + UI logic
│
├── data/                  # Training text files (.txt)
├── checkpoints/           # Saved model weights
├── train_model.py         # CLI training entry point
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

---

## 🔧 Training Pipeline

### Optimizer: AdamW
- Decoupled weight decay regularization
- Betas: (0.9, 0.95) — GPT-3 style
- Weight decay: 0.1

### Loss: CrossEntropyLoss
- Next-token prediction objective
- Optional label smoothing

### Learning Rate Schedule
- Linear warmup (100 steps default)
- Cosine annealing decay
- Minimum LR ratio: 0.1

### Stability
- Gradient clipping (max norm = 1.0)
- Mixed precision training support (FP16)
- Periodic checkpointing

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/generate` | Generate text (non-streaming) |
| `POST` | `/api/generate/stream` | Stream tokens via SSE |
| `GET` | `/api/model/info` | Model architecture info |
| `GET` | `/api/health` | Health check |
| `GET` | `/` | Chat web interface |

### Example Request
```bash
curl -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "To be or not to be", "max_tokens": 50, "temperature": 0.8}'
```

---

## 🎨 Web Interface

A premium dark-themed chat interface with:
- **Real-time streaming** — tokens appear as they're generated (SSE)
- **Adjustable parameters** — temperature, top-k, top-p, max tokens
- **Multiple strategies** — greedy, top-k, top-p (nucleus) sampling
- **Model info panel** — live parameter count, device, architecture
- **Responsive design** — works on desktop and mobile
- **Glassmorphism aesthetic** — modern dark theme with gradient accents

---

## 📚 Technical Deep Dive

### Multi-Head Self-Attention
```
Q = X @ W_q    # Query projection
K = X @ W_k    # Key projection  
V = X @ W_v    # Value projection

# Scaled dot-product attention with causal mask
scores = (Q @ K^T) / sqrt(d_k)
scores = mask_future_positions(scores)  # Causal mask
weights = softmax(scores)
output = weights @ V
```

### Causal Masking
The lower-triangular causal mask prevents each token from attending to future tokens, enforcing the autoregressive property:
```
[1, 0, 0, 0]     Position 0 sees: [0]
[1, 1, 0, 0]     Position 1 sees: [0, 1]
[1, 1, 1, 0]     Position 2 sees: [0, 1, 2]
[1, 1, 1, 1]     Position 3 sees: [0, 1, 2, 3]
```

### Decoding Strategies
- **Greedy**: Always pick argmax — deterministic but repetitive
- **Top-K**: Sample from K most likely tokens — controlled randomness
- **Top-P (Nucleus)**: Sample from smallest set exceeding probability P — adaptive

---

## 📄 License

MIT License — feel free to use, modify, and distribute.

---

*Built from scratch to deeply understand the mathematics behind GPT-style Transformer models.*
