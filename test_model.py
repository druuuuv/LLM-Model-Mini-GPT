"""Quick test to verify the model architecture works correctly."""

import torch
from model.config import ModelConfig
from model.transformer import GPTModel

# Create model
config = ModelConfig()
model = GPTModel(config)
params = model.count_parameters()

print("=" * 50)
print("MODEL ARCHITECTURE TEST")
print("=" * 50)
print(f"Config: {config}")
print(f"Parameters: {params['total_millions']}M ({params['total']:,})")

# Test forward pass
x = torch.randint(0, config.vocab_size, (2, 32))
logits = model(x)
print(f"\nForward pass:")
print(f"  Input shape:  {x.shape} (batch=2, seq_len=32)")
print(f"  Output shape: {logits.shape} (batch=2, seq_len=32, vocab={config.vocab_size})")

# Verify shapes
assert logits.shape == (2, 32, config.vocab_size), "Output shape mismatch!"

# Test with max sequence length
x_max = torch.randint(0, config.vocab_size, (1, config.max_seq_len))
logits_max = model(x_max)
print(f"\nMax sequence length test:")
print(f"  Input shape:  {x_max.shape}")
print(f"  Output shape: {logits_max.shape}")

print("\n✓ All tests passed!")
