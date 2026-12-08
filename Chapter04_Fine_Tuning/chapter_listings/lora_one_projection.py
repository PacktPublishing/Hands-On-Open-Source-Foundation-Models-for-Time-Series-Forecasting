"""Chapter 4, section "Family 3: Parameter-efficient fine-tuning", which names this script: LoRA on one
attention projection of Chronos-Bolt, W' = W + (alpha / r) B A, the chapter's LoRA equation.

Run from the chapter folder in the env-ft-core environment:
    .venv-ft-core/bin/python chapter_listings/lora_one_projection.py
"""
import torch
from chronos import BaseChronosPipeline
from peft import LoraConfig, get_peft_model

net = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu").model
W = net.encoder.block[0].layer[0].SelfAttention.q            # a 512 x 512 query projection, no bias
W0 = W.weight.detach().clone()                               # keep a copy: merging writes into W
print("frozen weights of W:", W0.numel())

net.get_input_embeddings = lambda: torch.nn.Identity()       # peft asks for it; patch embeddings are not tied
cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q", "k", "v", "o"], lora_dropout=0.0, bias="none")
lora = get_peft_model(net, cfg)
q = lora.base_model.model.encoder.block[0].layer[0].SelfAttention.q
A, B = q.lora_A["default"].weight, q.lora_B["default"].weight  # (8, 512) and (512, 8); B starts at zero
print("trainable weights for W:", A.numel() + B.numel(), "| B is zero:", bool((B == 0).all()))
trainable, total = lora.get_nb_trainable_parameters()
print(f"trainable in the whole network: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

with torch.no_grad():                                          # pretend training moved B, then merge
    B.normal_(std=0.01)
    delta = (16 / 8) * B @ A                                   # (alpha / r) B A
    merged = lora.merge_and_unload()
W_new = merged.encoder.block[0].layer[0].SelfAttention.q.weight
print("merged W equals W + (alpha / r) B A:", torch.allclose(W_new, W0 + delta, atol=1e-6))
