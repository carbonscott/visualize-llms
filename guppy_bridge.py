"""Bridge between GuppyLM and the visualization notebooks.

Downloads the model from HuggingFace Hub and provides helpers
for loading and running inference with intermediate extraction.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "guppylm-9M")
GUPPY_EXTERNAL = os.path.join(PROJECT_ROOT, "externals", "guppylm")


def ensure_model_downloaded() -> str:
    """Download arman-bd/guppylm-9M into models/guppylm-9M/ if not present.

    Returns the path to the local model directory.
    """
    if os.path.isfile(os.path.join(MODEL_DIR, "pytorch_model.bin")):
        return MODEL_DIR

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="arman-bd/guppylm-9M",
        local_dir=MODEL_DIR,
    )
    return MODEL_DIR


def load_guppy_model():
    """Load the GuppyLM model and tokenizer.

    Returns (model, tokenizer) tuple.
    """
    import torch
    from tokenizers import Tokenizer

    # Make sure the model files are available
    model_dir = ensure_model_downloaded()

    # Add externals/guppylm to sys.path so we can import the package
    if GUPPY_EXTERNAL not in sys.path:
        sys.path.insert(0, GUPPY_EXTERNAL)

    from guppylm.config import GuppyConfig
    from guppylm.model import GuppyLM

    import json

    config_path = os.path.join(model_dir, "config.json")
    with open(config_path) as f:
        cfg = json.load(f)

    config = GuppyConfig(
        vocab_size=cfg.get("vocab_size", 4096),
        max_seq_len=cfg.get("max_position_embeddings", cfg.get("max_seq_len", 128)),
        d_model=cfg.get("hidden_size", cfg.get("d_model", 384)),
        n_layers=cfg.get("num_hidden_layers", cfg.get("n_layers", 6)),
        n_heads=cfg.get("num_attention_heads", cfg.get("n_heads", 6)),
        ffn_hidden=cfg.get("intermediate_size", cfg.get("ffn_hidden", 768)),
        dropout=cfg.get("hidden_dropout_prob", cfg.get("dropout", 0.1)),
        pad_id=cfg.get("pad_token_id", cfg.get("pad_id", 0)),
        bos_id=cfg.get("bos_token_id", cfg.get("bos_id", 1)),
        eos_id=cfg.get("eos_token_id", cfg.get("eos_id", 2)),
    )

    checkpoint_path = os.path.join(model_dir, "pytorch_model.bin")
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model = GuppyLM(config)
    filtered = {k: v for k, v in state_dict.items() if k in model.state_dict()}
    model.load_state_dict(filtered)
    model.eval()

    tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))

    total, _ = model.param_count()
    print(f"GuppyLM loaded: {total/1e6:.1f}M params")

    return model, tokenizer


def _clean_token(tok):
    """Replace BPE byte-level space marker with a regular space."""
    return tok.replace("\u0120", " ")


def forward_with_intermediates(model, tokenizer, text):
    """Run a forward pass and capture per-layer intermediates via hooks.

    Returns dict with:
        token_names: list[str] of decoded BPE tokens
        outputs_per_layer: list of numpy arrays [n_tokens, d_model] (7 = embedding + 6 layers)
        residuals_per_layer: list of numpy arrays [n_tokens, d_model] (6 layers)
    """
    import torch
    import numpy as np

    encoding = tokenizer.encode(text)
    token_ids = encoding.ids
    token_names = [_clean_token(t) for t in encoding.tokens]

    input_ids = torch.tensor([token_ids], dtype=torch.long)

    # Storage for hook captures
    block_inputs = []
    block_outputs = []

    def make_hook(store_in, store_out):
        def hook_fn(module, inp, out):
            # inp is a tuple; first element is the hidden state tensor
            store_in.append(inp[0].detach().squeeze(0).cpu().numpy())
            store_out.append(out.detach().squeeze(0).cpu().numpy())
        return hook_fn

    # Register hooks on each Block
    handles = []
    for block in model.blocks:
        h = block.register_forward_hook(make_hook(block_inputs, block_outputs))
        handles.append(h)

    try:
        with torch.no_grad():
            model(input_ids)
    finally:
        for h in handles:
            h.remove()

    # outputs_per_layer[0] = embedding output (= input to first block)
    # outputs_per_layer[1..6] = output of each block
    outputs_per_layer = [block_inputs[0]] + block_outputs

    # residuals[i] = block_output[i] - block_input[i]
    residuals_per_layer = [
        block_outputs[i] - block_inputs[i] for i in range(len(block_inputs))
    ]

    return {
        "token_names": token_names,
        "outputs_per_layer": outputs_per_layer,
        "residuals_per_layer": residuals_per_layer,
    }


def generate_with_embeddings(model, tokenizer, prompt, max_tokens=32):
    """Autoregressive generation capturing final-layer embeddings.

    Runs the model autoregressively, collecting the post-LayerNorm
    (final-layer) embedding for every token position at each step.

    Returns dict with:
        prompt_tokens: list[str] of BPE token strings for the prompt
        prompt_embeddings: numpy array [n_prompt, d_model]
        generated_tokens: list[str] of BPE token strings for generated tokens
        generated_embeddings: numpy array [n_generated, d_model]
    """
    import torch
    import torch.nn.functional as F
    import numpy as np

    encoding = tokenizer.encode(prompt)
    token_ids = encoding.ids
    prompt_token_names = [_clean_token(t) for t in encoding.tokens]

    idx = torch.tensor([token_ids], dtype=torch.long)

    # Hook the final LayerNorm to capture post-norm hidden states
    captured = []

    def norm_hook(module, inp, out):
        captured.append(out.detach().squeeze(0).cpu().numpy())

    handle = model.norm.register_forward_hook(norm_hook)

    generated_token_names = []
    generated_embeds = []

    try:
        with torch.no_grad():
            # Forward pass on prompt to get prompt embeddings + first logits
            logits, _ = model(idx)
            prompt_embeddings = captured[-1]  # [n_prompt, d_model]

            for _ in range(max_tokens):
                # Sample next token — suppress EOS/BOS/PAD so generation
                # always produces max_tokens content tokens
                next_logits = logits[:, -1, :] / 0.7
                for suppress_id in (model.config.eos_id, model.config.bos_id,
                                    model.config.pad_id):
                    next_logits[:, suppress_id] = float("-inf")
                v, _ = torch.topk(next_logits, min(50, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(next_logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

                # Decode the generated token
                tok_str = tokenizer.id_to_token(next_id.item())
                if tok_str is None:
                    tok_str = tokenizer.decode([next_id.item()])
                generated_token_names.append(_clean_token(tok_str))

                # Extend sequence and run forward
                idx = torch.cat([idx, next_id], dim=1)
                idx_cond = idx[:, -model.config.max_seq_len :]
                captured.clear()
                logits, _ = model(idx_cond)

                # Last position embedding = the new token's embedding
                generated_embeds.append(captured[-1][-1])
    finally:
        handle.remove()

    if generated_embeds:
        generated_embeddings = np.stack(generated_embeds)
    else:
        generated_embeddings = np.empty((0, prompt_embeddings.shape[1]))

    return {
        "prompt_tokens": prompt_token_names,
        "prompt_embeddings": prompt_embeddings,
        "generated_tokens": generated_token_names,
        "generated_embeddings": generated_embeddings,
    }


if __name__ == "__main__":
    model, tokenizer = load_guppy_model()
    print("model loaded")

    result = forward_with_intermediates(model, tokenizer, "The quick brown fox")
    print(f"token_names: {result['token_names'][:5]}...")
    print(f"outputs_per_layer: {len(result['outputs_per_layer'])} layers")
    for i, arr in enumerate(result['outputs_per_layer']):
        print(f"  layer {i}: shape {arr.shape}")
    print(f"residuals_per_layer: {len(result['residuals_per_layer'])} layers")
    for i, arr in enumerate(result['residuals_per_layer']):
        print(f"  residual {i}: shape {arr.shape}")

    print("\n--- generate_with_embeddings ---")
    gen = generate_with_embeddings(model, tokenizer, "The quick brown fox")
    print(f"prompt_tokens: {gen['prompt_tokens']}")
    print(f"prompt_embeddings: {gen['prompt_embeddings'].shape}")
    print(f"generated_tokens: {gen['generated_tokens'][:10]}")
    print(f"generated_embeddings: {gen['generated_embeddings'].shape}")
