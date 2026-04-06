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


if __name__ == "__main__":
    model, tokenizer = load_guppy_model()
    print("model loaded")
