# Concepts: What the Visualizations Teach

Insights from exploring GuppyLM (8.7M param, 6-layer transformer) through the radial residual notebook.

## 1. Determinism vs Stochasticity in LLMs

A common misconception is that LLMs are "purely statistical." In fact, the stochastic boundary is razor-thin.

### The deterministic zone (everything before sampling)

Given the same input tokens, the entire forward pass is a fixed function:

```
Input tokens
  → Token Embedding + Position Embedding
  → Transformer Block 0..5  (attention + FFN + residual)
  → LayerNorm
  → lm_head (linear projection to vocabulary logits)
  → softmax → probability distribution
```

Every operation above — matrix multiplications, softmax over attention weights, ReLU, LayerNorm, residual additions — produces bit-for-bit identical results on every run.

**Verified empirically on GuppyLM:** 3 forward passes on the same input, all 7 layers (embedding + 6 blocks), `max_diff = 0.00e+00`.

### The stochastic boundary

The *only* source of randomness is `torch.multinomial` — sampling a token from the probability distribution. The distribution `P("looking") = 0.35` is always 0.35. The only question is whether the dice land on it.

```
P("looking")=0.35, P("afraid")=0.12, P("the")=0.08, ...
                          │
          ─ ─ ─ ─ ─ ─ ─ ─│─ ─ ─ ─ ─  only stochastic boundary
                          │
                          ▼
                  torch.multinomial
                  (temperature, top-k)
```

**Verified empirically on GuppyLM:**
- Temperature=0.7, top_k=50: same prompt produced "looking at yourself", "looking through the glass", "afraid" — different samples from the same distribution.
- Greedy decoding (temperature≈0, top_k=1): "looking at yourself" all 3 runs — deterministic.

### What this means

The polar charts in the notebook visualize the deterministic part — the "thought," not the dice roll. The 384-dim representation is a fixed, reproducible fingerprint of how the model processed that input.

## 2. Contextualized Representations

### What the generation grid shows

Each token's polar chart is its **final-layer representation** — the 384-dim vector after all 6 transformer blocks and the final LayerNorm. This is the model's most processed representation, right before the vocabulary projection.

This is *not* the raw embedding (which is just a lookup table). The final-layer representation has absorbed context from all other visible tokens through 6 layers of self-attention.

### Causal attention preserves earlier representations

In a causal (autoregressive) transformer, position *i* can only attend to positions 0..*i*. This means:

- Adding token N+1 to the sequence does **not** change the representations of tokens 0..N.
- This is provably true because every operation is either position-independent (LayerNorm, FFN) or masked to only see the past (causal attention).
- This is exactly why **KV caching** works — it's an exact optimization, not an approximation.

Therefore, in the generation grid, each token's polar fingerprint is computed once and is final.

## 3. "Tokens to Think" — Why Chain of Thought Works

### The computational budget

Each token generation is exactly one forward pass — for GuppyLM, that's 6 layers of computation. That is the entire "thinking" budget per token.

The residual visualization (top section of the notebook) makes this visible: you see exactly 6 nudges transforming a representation. Each layer's residual shows which dimensions it pushed and by how much.

### How intermediate tokens extend computation

When the model generates chain-of-thought tokens, each new token gets a **fresh 6-layer forward pass** that can attend to all previously generated tokens. The generated text acts as external scratch paper:

1. Write a partial result as a token
2. On the next step, read it back via attention
3. Get another 6 layers of processing

So "thinking tokens" = more serial compute, mediated through text. A 6-layer model that generates 10 intermediate tokens effectively gets 60 layers of sequential processing (though not equivalent to a 60-layer model — the information must pass through the text bottleneck).

### What you could see in the notebook

Compare two prompts:
- Direct: `"What is 2+3?"` → model forced to answer immediately
- With scratch work: `"What is 2+3? Let me think: 2 plus 3 equals"` → richer context

The answer token's polar fingerprint would differ — the second has more context to attend to, potentially producing a representation closer to the correct answer in embedding space.

## 4. Hallucination Is Deterministic

### The core insight

Set temperature=0, top_k=1 (greedy, no randomness), and models still hallucinate confidently. The dice aren't to blame.

Hallucination lives in the deterministic zone. The model's learned weights map certain inputs to representations that are geometrically close to wrong-but-plausible tokens in embedding space.

### Why it happens

The model was trained to predict what **plausible text looks like**, not what is **true**. The sentence "The capital of Freedonia is Vienna" is structurally identical to "The capital of Austria is Vienna." The learned function maps similar-looking patterns to similar representations.

```
"capital of [country-like word]"
         │
         ▼ (deterministic forward pass)
    representation lands near real capital city embeddings
         │
         ▼
    P("Vienna")=0.25  ← confident and wrong
    P("Prague")=0.18
    P("Berlin")=0.12
```

The distribution *itself* is hallucinating. The wrong answer has the highest probability. Sampling can't fix this.

### What this looks like in embedding space

Two inputs that "look similar" to the model would produce similar polar fingerprints, even if one is factual and the other is nonsense. The visualization makes this geometry tangible — you can see that the model's representation space is organized by linguistic patterns, not by truth.

### Sampling's role

Sampling can make hallucination *worse* (picking a low-probability wrong answer that greedy decoding would have avoided), but the fundamental problem is that the deterministic computation assigns high probability to wrong answers for certain inputs.

## 5. The Residual Stream

### What the side-by-side charts show

The left polar chart shows the **full representation** after layer *k* (`input + residual`). The right shows **only the residual** — the nudge that layer applied.

Key observations:
- The full representation evolves subtly across layers — early and late layers produce similar silhouettes because each residual is small relative to the accumulated representation.
- The residual reveals each layer's unique fingerprint: which dimensions it chose to push and by how much.
- The 0.1x residual scaling in random-weight simulations mimics this trained behavior — in a trained model like GuppyLM, residuals are naturally small corrections, not rewrites.

### The residual stream hypothesis

The representation flowing through the transformer can be thought of as a "residual stream" that each layer reads from and writes to. No single layer dominates — the final representation is a sum of the original embedding plus many small, specialized contributions. The polar charts make this additive structure visible.
