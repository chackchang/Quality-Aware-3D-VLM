# Quality-Aware 3D-VLM: Degradation-Resilient Multimodal LLM via Precision-Weighted gPoE

A multimodal LLM for RGB + 3D point-cloud reasoning that stays robust when the depth
sensor degrades. Built on [TinyLLaVA Factory](https://github.com/TinyLLaVA/TinyLLaVA_Factory),
targeting **Qwen2.5-3B** as the language backbone, with a **quality-aware
product-of-experts (gPoE)** connector that fuses image and point features in
*precision* space.

---

## Overview

Standard RGB-D multimodal LLMs concatenate or add modality features, so a noisy or
missing point cloud corrupts the fused representation. This project makes the point
stream **quality-aware end to end**:

1. **Local observation quality** is predicted per image patch from the point cloud
   geometry (density, hole fraction, plane-fit residual), giving a scalar badness
   score `s_hat` for every token.
2. **The predicted quality sets the point modality's precision** (`sigma_P^2`), so
   unreliable 3D regions are automatically down-weighted during fusion — no manual
   dropout schedules.
3. **Fusion is performed in precision space** (generalized product of experts), so
   the posterior precision is the sum of modality precisions.
4. **Missing depth degrades gracefully**: with no point context the posterior
   collapses exactly to the RGB posterior.

The 3D operators (`oqpf/`) are ported from the validated research codebase
[OQPF](https://github.com/chackchang/OQPF) (`none-point-private` branch), core
mathematics only.

---

## Architecture

```
                 RGB image                              point cloud
                     │                                      │
             vision tower (768-d)                  point tokens (1152-d)
                     │                                      │
              Linear 768→d                           Linear 1152→d
                     │                                      │
        SparseLocalMix (1-ring)  ────────────  SparseLocalMix (1-ring)
                     │                                      │
        shared / private split                 shared features  (x_pt)
              │        │                              │           │
          S_I (d)   P_I (d)                     S_P (d) ──────────┤
              │        │                              │           │
              │     Dropout                     quality VAE   point VAE
              │        │                     σ_I² (per-dim)  μ_P, σ_P²(ŝ)
              │        │                              │           │
              └────────┴─────────── precision-weighted gPoE ──────┘
                                            │
                                    h = μ + σ⊙ε  (train) / μ (eval)
                                            │
                              fused = Dec(h) + g_I ⊙ P_I
                                            │
                       LayerNorm → Linear(d→2048) → GELU → Linear(2048→2048)
                                            │
                                   Qwen2.5-3B token space
```

### Precision-weighted gPoE

Each modality provides a Gaussian posterior over a shared latent `h`:

* image: `q_I = N(μ_I, diag(σ_I²))` — diagonal variance predicted by the VAE;
* point: `q_P = N(μ_P, σ_P²)` — scalar variance `σ_P² = softplus(2.5·ŝ − 2.2)`
  from the predicted geometric badness `ŝ` (initialized at the validated
  operating point `2.5 / −2.2`).

Fusion with per-token point context `c ∈ {0,1}` (own point or 1-ring neighbour):

```
Λ = 1/σ_I²  +  c · 1/σ_P²
μ = (μ_I/σ_I² + c·μ_P/σ_P²) / Λ
σ² = 1/Λ
```

`c = 0` (no depth) gives `μ = μ_I`, `σ² = σ_I²` exactly — the RGB-only posterior.
The private RGB stream `P_I` is added back through a gate
`g_I = σ(W[h; P_I])` with a mild negative bias (`−0.2`), encouraging the shared
latent to carry the cross-modal information and private detail to stay residual.

Defaults (Qwen2.5-3B): `d = 256`, latent `= 128`, grid `24×24 = 576` tokens,
RGB dim `768`, point dim `1152`, LLM hidden `2048`. The connector has **≈5.9M**
trainable parameters.

### Auxiliary objective

When a point cloud and a badness target `s_P` are supplied, the connector exposes
its posteriors via `last_aux_out`, and the model adds:

```
L = L_CE  +  L_quality  +  0.002 · L_align  +  0.006 · L_kl
```

| term | definition | mask |
| --- | --- | --- |
| `L_quality` | MSE between `ŝ` and geometric badness `s_P` | tokens with point context |
| `L_align` | symmetric KL `KL(q_I‖q_P) + KL(q_P‖q_I)` | tokens with point context |
| `L_kl` | prior KL of both posteriors to `N(0, I)` | point-KL on point context, image-KL on valid tokens |

Without `pt_tokens` or `s_P` the model returns the plain VLM cross-entropy loss —
100% backward compatible with upstream TinyLLaVA training, inference and generation.

---

## Repository layout

```
oqpf/                                      # vendored OQPF core operators
├── local_mix.py                           #   SparseLocalMix (1-ring grid mixing)
├── vae.py                                 #   SharedVAE / SharedPrivateVAE
├── quality.py                             #   label-free geometric badness s_P
└── __init__.py

tinyllava/model/connector/oqpf_projector.py   # OQPFQualityConnector ("oqpf_gpoe")
tinyllava/model/modeling_tinyllava.py         # 3D inputs + auxiliary-loss hook
scripts/test_vlm_e2e_smoke.py                 # offline end-to-end forward/backward test
scripts/zero2.json                            # DeepSpeed ZeRO-2 config
```

---

## Quick start

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -e .
python scripts/test_vlm_e2e_smoke.py
```

The smoke test builds a 2-layer Qwen2 model (~0.14M params) with a dummy vision
tower, then runs the **full `TinyLlavaForConditionalGeneration.forward`** on
synthetic images, point tokens and `s_P`. It verifies:

* the standard RGB-only VLM loss still works;
* the fused loss equals cross-entropy **plus** the auxiliary term exactly;
* `loss.backward()` reaches the connector and the vision tower;
* a non-OQPF connector simply ignores the 3D arguments.

Expected output:

```
[1/4] standard VLM loss ............ 4.8982
[2/4] fused VLM loss (no s_P) ...... 4.9069
[3/4] fused loss w/ aux ............ 5.3381 (L_quality=0.3146, L_align=18.9820, L_kl=11.3390)
      backward ok: |g_connector|=1.467e+03, |g_vision|=2.417e+01
[4/4] identity connector, 3D ignored  4.8739

Model params: 0.14M | SMOKE TEST PASSED
```

No model weights are downloaded. `deepspeed`/`peft` are stubbed automatically when
not installed; the script also runs on CPU.

---

## Model configuration

Set the connector in the model config (`config.json`):

```json
{
  "connector_type": "oqpf_gpoe",
  "vision_hidden_size": 768,
  "point_hidden_size": 1152,
  "hidden_size": 2048,
  "oqpf_hidden_dim": 256,
  "oqpf_latent_dim": 128,
  "oqpf_grid_size": [24, 24]
}
```

`hidden_size` must equal the LLM hidden size (2048 for Qwen2.5-3B). The connector
registers itself as `oqpf_gpoe` when `tinyllava.model.connector` is imported.

### Data contract

`TinyLlavaForConditionalGeneration.forward` accepts these optional 3D arguments in
addition to the standard `images` / `image_sizes`:

| argument | shape | dtype | meaning |
| --- | --- | --- | --- |
| `pt_tokens` | `[B, N, 1152]` | float | per-patch point features (Point-MAE style) |
| `patch_coords` | `[B, N, 2]` | long | global `(row, col)` on the `24×24` grid |
| `token_mask` | `[B, N]` | bool | valid image tokens |
| `token_has_point` | `[B, N]` | bool | patch owns at least one 3D point |
| `s_P` | `[B, N, 1]` | float | geometric badness target per patch |

All fields are optional. Because HuggingFace `Trainer` calls `model(**batch)`,
a dataset collator only needs to emit these keys for the 3D objective to switch on.

---

## Training: Qwen2.5-3B + DeepSpeed ZeRO-2

The connector and auxiliary loss plug into the stock TinyLLaVA training loop. A
representative stage-2 (instruction tuning) command:

```bash
deepspeed --include localhost:0,1,2,3,4,5,6,7 --master_port 29500 \
    tinyllava/train/train.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path Qwen/Qwen2.5-3B-Instruct \
    --vision_tower openai/clip-vit-large-patch14-336 \
    --connector_type oqpf_gpoe \
    --training_recipe common \
    --tune_type_llm frozen \
    --tune_type_vision_tower frozen \
    --tune_type_connector full \
    --data_path /path/to/data.json \
    --image_folder /path/to/images \
    --bf16 True \
    --model_max_length 2048 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-5 \
    --output_dir ./checkpoints/qav3d-qwen2.5-3b
```

Notes:

* **ZeRO-2** (`scripts/zero2.json`) shards gradients and optimizer states across
  GPUs while keeping parameters replicated — enough for a ~5.9M-parameter
  connector on top of a frozen or LoRA-tuned 3B LLM, and cheaper than ZeRO-3.
* With `tune_type_llm full`, switch to `scripts/zero3.json` and the upstream
  `finetune_qwen2.sh` recipe.
* The auxiliary loss is attached inside `forward`; no trainer subclass is needed.
  Per-term losses are logged in `model.last_oqpf_losses` for tensorboard/W&B.

---

## Status and limitations

* The connector, the 3D forward hook and the auxiliary objective are implemented
  and smoke-tested end to end (CPU, synthetic data).
* The 3D dataset/collator that produces `pt_tokens` and `s_P` is **not** part of
  this repository; the training hook is ready, but real training needs a
  point-cloud dataloader.
* No benchmark numbers are reported yet.

---

## Acknowledgements

* Base framework: [TinyLLaVA Factory](https://github.com/TinyLLaVA/TinyLLaVA_Factory)
  (Apache-2.0) — modular small-scale LMM training code.
* 3D fusion operators: [OQPF](https://github.com/chackchang/OQPF)
  (`none-point-private` branch), core math only.
* Fusion formulation inspired by generalized product-of-experts and
  shared/private multimodal VAEs
  ([Martens & Yau](https://github.com/kasparmartens/shared-private-multimodalVAE)).

Licensed under Apache-2.0, inherited from TinyLLaVA Factory.
