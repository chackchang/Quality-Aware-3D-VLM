# Quality-Aware 3D-VLM: Degradation-Resilient Multimodal LLM via Precision-Weighted gPoE

A multimodal LLM for RGB + 3D point-cloud reasoning that stays robust when the depth
sensor degrades. Built on [TinyLLaVA Factory](https://github.com/TinyLLaVA/TinyLLaVA_Factory),
targeting **Qwen2.5-3B** as the language backbone, with a **quality-aware
product-of-experts (gPoE)** connector that fuses image and point features in
*precision* space.

![Quality-Aware 3D-VLM architecture](assets/architecture.webp)

*Figure 1 — RGB + point-cloud precision-weighted gPoE architecture (TinyLLaVA backbone, Qwen2.5-3B).*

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
├── degradation_3d.py                      #   dropout / hole / noise + grid alignment
└── __init__.py

tinyllava/model/connector/oqpf_projector.py   # OQPFQualityConnector ("oqpf_gpoe")
tinyllava/model/connector/mlp_3d.py           # MLPConcatConnector ("mlp_3d" ablation)
tinyllava/model/modeling_tinyllava.py         # 3D inputs + auxiliary-loss hook
tinyllava/data/dataset_3d.py                  # LazySupervised3DDataset + 3D collator
scripts/prepare_scanqa_features.py            # offline ScanQA -> .pt feature bundles
scripts/eval_scanqa_robustness.py             # EM@1 / BLEU-4 / w_P_mean per condition
scripts/train_grpo.py                         # UG-GRPO post-training (LoRA, rewards)
scripts/benchmark_serving.py                  # Table 1 + Table 2 (infra + robustness)
scripts/test_vlm_e2e_smoke.py                 # connector forward/backward smoke test
scripts/test_train_eval_smoke.py              # data -> Trainer -> eval closed loop
scripts/test_grpo_serving_smoke.py            # rewards + pruning + LoRA + tables smoke
requirements_ext.txt                          # optional trl / vllm extras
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

> **Environment note.** Use **Python 3.9 / 3.10**. On Python 3.11+ importing
> `tinyllava.data.template` fails with
> `ValueError: mutable default <class 'StringFormatter'> ... use default_factory`:
> the upstream templates use dataclass *instance* defaults, which CPython 3.11+
> rejects. This is an upstream TinyLLaVA limitation, unrelated to the OQPF code.

The full pipeline (dummy ScanQA -> `LLaVATrainer` -> robustness eval) is covered
by a second offline test:

```bash
python scripts/test_train_eval_smoke.py
# [smoke] dummy data ready -> 2 Trainer steps -> eval on 3 conditions -> PASS
```

It generates 10 train / 4 eval synthetic ScanQA samples, trains for two real
steps on CPU, saves a checkpoint, evaluates `clean / sparse_50 / hole_cutout`,
and checks that 2D-only batches and the `mlp_3d` ablation still work.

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
The same values are exposed as `train.py` flags: `--point_hidden_size`,
`--oqpf_hidden_dim`, `--oqpf_latent_dim` and `--oqpf_grid_size H,W`.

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
`LazySupervised3DDataset` / `DataCollatorFor3DSupervisedDataset` do exactly that:
a sample with `"point_feat_path"` carries real point tokens, and a plain 2D
sample gets zeroed placeholders plus all-`False` masks (or, if the whole batch is
2D, the keys are omitted and the original path runs unchanged).

---

## Data preparation (ScanQA)

```
point cloud + camera pose
        │  degradation: clean / sparse_50 / hole_cutout
        ▼
project_points_to_grid  ──►  s_P, token_has_point, patch_coords, grid stats
        │  frozen encoder (PointNet or Point-MAE)
        ▼
                 <sample>_<condition>.pt  +  scanqa_*.json
```

### Dummy data (no ScanNet download)

```bash
python scripts/prepare_scanqa_features.py --dummy_mode \
    --output_dir data/scanqa_dummy \
    --dummy_train_samples 10 --dummy_eval_samples 4 \
    --grid_size 24 --point_dim 1152
```

Produces `scanqa_train.json`, `scanqa_eval.json`, `meta.json`, dummy images and
`features/<id>_<condition>.pt` for all three conditions.

### Real ScanQA / ScanNet

```bash
python scripts/prepare_scanqa_features.py \
    --scanqa_json data/scanqa/scanqa_train.json \
    --pc_dir data/scannet/points \
    --image_folder data/scannet/frames \
    --poses_json data/scannet/camera_poses.json \
    --output_dir data/scanqa_qav3d \
    --grid_size 24 --point_dim 1152 --fov 60 \
    --encoder pointnet
```

Assumptions (adapt the loaders in the script if your export differs):

* JSON records: `{"scene_id", "question", "answers" | "answer", "image"}`;
* clouds: `<pc_dir>/<scene_id>.npy` (`[M,3]` / `[M,6]`) or `.npz` with
  `points` / `xyz`;
* poses (optional): `{scene_id: 4x4 world->camera}`. Without poses the cloud is
  treated as camera-frame;
* default intrinsics: 60° pinhole for `img_size`.

Degradation conditions:

| condition | operator |
| --- | --- |
| `clean` | none |
| `sparse_50` | `apply_random_dropout(points, 0.5)` |
| `hole_cutout` | `apply_spatial_hole(points, 0.25)` (image-space blind spot) |

All three operators also accept precomputed grids
(`apply_random_dropout(pt_tokens=..., token_has_point=..., ...)`) if you prefer
to degrade features instead of clouds.

### Feature encoder hook

`--encoder pointnet` uses `oqpf.degradation_3d.LightweightPointNet(out_dim=1152)`
(seeded, frozen). To plug in a frozen Point-MAE, pass
`--encoder my_pkg.pointmae:build_encoder`, where `build_encoder(out_dim=1152)`
returns a callable `(points[N, P, 3], mask[N, P]) -> [N, C]`.

### Bundle format

```python
{
  "pt_tokens":       FloatTensor [N, C],   # C = --point_dim (1152)
  "patch_coords":    LongTensor  [N, 2],   # (row, col) on the token grid
  "token_mask":      BoolTensor  [N],
  "token_has_point": BoolTensor  [N],
  "s_P":             FloatTensor [N, 1],
}
```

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
    --data_path data/scanqa_qav3d/scanqa_train.json \
    --image_folder data/scanqa_qav3d \
    --conv_version qwen2_instruct \
    --is_3d True \
    --point_feat_root data/scanqa_qav3d \
    --point_condition clean \
    --point_grid_size 24,24 \
    --point_feature_dim 1152 \
    --point_hidden_size 1152 \
    --oqpf_hidden_dim 256 \
    --oqpf_latent_dim 128 \
    --oqpf_grid_size 24,24 \
    --bf16 True \
    --model_max_length 2048 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-5 \
    --output_dir ./checkpoints/qav3d-qwen2.5-3b
```

`--is_3d True` routes `make_supervised_data_module` to
`LazySupervised3DDataset` + `DataCollatorFor3DSupervisedDataset`; without it the
stock 2D pipeline is untouched. `--point_condition` selects which degradation
bundle to train on (mix conditions across epochs for robustness training).

Notes:

* **ZeRO-2** (`scripts/zero2.json`) shards gradients and optimizer states across
  GPUs while keeping parameters replicated — enough for a ~5.9M-parameter
  connector on top of a frozen or LoRA-tuned 3B LLM, and cheaper than ZeRO-3.
* With `tune_type_llm full`, switch to `scripts/zero3.json` and the upstream
  `finetune_qwen2.sh` recipe.
* The auxiliary loss is attached inside `forward`; no trainer subclass is needed.
  Per-term losses are logged in `model.last_oqpf_losses` for tensorboard/W&B.

---

## Robustness evaluation

```bash
python scripts/eval_scanqa_robustness.py \
    --model_path ./checkpoints/qav3d-qwen2.5-3b \
    --data_path data/scanqa_qav3d/scanqa_eval.json \
    --point_feat_root data/scanqa_qav3d \
    --image_folder data/scanqa_qav3d \
    --point_grid_size 24,24 --point_feature_dim 1152 \
    --conditions clean sparse_50 hole_cutout \
    --max_new_tokens 32 \
    --output_md eval_results.md
```

The script generates answers per condition and writes:

```markdown
| Condition | N | EM@1 | BLEU-4 | w_P_mean |
| --- | ---: | ---: | ---: | ---: |
| clean | 500 | 0.412 | 0.38 | 0.91 |
| sparse_50 | 500 | 0.388 | 0.35 | 0.93 |
| hole_cutout | 500 | 0.365 | 0.32 | 0.84 |
```

* `EM@1`: exact match against any reference answer (normalized);
* `BLEU-4`: corpus BLEU-4 with brevity penalty;
* `w_P_mean`: mean point-fusion weight. For `oqpf_gpoe` it is the per-token
  precision share `T_P_eff / (T_I + T_P_eff)` read from
  `connector.last_aux_out`; for `mlp_3d` it falls back to the fraction of tokens
  carrying a point.

### Ablation: plain MLP concat

The `mlp_3d` connector consumes the exact same 3D arguments and exposes the same
`_connector` attribute, so the same data/collator and scripts work unchanged:

```bash
    --connector_type mlp_3d --mlp3d_hidden_dim 256
```

It has no quality model, so its loss is pure cross-entropy (`last_oqpf_losses`
stays empty) — a clean “MLP concat vs. quality-aware gPoE” comparison.

---

## Inference acceleration: dynamic token pruning

After OQPF fusion the model caches a scene-level uncertainty summary in
`model.last_uncertainty_stats`:

| key | meaning |
| --- | --- |
| `w_P_mean` | mean point-modality precision share `T_P_eff / (T_I + T_P_eff)` |
| `sigma_total_mean` | mean posterior total variance `trace(1/(T_I + T_P_eff))` |

The inference-only flag `prune_background_tokens=True` drops image tokens whose
grid cell has **no own 3D point** (`token_has_point ∩ token_mask`, falling back
to the connector's 1-ring `has_point` when own-point flags are absent) from the
LLM sequence, shrinking the 576-token multimodal budget to the actual
foreground (typically ~120–300 tokens). It is honoured only when
`not model.training` and the connector exposes a token grid; a sample with no
foreground keeps every token, and label alignment is preserved automatically
(the IGNORE block is sized from the pruned feature count).

```python
model.eval()
out = model(                      # or model.generate(...)
    input_ids=ids, images=imgs,
    pt_tokens=pt, patch_coords=coords,
    token_mask=mask, token_has_point=has_point,
    prune_background_tokens=True,
)
print(model.last_prune_stats)     # {"image_tokens_before": 576, "image_tokens_after": 214}
```

`generate` now also forwards the optional 3D tensors, so the same pruning (and
real 3D fusion) applies to answer generation.

---

## UG-GRPO post-training (`scripts/train_grpo.py`)

Uncertainty-Guided GRPO adapts an SFT checkpoint with **PEFT LoRA**, sampling
`num_generations=4` answers per prompt and ranking them *within the group* (no
critic model, single-4090 friendly).

* **Explicit uncertainty prompting.** Before sampling, `w_P_mean` is injected
  into the prompt:
  * `w_P_mean >= 0.50` → `[Sensor: 3D reliable]`
  * `w_P_mean < 0.50` → `[Sensor: 3D degraded (w_P=0.34), rely on 2D visual cues and avoid guessing]`
* **Verifiable rewards** (importable, unit-tested):
  * `uncertainty_calibrated_accuracy_reward`: reliable (`w_P>=0.45`) correct `+1.0`;
    degraded (`w_P<0.45`) correct `+1.5` (double); degraded wrong `-1.0`.
  * `honest_abstention_reward`: `+0.8` when `sigma_total_mean > threshold` and the
    answer uses a cautious phrase (`"uncertain"`, `"limited visual"`,
    `"cannot determine"`, …).
  * `token_f1_and_concise_reward`: token-level F1 plus `+0.2` when `<= 15` words.

```bash
pip install -r requirements_ext.txt          # peft (already core); trl/vllm optional
python scripts/train_grpo.py \
    --model_path checkpoints/qav3d-qwen2.5-3b-sft \
    --data_path data/scanqa_qav3d/scanqa_train.json \
    --image_folder data/scanqa_qav3d --point_feat_root data/scanqa_qav3d \
    --point_condition sparse_50 --num_generations 4 --max_steps 200 \
    --lora_r 8 --lora_alpha 16 --lr 1e-4 \
    --output_dir checkpoints/qav3d-qwen2.5-3b-uggrpo
```

> **TRL compatibility.** The repo pins `transformers==4.40.1`, while modern
> `trl` (>=0.9) wants `transformers>=4.45`. `trl` is therefore *optional*:
> `--backend trl` raises a clear error when it is unavailable/incompatible, and
> the default `--backend self` runs an equivalent self-contained GRPO loop that
> is the validated path. `trl_reward_functions()` exports the three rewards for a
> future `GRPOTrainer` integration.

---

## Serving benchmark & paper tables (`scripts/benchmark_serving.py`)

```bash
python scripts/benchmark_serving.py \
    --model_path checkpoints/qav3d-qwen2.5-3b-sft \
    --baseline_model_path checkpoints/qav3d-qwen2.5-3b-mlp3d \
    --grpo_model_path checkpoints/qav3d-qwen2.5-3b-uggrpo \
    --data_path data/scanqa_qav3d/scanqa_eval.json \
    --image_folder data/scanqa_qav3d --point_feat_root data/scanqa_qav3d \
    --batch_sizes 1 4 8 --num_trials 20 --max_new_tokens 32 \
    --output_md benchmark_serving.md
```

It emits two Markdown tables:

* **Table 1** — `MLP-3D (SFT)` vs `OQPF-gPoE (SFT)` vs `OQPF-gPoE (SFT + UG-GRPO)`
  across `clean / sparse_50 / hole_cutout`, with `EM@1`, `BLEU-4`, `w_P_mean` and
  a **Hallucination Rate** (confident wrong answers; abstentions excluded).
* **Table 2** — `HF Native (fixed 576)` vs `Dynamic Token Pruning` vs
  `vLLM Engine` at `BS=1/4/8`, with TTFT (ms), P50/P99 E2E latency (ms),
  throughput (tok/s), peak VRAM (GB) and KV-cache (GB).

Honesty guarantees: on CPU/no-CUDA, peak VRAM is `N/A (CPU)` and the KV-cache
column is an analytical estimate marked `(est.)`. If `vllm` is missing — or
installable but unable to serve this custom multimodal model — the row is
explicitly labelled as a PyTorch fallback, never as a vLLM measurement.

---

## Local smoke tests

```bash
# core: connector forward/backward, aux-loss exactness, 2D backward compat
python scripts/test_vlm_e2e_smoke.py

# full loop: dummy ScanQA -> LLaVATrainer -> robustness eval
python scripts/test_train_eval_smoke.py

# new: reward rules, dynamic pruning, LoRA GRPO update, both tables (CPU)
python scripts/test_grpo_serving_smoke.py
```

`test_grpo_serving_smoke.py` uses the offline tiny fixture, runs a real LoRA
policy-gradient step (group-relative advantages + backward), checks that
`prune_background_tokens=True` shrinks the multimodal sequence in both `forward`
and `generate`, and renders Table 1 + Table 2 end-to-end. No downloads, no GPU.

---

## Status and limitations

* Connector, 3D forward hook, degradation operators, grid alignment, 3D
  dataset/collator, offline preparation and robustness evaluation are
  implemented and smoke-tested end to end (CPU, synthetic data).
* Scene-level uncertainty stats (`last_uncertainty_stats`), inference-time
  `prune_background_tokens`, UG-GRPO (LoRA + group-relative advantages), the
  three uncertainty rewards and the serving benchmark are implemented and
  covered by `scripts/test_grpo_serving_smoke.py` on CPU.
* The real-data loader is deliberately thin: it expects ScanQA JSON plus
  per-scene `.npy/.npz` clouds and optional poses. Adapt
  `prepare_scanqa_features.py` if your ScanNet export differs.
* No benchmark numbers are reported yet; the tables above are the expected
  format, not measured results.
* Not yet validated on real hardware/data: GRPO convergence on ScanQA, a real
  vLLM engine serving this custom architecture, and actual GPU VRAM readings.
  Those require a CUDA GPU (and WSL2/Linux for vLLM) plus the real checkpoints.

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
