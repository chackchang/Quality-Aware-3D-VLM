# Quality-Aware 3D-VLM: OCR Region-Level Bidirectional Retrieval with Dual-Quality Precision Gating

A multimodal LLM for OCR-heavy scene understanding that keeps visual and OCR
streams quality-aware end to end. Built on
[TinyLLaVA Factory](https://github.com/TinyLLaVA/TinyLLaVA_Factory), targeting
**Qwen2.5-3B** as the language backbone.

The connector appends ``M`` quality-gated OCR tokens after the ``576`` CLIP
patch tokens (``576 + M`` sequence), with decoupled text reliability and local
visual reliability.

![Quality-Aware VLM architecture](assets/architecture.webp)

*Figure 1 — OCR region-level bidirectional retrieval + dual-quality precision gating (TinyLLaVA backbone, Qwen2.5-3B).*

---

## Overview

* **Global visual stream** — frozen CLIP ViT outputs ``F_rgb [B, 576, 768]``.
* **OCR region text stream** — ``M`` OCR boxes with frozen MiniLM embeddings
  ``E_ocr [B, M, 384]``, normalized CLIP-canvas boxes ``b_j [B, M, 4]``,
  PaddleOCR confidence ``q_j [B, M, 1]`` and local visual-clarity stats
  ``v_j^stat [B, M, 2]`` (effective pixel height + Laplacian variance).
* **Dual-quality decoupling**:
  * ``w_ocr_j`` is predicted **only** from pure text-side OCR features
    ``[E_ocr_j; b_j; q_j]``; no visual patch feature or visual statistic enters
    this head. It is supervised offline by ``s_ocr = 1 - CER`` with masked
    SmoothL1 loss ``L_quality``.
  * ``w_vis_j`` is predicted from the visual clarity stats and region-pooled
    CLIP features; it is supervised by the self-supervised visual target
    ``s_vis`` (mean of normalized effective height and normalized Laplacian
    statistic) with masked MSE loss ``L_vis_quality``.
* **Gradient isolation**: ``w_ocr`` is detached in Step 1 (key bias), Step 2
  (``beta``) and Step 3 (master gate); ``w_vis`` is detached in ``beta``. The
  quality heads are trained only by their quality losses, never hijacked by the
  LM cross-entropy.

---

## Architecture

```
             RGB image                              OCR boxes + text + conf
                 │                                           │
        frozen CLIP ViT                        frozen MiniLM + geometry stats
      F_rgb [B, 576, 768]                  E_ocr [B,M,384], b_j, q_j, v_j^stat
                 │                                           │
                 │                    ┌──────────────────────┴───────────────┐
                 │                    ▼                                      ▼
                 │        w_ocr = sigmoid(MLP([E;b;q]))         w_vis = sigmoid(MLP([v;pool(F)]))
                 │                    │                                      │
                 │      Step 1: OCR self-attention                             │
                 │        layout bias + gamma * log(w_ocr_k + eps)             │
                 │                    │ H_1 [B,M,d]                          │
                 │                    ▼                                      │
                 └──────► Step 2: cross-attention to 576 CLIP patches ◄──────┘
                             spatial Gaussian bias
                             beta_j = tanh(alpha) * sg(w_vis) / (sg(w_vis)+sg(w_ocr)+eps)
                             H_2 = H_1 + beta_j * CrossAttn(H_1, F_rgb)
                                       │
                            Step 3: master gate + LLM alignment
                             Z_j = Proj(H_2_j)                         [B,M,2048]
                             Z̃_j = sg(w_ocr_j) * Z_j + (1 - sg(w_ocr_j)) * e_unreliable
                                       │
                 RGB projection: V_rgb = Proj_rgb(F_rgb)            [B,576,2048]
                                       │
                       concat [V_rgb, Z̃] ──► [B, 576+M, 2048] ──► Qwen2.5-3B
```

### Step-by-step details

1. **Step 1 — intra-modal quality-guided OCR self-attention.** Tokens are
   ``Linear([E_ocr; b; q])``. Attention logits add a 2D relative layout bias
   (center offsets, log size ratios, IoU) and a key-side quality log bias
   ``softplus(gamma_h) * log(w_ocr_k + eps)``: blurry queries can be completed
   by clear boxes, while garbage boxes are suppressed for every query.
2. **Step 2 — cross-modal relative precision tradeoff.** ``H_1`` cross-attends
   to the 576 CLIP patches with a 2D spatial Gaussian distance bias. The
   residual update is zero-initialized (``alpha = 0``) and scaled by
   ``beta_j = tanh(alpha) * w_vis_j^sg / (w_vis_j^sg + w_ocr_j^sg + eps)``:
   when OCR is reliable and vision is blurry, visual retrieval is down-weighted;
   when OCR is unreliable but local visual detail is clear, visual retrieval
   compensates. ``F_rgb`` is untouched; no 24x24 grid remapping, VAE or gPoE.
3. **Step 3 — master quality gate.** ``Z̃_j`` interpolates between the aligned
   OCR representation and a learnable low-confidence placeholder
   ``e_unreliable`` using the detached OCR reliability.

Defaults (Qwen2.5-3B): ``d = 256``, ``num_heads = 4``, CLIP grid ``24×24 = 576``
tokens, MiniLM dim ``384``, visual stat dim ``2``, LLM hidden ``2048``.

### Auxiliary objective

When OCR quality targets are supplied, ``model.forward`` adds:

```
L = L_CE + L_quality + L_vis_quality
```

| term | definition | mask |
| --- | --- | --- |
| `L_quality` | masked SmoothL1 between ``w_ocr`` and ``s_ocr = 1 - CER`` | valid OCR boxes with CER ground truth |
| `L_vis_quality` | masked MSE between ``w_vis`` and self-supervised ``s_vis`` | valid OCR boxes |

Without ``ocr_quality_target`` / ``ocr_vis_target`` the model returns the plain
VLM cross-entropy loss. Per-term values are stored in
``model.last_ocr_losses`` (keys ``quality``, ``vis_quality``, ``total``).

### Scene-level statistics and dynamic pruning

After every OCR-aware forward the model caches plain floats in
``model.last_uncertainty_stats``:

| key | meaning |
| --- | --- |
| `w_ocr_mean` | masked mean of ``w_ocr`` over valid OCR boxes (``0.0`` if ``M=0``) |
| `w_vis_mean` | masked mean of ``w_vis`` over valid OCR boxes (``0.0`` if ``M=0``) |
| `uncertainty_mean` | ``1.0 - min(w_ocr_mean, w_vis_mean)`` (``1.0`` if ``M=0``) |

The inference-only flag ``prune_ocr_tokens=True`` (also passed through
``model.generate``) **always keeps all 576 RGB tokens** and drops OCR tokens
with ``w_ocr < ocr_prune_threshold`` (default ``0.3``). All OCR tokens may be
pruned, leaving the 576 visual tokens. ``model.last_prune_stats`` reports
``{"image_tokens_before": 576+M_valid, "image_tokens_after": 576+M_kept}``.
Training never prunes.

---

## Repository layout

```
oqpf/
├── ocr_context.py                       # OCRContextGatedModule (dual quality + retrieval)
├── ocr_features.py                      # box/canvas geometry, Laplacian stats, conditions
└── __init__.py

tinyllava/model/connector/ocr_projector.py   # OCRContextConnector ("ocr_context")
tinyllava/model/connector/mlp_ocr.py         # MLPORCConnector ("mlp_ocr" ablation)
tinyllava/model/modeling_tinyllava.py        # OCR inputs, aux loss, stats, OCR pruning
tinyllava/data/dataset_ocr.py                # LazySupervisedOCRDDataset + OCR collator
scripts/prepare_ocr_features.py              # offline OCR -> .pt feature bundles
scripts/eval_scanqa_robustness.py            # EM@1 / BLEU-4 / w_ocr_mean per condition
scripts/train_grpo.py                        # UG-GRPO post-training (LoRA, rewards)
scripts/benchmark_serving.py                 # Table 1 + Table 2 (infra + robustness)
scripts/test_vlm_e2e_smoke.py                # connector forward/backward smoke test
scripts/test_train_eval_smoke.py             # data -> Trainer -> eval closed loop
scripts/test_grpo_serving_smoke.py           # rewards + pruning + LoRA + tables smoke
scripts/test_ocr_context_unit.py             # 4 self-review unit tests
requirements_ext.txt                         # optional trl / vllm extras
scripts/zero2.json                           # DeepSpeed ZeRO-2 config
```

Legacy 3D / gPoE connector names (``oqpf_gpoe``, ``mlp_3d``) were removed;
constructing a model with them raises an explicit incompatibility error.

---

## Quick start

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -e .
python scripts/test_ocr_context_unit.py
python scripts/test_vlm_e2e_smoke.py
```

> **Environment note.** Use **Python 3.10**. On Python 3.11+ importing
> `tinyllava.data.template` fails with
> `ValueError: mutable default <class 'StringFormatter'> ... use default_factory`
> (upstream TinyLLaVA limitation).

The full pipeline (dummy OCR data -> `LLaVATrainer` -> robustness eval) is
covered by:

```bash
python scripts/test_train_eval_smoke.py
python scripts/test_grpo_serving_smoke.py
```

All tests are CPU-only and offline (no Hub downloads; optional dependencies are
stubbed when missing).

---

## Model configuration

```json
{
  "connector_type": "ocr_context",
  "vision_hidden_size": 768,
  "hidden_size": 2048,
  "ocr_embed_dim": 384,
  "ocr_vis_stat_dim": 2,
  "ocr_hidden_dim": 256,
  "ocr_num_heads": 4,
  "ocr_grid_size": [24, 24],
  "ocr_prune_threshold": 0.3
}
```

The connector registers itself as ``ocr_context`` when
``tinyllava.model.connector`` is imported (``mlp_ocr`` is the MLP-concat
baseline). The same values are exposed as model flags: ``--ocr_embed_dim``,
``--ocr_vis_stat_dim``, ``--ocr_hidden_dim``, ``--ocr_num_heads``,
``--ocr_grid_size H,W`` and ``--ocr_prune_threshold``.

### Data contract

`TinyLlavaForConditionalGeneration.forward` / `generate` accept these optional
OCR arguments in addition to standard ``images`` / ``image_sizes``:

| argument | shape | dtype | meaning |
| --- | --- | --- | --- |
| `ocr_embeds` | `[B, M, 384]` | float | frozen MiniLM OCR text embeddings |
| `ocr_boxes` | `[B, M, 4]` | float | normalized `xyxy` boxes on the CLIP canvas |
| `ocr_conf` | `[B, M, 1]` | float | PaddleOCR confidence `q_j` |
| `ocr_vis_stats` | `[B, M, 2]` | float | `[h_norm, lap_norm]` visual clarity stats |
| `ocr_mask` | `[B, M]` | bool | valid OCR boxes (padding is `False`) |
| `ocr_quality_target` | `[B, M, 1]` | float | `s_ocr = 1 - CER` (training only) |
| `ocr_quality_mask` | `[B, M]` | bool | box has CER ground truth |
| `ocr_vis_target` | `[B, M, 1]` | float | self-supervised `s_vis` |

`LazySupervisedOCRDDataset` / `DataCollatorForOCRSVDDataset` pad variable ``M``
to the batch maximum ``M_max`` (including ``M_max == 0``). A sample without
`"ocr_feat_path"` gets empty ``M=0`` tensors and keeps the plain 2D/RGB path.

---

## Data preparation (ScanQA-style OCR)

```
image + OCR boxes/text/confidence/GT text
        │  parse geometry on the CLIP canvas (resize+center-crop or pad)
        ▼
frozen MiniLM → E_ocr;  local Laplacian + effective height → v_j^stat, s_vis
CER vs ground truth → s_ocr = 1 - CER
        │  conditions: clean / ocr_drop_50 / ocr_corrupt_50 / empty
        ▼
              <sample>_<condition>.pt + scanqa_*.json
```

### Dummy data (offline fixture)

```bash
python scripts/prepare_ocr_features.py --dummy_mode \
    --output_dir data/scanqa_ocr_dummy \
    --dummy_train_samples 10 --dummy_eval_samples 4 \
    --dummy_image_size 32 --img_size 32 --ocr_embed_dim 384
```

Dummy samples follow the ``M`` pattern ``(3, 0, 2, 1)`` (includes ``M=0``) and
produce all four conditions.

### Real data

```bash
python scripts/prepare_ocr_features.py \
    --scanqa_json data/scanqa/scanqa_train.json \
    --image_folder data/scannet/frames \
    --output_dir data/scanqa_ocr \
    --img_size 336 --image_aspect_ratio square \
    --ocr_embed_model sentence-transformers/all-MiniLM-L6-v2 \
    --ocr_embed_dim 384
```

Expected JSON records::

```json
{
  "question": "...",
  "answers": ["..."],
  "image": "frames/0.jpg",
  "ocr": [
    {"text": "chair", "box": [x1, y1, x2, y2], "confidence": 0.93, "gt_text": "chair"}
  ]
}
```

``box`` is in original-image pixels. ``gt_text`` is optional (boxes without
ground truth get ``ocr_quality_mask=False`` and are excluded from
``L_quality``). A sidecar ``--ocr_json`` keyed by image/id/scene is also
supported. ``image_aspect_ratio='anyres'`` raises ``NotImplementedError``
because the OCR module assumes a single CLIP patch grid.

Degradation conditions:

| condition | meaning |
| --- | --- |
| `clean` | all OCR boxes |
| `ocr_drop_50` | randomly drop ~50% of boxes (changes `M`) |
| `ocr_corrupt_50` | corrupt ~50% of boxes' embeddings/confidence/CER targets |
| `empty` | no OCR boxes (`M=0`) |

### Bundle format

```python
{
  "ocr_embeds":         FloatTensor [M, 384],
  "ocr_boxes_px":       FloatTensor [M, 4],    # original pixel xyxy
  "ocr_img_size":       LongTensor  [2],       # (H, W)
  "ocr_conf":           FloatTensor [M, 1],
  "ocr_vis_stats":      FloatTensor [M, 2],
  "ocr_quality_target": FloatTensor [M, 1],
  "ocr_quality_mask":   BoolTensor  [M],
  "ocr_vis_target":     FloatTensor [M, 1],
  "ocr_transform_meta": dict,                  # aspect_ratio, canvas_h, canvas_w
}
```

Boxes are transformed to the CLIP canvas at dataset load time using the same
image processor/aspect-ratio as the image preprocessing; the pack's
``ocr_transform_meta`` is validated against the active processor.

---

## Training: Qwen2.5-3B + DeepSpeed ZeRO-2

```bash
deepspeed --include localhost:0,1,2,3,4,5,6,7 --master_port 29500 \
    tinyllava/train/train.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path Qwen/Qwen2.5-3B-Instruct \
    --vision_tower openai/clip-vit-large-patch14-336 \
    --connector_type ocr_context \
    --training_recipe common \
    --tune_type_llm frozen \
    --tune_type_vision_tower frozen \
    --tune_type_connector full \
    --data_path data/scanqa_ocr/scanqa_train.json \
    --image_folder data/scanqa_ocr \
    --conv_version qwen2_instruct \
    --is_ocr True \
    --ocr_feat_root data/scanqa_ocr \
    --ocr_condition clean \
    --ocr_embed_dim 384 --ocr_vis_stat_dim 2 \
    --ocr_hidden_dim 256 --ocr_num_heads 4 --ocr_grid_size 24,24 \
    --bf16 True \
    --model_max_length 2048 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-5 \
    --output_dir ./checkpoints/qav3d-qwen2.5-3b
```

Stage 1 freezes CLIP and the Qwen backbone and trains the connector (which
contains the OCR context module, dual quality heads, retrieval and gating).
``--is_ocr True`` routes ``make_supervised_data_module`` to
`LazySupervisedOCRDDataset` + `DataCollatorForOCRSVDDataset`; without it the
stock 2D pipeline is untouched. Labels for all visual and OCR prefix positions
are ``-100``; ``attention_mask`` only masks padded/invalid OCR slots.

---

## Robustness evaluation

```bash
python scripts/eval_scanqa_robustness.py \
    --model_path ./checkpoints/qav3d-qwen2.5-3b \
    --data_path data/scanqa_ocr/scanqa_eval.json \
    --ocr_feat_root data/scanqa_ocr \
    --image_folder data/scanqa_ocr \
    --conditions clean ocr_drop_50 ocr_corrupt_50 empty \
    --max_new_tokens 32 \
    --output_md eval_results.md
```

Output:

```markdown
| Condition | N | EM@1 | BLEU-4 | w_ocr_mean |
| --- | ---: | ---: | ---: | ---: |
| clean | 500 | 0.412 | 0.38 | 0.91 |
| ocr_drop_50 | 500 | 0.388 | 0.35 | 0.86 |
| ocr_corrupt_50 | 500 | 0.365 | 0.32 | 0.42 |
| empty | 500 | 0.350 | 0.31 | 0.0000 |
```

* `EM@1` — exact match against any reference answer (normalized);
* `BLEU-4` — corpus BLEU-4 with brevity penalty;
* `w_ocr_mean` — masked mean of ``w_ocr`` over valid OCR boxes (``0.0`` for
  ``M=0``); for ``mlp_ocr`` the raw PaddleOCR confidence is reported as the
  reference proxy.

### Ablation: plain MLP concat (`mlp_ocr`)

```bash
    --connector_type mlp_ocr
```

It consumes the exact same OCR arguments and exposes the same
``[N+M, llm_dim]`` output shape but has no quality model/retrieval; its loss is
pure cross-entropy and ``last_ocr_losses`` stays empty.

---

## Inference acceleration: dynamic OCR token pruning

```python
model.eval()
out = model(                      # or model.generate(...)
    input_ids=ids, images=imgs,
    ocr_embeds=emb, ocr_boxes=boxes, ocr_conf=conf,
    ocr_vis_stats=stats, ocr_mask=mask,
    prune_ocr_tokens=True,
)
print(model.last_prune_stats)     # {"image_tokens_before": 576+M, "image_tokens_after": 576+M_kept}
```

All 576 RGB tokens are always retained; OCR tokens with ``w_ocr < 0.3`` are
dropped (all OCR tokens may be dropped). Label alignment is preserved
automatically (the ``IGNORE_INDEX`` block is sized from the kept feature count).

---

## UG-GRPO post-training (`scripts/train_grpo.py`)

Uncertainty-Guided GRPO adapts an SFT checkpoint with **PEFT LoRA**, sampling
``num_generations=4`` answers per prompt and ranking them *within the group*.

* **Explicit OCR uncertainty prompting.** Before sampling, ``w_ocr_mean`` is
  injected into the prompt:
  * ``w_ocr_mean >= 0.50`` → ``[OCR: reliable]``
  * ``w_ocr_mean < 0.50`` → ``[OCR: degraded (w_ocr=0.34), rely on 2D visual cues and avoid guessing]``
* **Verifiable rewards**:
  * `uncertainty_calibrated_accuracy_reward`: reliable (``w_ocr_mean >= 0.45``)
    correct ``+1.0``; degraded (``w_ocr_mean < 0.45``) correct ``+1.5``;
    degraded wrong ``-1.0``.
  * `honest_abstention_reward`: ``+0.8`` when
    ``uncertainty_mean = 1 - min(w_ocr_mean, w_vis_mean) > 0.5`` and the answer
    uses a cautious phrase (``"uncertain"``, ``"limited visual"``,
    ``"cannot determine"``, …).
  * `token_f1_and_concise_reward`: token-level F1 plus ``+0.2`` when ``<= 15``
    words.

```bash
pip install -r requirements_ext.txt          # peft (already core); trl/vllm optional
python scripts/train_grpo.py \
    --model_path checkpoints/qav3d-qwen2.5-3b-sft \
    --data_path data/scanqa_ocr/scanqa_train.json \
    --image_folder data/scanqa_ocr --ocr_feat_root data/scanqa_ocr \
    --ocr_condition ocr_drop_50 --num_generations 4 --max_steps 200 \
    --lora_r 8 --lora_alpha 16 --lr 1e-4 \
    --output_dir checkpoints/qav3d-qwen2.5-3b-uggrpo
```

Thresholds are CLI-configurable (``--w_ocr_threshold``,
``--uncertainty_threshold``) and should be recalibrated on real OCR data.

> **TRL compatibility.** The repo pins `transformers==4.40.1`, while modern
> `trl` (>=0.9) wants `transformers>=4.45`. `--backend trl` raises a clear error;
> the default self-contained backend is the validated path.

---

## Serving benchmark & paper tables (`scripts/benchmark_serving.py`)

```bash
python scripts/benchmark_serving.py \
    --model_path checkpoints/qav3d-qwen2.5-3b-sft \
    --baseline_model_path checkpoints/qav3d-qwen2.5-3b-mlp \
    --grpo_model_path checkpoints/qav3d-qwen2.5-3b-uggrpo \
    --data_path data/scanqa_ocr/scanqa_eval.json \
    --image_folder data/scanqa_ocr --ocr_feat_root data/scanqa_ocr \
    --batch_sizes 1 4 8 --num_trials 20 --max_new_tokens 32 \
    --output_md benchmark_serving.md
```

Two Markdown tables:

* **Table 1** — `MLP-OCR (SFT)` vs `OCR-Context (SFT)` vs
  `OCR-Context (SFT + UG-GRPO)` across
  `clean / ocr_drop_50 / ocr_corrupt_50 / empty`, with `EM@1`, `BLEU-4`,
  `w_ocr_mean` and **Hallucination Rate** (confident wrong answers; abstentions
  excluded).
* **Table 2** — `HF Native (576+M)` vs `Dynamic OCR Token Pruning` vs
  `vLLM Engine` at `BS=1/4/8`, with TTFT (ms), P50/P99 E2E latency (ms),
  throughput (tok/s), peak VRAM (GB) and KV-cache (GB).

Honesty guarantees: on CPU/no-CUDA, peak VRAM is `N/A (CPU)` and the KV-cache
column is an analytical estimate marked `(est.)`. If `vllm` is missing — or
unable to serve this custom multimodal model — the row is explicitly labelled as
a PyTorch fallback, never as a vLLM measurement.

---

## Local smoke tests

```bash
# 4 self-review unit tests: leakage/detach, M=0, box alignment, GRPO/pruning
python scripts/test_ocr_context_unit.py

# connector forward/backward, aux-loss exactness, legacy-name errors
python scripts/test_vlm_e2e_smoke.py

# full loop: dummy OCR data -> LLaVATrainer -> robustness eval (incl. M=0)
python scripts/test_train_eval_smoke.py

# reward rules, OCR pruning, LoRA GRPO update, both tables (CPU)
python scripts/test_grpo_serving_smoke.py
```

---

## Status and limitations

* OCR context connector, dual-quality supervision, dataset/collator,
  offline feature preparation, robustness evaluation, dynamic OCR pruning,
  UG-GRPO and the serving benchmark are implemented and smoke-tested on CPU with
  synthetic data.
* No real-data benchmark numbers are reported yet; the tables above illustrate
  the expected format.
* Real-mode OCR preparation requires `sentence-transformers` for the frozen
  MiniLM encoder and an OCR export carrying boxes/text/confidence/GT text; adapt
  `prepare_ocr_features.py` if your export differs.
* Not yet validated on real hardware/data: SFT/GRPO convergence on ScanQA, a
  real vLLM engine serving this custom architecture, and GPU VRAM readings.

---

## Acknowledgements

* Base framework: [TinyLLaVA Factory](https://github.com/TinyLLaVA/TinyLLaVA_Factory)
  (Apache-2.0) — modular small-scale LMM training code.
* Earlier 3D operator research codebase: [OQPF](https://github.com/chackchang/OQPF).

Licensed under Apache-2.0, inherited from TinyLLaVA Factory.
