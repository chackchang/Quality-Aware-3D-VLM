"""Uncertainty-Guided GRPO (UG-GRPO) post-training for the OCR context VLM.

This script implements Group Relative Policy Optimisation (GRPO) on top of an
SFT checkpoint of ``TinyLlavaForConditionalGeneration`` (``ocr_context``
connector). It is designed for a single 24 GB RTX 4090 with a ``Qwen2.5-3B``
backbone:

* **No critic model.** GRPO ranks ``num_generations`` sampled answers *within a
  group* and uses their mean/std to form relative advantages, so memory stays
  the same as SFT + LoRA.
* **LoRA only.** The LLM is adapted with PEFT LoRA; the vision tower and the
  OCR context connector stay frozen. Only the LoRA adapters (``~0.1%`` of
  params) are optimised.
* **Explicit uncertainty prompting.** Before sampling, the OCR quality
  statistic ``w_ocr_mean`` (from ``model.last_uncertainty_stats``) is injected
  into the prompt as an OCR-health tag.
* **Uncertainty-aware verifiable rewards.** Three rule rewards below drive the
  policy. They are plain, importable functions so they can be unit-tested and
  reused by a TRL ``GRPOTrainer`` reward wrapper.

Backends
--------
``--backend self`` (default) runs a small, self-contained GRPO loop built on
this repository's custom multimodal ``forward`` / ``generate``. It is the only
backend validated in the CPU smoke test, because the repo pins
``transformers==4.40.1`` while modern ``trl`` (>=0.9) expects
``transformers>=4.45`` and a standard HF processor.

``--backend trl`` requires a compatible ``trl`` install (see
``requirements_ext.txt``) and raises a clear error otherwise. ``trl``'s
``GRPOTrainer`` cannot pass per-sample images/point tokens through its default
collator, so the self-contained backend is the supported path for this model;
the reward helpers :func:`trl_reward_functions` are provided for a future,
adapter-based integration.

Usage (real checkpoint, single 4090)::

    python scripts/train_grpo.py \
        --model_path checkpoints/qav3d-qwen2.5-3b-sft \
        --data_path data/scanqa_ocr/scanqa_train.json \
        --image_folder data/scanqa_ocr \
        --ocr_feat_root data/scanqa_ocr \
        --ocr_condition ocr_drop_50 \
        --num_generations 4 --max_steps 200 \
        --lora_r 8 --lora_alpha 16 --lr 1e-4 \
        --output_dir checkpoints/qav3d-qwen2.5-3b-uggrpo

The smoke test imports this module with the tiny offline fixture and runs the
reward functions plus a LoRA policy-gradient update without any downloads.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200


def _ensure_optional_deps():
    """Stub optional training deps so ``tinyllava.utils`` imports on CPU/CI.

    ``deepspeed`` (and, if missing, ``peft``) are imported eagerly by
    ``tinyllava.utils.train_utils``. The real packages are used when present;
    otherwise lightweight stubs mirror ``scripts/_tiny_fixture.py``. This lets
    the reward/reward-loop helpers and the offline CLI work without the full
    distributed training stack installed.
    """
    import importlib.machinery
    import types

    def _stub(names):
        for name in names:
            if name in sys.modules:
                continue
            mod = types.ModuleType(name)
            mod.__path__ = []
            mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
            sys.modules[name] = mod
        return sys.modules[names[-1]]

    try:  # pragma: no cover - environment dependent
        import deepspeed  # noqa: F401
    except Exception:
        _stub([
            "deepspeed", "deepspeed.zero", "deepspeed.runtime",
            "deepspeed.runtime.zero",
            "deepspeed.runtime.zero.partition_parameters",
        ])

        class _ZeroParamStatus:
            NOT_AVAILABLE = 0
            AVAILABLE = 1
            INFLIGHT = 2

        sys.modules["deepspeed.runtime.zero.partition_parameters"].ZeroParamStatus = (
            _ZeroParamStatus
        )
        sys.modules["deepspeed"].zero = sys.modules["deepspeed.zero"]
        sys.modules["deepspeed.runtime"].zero = sys.modules["deepspeed.runtime.zero"]

    try:  # pragma: no cover - environment dependent
        import peft  # noqa: F401
    except Exception:
        _stub(["peft", "peft.tuners", "peft.tuners.lora"])

        class _LoraLayer:
            pass

        class _TaskType:
            CAUSAL_LM = "CAUSAL_LM"

        class _LoraConfig:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class _PeftModel:
            pass

        sys.modules["peft.tuners.lora"].LoraLayer = _LoraLayer
        sys.modules["peft"].tuners = sys.modules["peft.tuners"]
        sys.modules["peft"].LoraConfig = _LoraConfig
        sys.modules["peft"].TaskType = _TaskType
        sys.modules["peft"].PeftModel = _PeftModel
        sys.modules["peft"].get_peft_model = lambda model, *a, **k: model
        sys.modules["peft"].prepare_model_for_kbit_training = (
            lambda model, *a, **k: model
        )

# ---------------------------------------------------------------------------
# Reward configuration
# ---------------------------------------------------------------------------

#: ``w_ocr_mean`` threshold that separates reliable vs degraded OCR.
DEGRADED_WOCR_THRESHOLD = 0.45
#: ``w_ocr_mean`` threshold used by the explicit OCR-health prompt tag.
PROMPT_WOCR_THRESHOLD = 0.50
#: Default threshold for the honest-abstention reward.  The scene statistic is
#: ``uncertainty_mean = 1 - min(w_ocr_mean, w_vis_mean)``.
DEFAULT_UNCERTAINTY_THRESHOLD = 0.5

RELIABLE_TAG = "[OCR: reliable]"
DEGRADED_TAG_TMPL = (
    "[OCR: degraded (w_ocr={w_ocr:.2f}), rely on 2D visual cues and avoid guessing]"
)

ABSTENTION_PHRASES = (
    "uncertain",
    "not sure",
    "unsure",
    "cannot determine",
    "can't determine",
    "cannot tell",
    "can't tell",
    "unable to determine",
    "limited visual",
    "insufficient",
    "don't know",
    "do not know",
    "no idea",
    "not enough information",
)

CONCISE_WORD_LIMIT = 15
CONCISE_BONUS = 0.2
ACCURACY_REWARD_NORMAL = 1.0
ACCURACY_REWARD_DEGRADED = 1.5
HALLUCINATION_PENALTY = -1.0
ABSTENTION_REWARD = 0.8

_PUNCT_RE = re.compile(r"[^\w\s]")


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def normalize_text(text) -> str:
    """Lower-case, strip punctuation and collapse whitespace."""
    text = "" if text is None else str(text)
    text = text.lower().strip()
    text = _PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


def _answer_variants(gold_answers) -> List[str]:
    if gold_answers is None:
        return []
    if isinstance(gold_answers, str):
        gold_answers = [gold_answers]
    return [str(a) for a in gold_answers if a is not None and str(a).strip()]


def is_correct(prediction, gold_answers) -> bool:
    """Exact normalized match, or the answer target words are all contained.

    This realises the spec's "精确匹配或包含标准答案目标词" rule.
    """
    pred = normalize_text(prediction)
    if not pred:
        return False
    pred_tokens = set(pred.split())
    for ref in _answer_variants(gold_answers):
        ref_norm = normalize_text(ref)
        if not ref_norm:
            continue
        if pred == ref_norm:
            return True
        ref_tokens = ref_norm.split()
        if ref_tokens and all(t in pred_tokens for t in ref_tokens):
            return True
    return False


def is_abstention(prediction) -> bool:
    """Whether the answer expresses cautious uncertainty instead of guessing."""
    pred = normalize_text(prediction)
    if not pred:
        return False
    return any(normalize_text(p) in pred for p in ABSTENTION_PHRASES)


def _token_f1_single(pred_tokens: List[str], ref_tokens: List[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def token_f1(prediction, gold_answers) -> float:
    """Token-level F1 against the best-matching reference (0.0 – 1.0)."""
    pred_tokens = normalize_text(prediction).split()
    if not pred_tokens:
        return 0.0
    best = 0.0
    for ref in _answer_variants(gold_answers):
        ref_tokens = normalize_text(ref).split()
        best = max(best, _token_f1_single(pred_tokens, ref_tokens))
    return best


# ---------------------------------------------------------------------------
# The three uncertainty-aware verifiable rewards (task 2)
# ---------------------------------------------------------------------------

def uncertainty_calibrated_accuracy_reward(
    prediction,
    gold_answers,
    w_ocr_mean: float,
    w_ocr_threshold: float = DEGRADED_WOCR_THRESHOLD,
) -> float:
    """Visual-reliance calibrated accuracy reward.

    * reliable OCR (``w_ocr_mean >= threshold``): correct -> ``+1.0``, else ``0.0``
    * degraded OCR (``w_ocr_mean <  threshold``): correct -> ``+1.5`` (double),
      wrong -> ``-1.0`` (hallucination penalty).
    """
    correct = is_correct(prediction, gold_answers)
    degraded = float(w_ocr_mean) < float(w_ocr_threshold)
    if correct:
        return ACCURACY_REWARD_DEGRADED if degraded else ACCURACY_REWARD_NORMAL
    return HALLUCINATION_PENALTY if degraded else 0.0


def honest_abstention_reward(
    prediction,
    uncertainty_mean: float,
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
) -> float:
    """Safety reward for abstaining under extreme degradation.

    When ``uncertainty_mean = 1 - min(w_ocr_mean, w_vis_mean)`` exceeds
    ``uncertainty_threshold`` and the model answers with a cautious uncertainty
    phrase instead of fabricating an answer, return ``+0.8``; otherwise ``0.0``.
    """
    if float(uncertainty_mean) > float(uncertainty_threshold) and is_abstention(prediction):
        return ABSTENTION_REWARD
    return 0.0


def token_f1_and_concise_reward(
    prediction,
    gold_answers,
    max_words: int = CONCISE_WORD_LIMIT,
    concise_bonus: float = CONCISE_BONUS,
) -> float:
    """Token-level F1 (0–1) plus ``+0.2`` when the answer is ``<= max_words``."""
    f1 = token_f1(prediction, gold_answers)
    n_words = len(normalize_text(prediction).split())
    bonus = concise_bonus if (0 < n_words <= max_words) else 0.0
    return f1 + bonus


def compute_rewards(
    prediction,
    gold_answers,
    w_ocr_mean: float,
    uncertainty_mean: float,
    *,
    w_ocr_threshold: float = DEGRADED_WOCR_THRESHOLD,
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
) -> Dict[str, float]:
    """Evaluate all three rewards and their sum for one completion."""
    acc = uncertainty_calibrated_accuracy_reward(
        prediction, gold_answers, w_ocr_mean, w_ocr_threshold
    )
    abst = honest_abstention_reward(prediction, uncertainty_mean, uncertainty_threshold)
    f1 = token_f1_and_concise_reward(prediction, gold_answers)
    return {
        "accuracy": acc,
        "abstention": abst,
        "f1_concise": f1,
        "total": acc + abst + f1,
        "correct": float(is_correct(prediction, gold_answers)),
        "abstained": float(is_abstention(prediction)),
        "f1": float(token_f1(prediction, gold_answers)),
    }


# ---------------------------------------------------------------------------
# Explicit uncertainty prompting
# ---------------------------------------------------------------------------

def sensor_health_tag(w_ocr_mean: Optional[float],
                      threshold: float = PROMPT_WOCR_THRESHOLD) -> str:
    """Return the OCR-health tag injected into the prompt, or ``""``."""
    if w_ocr_mean is None:
        return ""
    w = float(w_ocr_mean)
    if w >= float(threshold):
        return RELIABLE_TAG
    return DEGRADED_TAG_TMPL.format(w_ocr=w)


def inject_uncertainty_prompt(question: str,
                              w_ocr_mean: Optional[float],
                              threshold: float = PROMPT_WOCR_THRESHOLD) -> str:
    """Prepend the OCR-health tag to a (possibly ``<image>``-prefixed) prompt."""
    tag = sensor_health_tag(w_ocr_mean, threshold)
    if not tag:
        return question
    return f"{tag}\n{question}"


# ---------------------------------------------------------------------------
# GRPO maths
# ---------------------------------------------------------------------------

def group_relative_advantages(rewards: Sequence[float], eps: float = 1e-6) -> torch.Tensor:
    """Normalise a group of scalar rewards to zero mean / unit std."""
    r = torch.as_tensor(list(rewards), dtype=torch.float32)
    if r.numel() <= 1:
        return torch.zeros_like(r)
    std = r.std(unbiased=False)
    if float(std) < eps:
        return torch.zeros_like(r)
    return (r - r.mean()) / (std + eps)


def grpo_policy_gradient_loss(
    sequence_logprobs: torch.Tensor,
    advantages: torch.Tensor,
) -> torch.Tensor:
    """REINFORCE with group-relative advantages: ``-E[A * logp]``."""
    adv = advantages.detach().to(
        device=sequence_logprobs.device, dtype=sequence_logprobs.dtype
    )
    return -(adv * sequence_logprobs).mean()


# ---------------------------------------------------------------------------
# Model helpers (lazy heavy imports so the module is importable offline)
# ---------------------------------------------------------------------------

def attach_lora(
    model,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
    target_modules: Sequence[str] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ),
):
    """Wrap ``model.language_model`` with PEFT LoRA and freeze the rest."""
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "UG-GRPO needs `peft` for LoRA (pip install peft==0.10.0)."
        ) from exc

    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=list(target_modules),
        task_type=TaskType.CAUSAL_LM,
    )
    model.language_model = get_peft_model(model.language_model, cfg)
    if hasattr(model, "vision_tower"):
        for p in model.vision_tower.parameters():
            p.requires_grad_(False)
    if hasattr(model, "connector"):
        for p in model.connector.parameters():
            p.requires_grad_(False)
    model.language_model.eval()
    return model


def has_lora_params(model) -> bool:
    try:
        return any("lora" in n.lower() for n, _ in model.language_model.named_parameters())
    except Exception:
        return False


def trainable_parameters(model) -> List[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


# ---------------------------------------------------------------------------
# Emotion-free multimodal scoring: sequence log-prob of generated answers
# ---------------------------------------------------------------------------

OCR_SAMPLE_KEYS = (
    "images",
    "ocr_embeds",
    "ocr_boxes",
    "ocr_conf",
    "ocr_vis_stats",
    "ocr_mask",
)
OCR_MODEL_ARGS = ("ocr_embeds", "ocr_boxes", "ocr_conf", "ocr_vis_stats", "ocr_mask")


def _sample_to_batch(sample: Dict) -> Dict[str, torch.Tensor]:
    """Extract the optional image/OCR tensors from a sample dict."""
    out = {}
    for key in OCR_SAMPLE_KEYS:
        if sample.get(key) is not None:
            out[key] = sample[key]
    return out


@torch.no_grad()
def compute_scene_uncertainty(model, sample: Dict) -> Dict[str, float]:
    """Run the OCR-aware fusion once and return ``last_uncertainty_stats``."""
    batch = _sample_to_batch(sample)
    if "images" not in batch:
        raise ValueError("sample needs `images` to compute scene uncertainty")
    model.encode_images(
        batch["images"],
        **{k: batch.get(k) for k in OCR_MODEL_ARGS},
    )
    return dict(getattr(model, "last_uncertainty_stats", {}) or {})


def _disable_adapter_context(model):
    """Return a context manager that temporarily disables LoRA adapters."""
    lm = getattr(model, "language_model", model)
    disable = getattr(lm, "disable_adapter", None)
    if disable is None:
        disable = getattr(model, "disable_adapter", None)
    if disable is None:
        return contextlib.nullcontext()
    return disable()


def _prepare_scoring_inputs(
    model,
    sample: Dict,
    full_input_ids: torch.Tensor,
    prompt_len: int,
):
    batch = _sample_to_batch(sample)
    labels = full_input_ids.clone()
    labels[:, :prompt_len] = IGNORE_INDEX
    attention_mask = torch.ones_like(full_input_ids)

    # The embedding stack is an input to the policy; no gradient is needed
    # through the frozen connector / vision tower.
    with torch.no_grad():
        _, _, attn, _, inputs_embeds, new_labels = model.prepare_inputs_labels_for_multimodal(
            full_input_ids,
            None,
            attention_mask,
            None,
            labels,
            batch.get("images"),
            **{k: batch.get(k) for k in OCR_MODEL_ARGS},
        )
    if inputs_embeds is None:
        raise RuntimeError("prepare_inputs_labels_for_multimodal returned no embeds")
    return attn, inputs_embeds, new_labels


def _seq_logp_from_embeds(model, inputs_embeds, attn, new_labels) -> torch.Tensor:
    outputs = model.language_model(
        inputs_embeds=inputs_embeds,
        attention_mask=attn,
        use_cache=False,
    )
    logits = outputs.logits.float()
    shift_logits = logits[:, :-1, :]
    shift_labels = new_labels[:, 1:]
    logp = F.log_softmax(shift_logits, dim=-1)
    mask = shift_labels != IGNORE_INDEX
    safe_labels = shift_labels.clamp_min(0)
    tok_logp = logp.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    seq_logp = (tok_logp * mask).sum(dim=-1)
    return seq_logp


def _sequence_logprobs_impl(
    model,
    sample: Dict,
    full_input_ids: torch.Tensor,
    prompt_len: int,
    *,
    compute_ref: bool = False,
):
    attn, inputs_embeds, new_labels = _prepare_scoring_inputs(
        model, sample, full_input_ids, prompt_len
    )
    ref_logp = None
    if compute_ref:
        # Zero-extra-VRAM KL reference: reuse the same frozen embedding stack and
        # temporarily disable the PEFT LoRA adapter to recover the original SFT
        # policy without loading a second model. Run it *before* the policy
        # forward so the no-grad reference buffers are freed before autograd
        # retains the policy graph.
        with torch.no_grad():
            with _disable_adapter_context(model):
                ref_logp = _seq_logp_from_embeds(
                    model, inputs_embeds, attn, new_labels
                ).detach()
    policy_logp = _seq_logp_from_embeds(model, inputs_embeds, attn, new_labels)
    if not compute_ref:
        return policy_logp
    return policy_logp, ref_logp


def sequence_logprobs(
    model,
    sample: Dict,
    full_input_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Return the summed log-prob of the non-prompt tokens, per sequence.

    The prompt (which contains ``IMAGE_TOKEN_INDEX``) is scored with the same
    multimodal ``prepare_inputs_labels_for_multimodal`` path used at train time,
    so OCR token processing and any pruning match inference.
    """
    return _sequence_logprobs_impl(
        model, sample, full_input_ids, prompt_len, compute_ref=False
    )


def sequence_logprobs_with_reference(
    model,
    sample: Dict,
    full_input_ids: torch.Tensor,
    prompt_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(policy_logp, ref_logp)`` for one generated sequence.

    ``ref_logp`` is evaluated under ``torch.no_grad()`` with the LoRA adapter
    temporarily disabled (zero additional model memory).
    """
    return _sequence_logprobs_impl(
        model, sample, full_input_ids, prompt_len, compute_ref=True
    )


# ---------------------------------------------------------------------------
# Core GRPO update (candidate-driven; used by both sampling and the smoke test)
# ---------------------------------------------------------------------------

def grpo_update_from_candidates(
    model,
    sample: Dict,
    input_ids: torch.Tensor,
    candidates: Sequence[str],
    optimizer: torch.optim.Optimizer,
    w_ocr_mean: float,
    uncertainty_mean: float,
    *,
    w_ocr_threshold: float = DEGRADED_WOCR_THRESHOLD,
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
    max_grad_norm: float = 1.0,
    candidate_ids: Optional[Sequence[torch.Tensor]] = None,
    kl_coef: float = 0.02,
    reward_rows: Optional[Sequence[Dict[str, float]]] = None,
) -> Dict[str, float]:
    """One GRPO policy-gradient step over a fixed group of candidate answers.

    ``candidate_ids`` (optional) supplies the exact sampled token ids for each
    candidate so the log-probability is computed on the real sequence rather
    than a re-tokenized string.

    ``kl_coef > 0`` adds a zero-extra-VRAM KL penalty against the base SFT
    policy, obtained by temporarily disabling the LoRA adapter.
    """
    gold = sample["gold_answers"]
    if reward_rows is None:
        reward_rows = [
            compute_rewards(
                c, gold, w_ocr_mean, uncertainty_mean,
                w_ocr_threshold=w_ocr_threshold,
                uncertainty_threshold=uncertainty_threshold,
            )
            for c in candidates
        ]
    rewards = [r["total"] for r in reward_rows]
    advantages = group_relative_advantages(rewards)

    prompt_len = int(input_ids.shape[1])
    num_candidates = max(1, len(candidates))
    use_kl = kl_coef is not None and float(kl_coef) > 0.0
    logprobs = []
    ref_logprobs = []
    optimizer.zero_grad(set_to_none=True)

    # Backward one candidate at a time so only a single autograd graph (and its
    # full-vocab log-softmax buffer) is alive at once instead of all G graphs.
    for idx, c in enumerate(candidates):
        if candidate_ids is not None:
            gen = candidate_ids[idx].to(input_ids.device).long().view(1, -1)
        else:
            ids = _encode_candidate(model.tokenizer, c)
            gen = torch.tensor(ids, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        if gen.shape[1] == 0:
            gen = torch.full((1, 1), 1, dtype=torch.long, device=input_ids.device)
        full = torch.cat([input_ids, gen], dim=1)
        if use_kl:
            logp, ref_logp = _sequence_logprobs_impl(
                model, sample, full, prompt_len, compute_ref=True
            )
            ref_logprobs.append(ref_logp)
        else:
            logp = _sequence_logprobs_impl(
                model, sample, full, prompt_len, compute_ref=False
            )
        logprobs.append(logp.detach())

        adv_i = advantages[idx].detach().to(device=logp.device, dtype=logp.dtype)
        term = -(adv_i / num_candidates) * logp
        if use_kl:
            ref_i = ref_logp.to(device=logp.device, dtype=logp.dtype)
            term = term + (float(kl_coef) / num_candidates) * (logp - ref_i)
        term.sum().backward()

    logp_cat = torch.cat(logprobs, dim=0)  # [G]
    policy_loss = grpo_policy_gradient_loss(logp_cat, advantages)
    kl_mean = 0.0
    if use_kl and ref_logprobs:
        ref_cat = torch.cat(ref_logprobs, dim=0)  # [G]
        kl_mean = float((logp_cat - ref_cat).mean())
    total_loss = float(policy_loss) + (float(kl_coef) * kl_mean if use_kl else 0.0)

    if max_grad_norm is not None and max_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_(trainable_parameters(model), max_grad_norm)
    optimizer.step()

    return {
        "loss": total_loss,
        "policy_loss": float(policy_loss),
        "kl": kl_mean,
        "mean_reward": float(sum(rewards) / max(1, len(rewards))),
        "reward_std": float(torch.as_tensor(rewards).std(unbiased=False))
        if len(rewards) > 1 else 0.0,
        "advantage_abs_mean": float(advantages.abs().mean()),
        "w_ocr_mean": float(w_ocr_mean),
        "uncertainty_mean": float(uncertainty_mean),
        "rewards": rewards,
    }


def _encode_candidate(tokenizer, text: str) -> List[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not isinstance(ids, list):
        ids = list(ids)
    return [int(i) for i in ids]


@torch.no_grad()
def sample_candidates_with_ids(
    model,
    sample: Dict,
    input_ids: torch.Tensor,
    num_generations: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 0.95,
) -> List[Dict]:
    """Sample ``num_generations`` answers, keeping both text and token ids.

    The token ids are used to score the *actual* sampled sequence, avoiding the
    decode -> re-encode drift that a string round-trip would introduce on a BPE
    tokenizer.
    """
    batch = _sample_to_batch(sample)
    tokenizer = model.tokenizer
    results = []
    for _ in range(num_generations):
        generated = model.generate(
            inputs=input_ids,
            images=batch.get("images"),
            attention_mask=torch.ones_like(input_ids),
            **{k: batch.get(k) for k in OCR_MODEL_ARGS},
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=getattr(tokenizer, "pad_token_id", 0),
            eos_token_id=getattr(tokenizer, "eos_token_id", 1),
        )
        if isinstance(generated, (tuple, list)):
            generated = generated[0]
        row = generated[0] if generated.dim() == 2 else generated
        row = row.detach().long()
        # `generate` with inputs_embeds returns only new tokens; trim defensively
        # if a backend also echoed the prompt.
        if row.numel() > max_new_tokens:
            row = row[-max_new_tokens:]
        results.append({"text": tokenizer.decode(row, skip_special_tokens=True), "ids": row})
    return results


def sample_candidates(
    model,
    sample: Dict,
    input_ids: torch.Tensor,
    num_generations: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 0.95,
) -> List[str]:
    """Sample ``num_generations`` decoded answers for one prompt."""
    return [
        r["text"]
        for r in sample_candidates_with_ids(
            model, sample, input_ids, num_generations, max_new_tokens,
            temperature=temperature, top_p=top_p,
        )
    ]


# ---------------------------------------------------------------------------
# Self-contained GRPO training loop
# ---------------------------------------------------------------------------

def run_self_contained_grpo(
    model,
    samples: Sequence[Dict],
    *,
    num_generations: int = 4,
    max_steps: Optional[int] = None,
    max_new_tokens: int = 16,
    lr: float = 1e-4,
    temperature: float = 1.0,
    top_p: float = 0.95,
    device: str = "cpu",
    template=None,
    candidates: Optional[Sequence[str]] = None,
    w_ocr_threshold: float = DEGRADED_WOCR_THRESHOLD,
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
    kl_coef: float = 0.02,
    max_consecutive_skips: int = 10,
    log_fn: Callable[[str], None] = print,
) -> Dict[str, object]:
    """Run UG-GRPO for ``max_steps`` prompt groups.

    When ``candidates`` is given, those fixed candidate answers are scored
    instead of sampling (deterministic, used by the smoke test).

    Dynamic sampling (DAPO-style): when a sampled group has zero reward
    variance (``reward_std < 1e-6``, i.e. all generations equally good/bad),
    the group yields zero advantage and is skipped in favour of the next
    prompt.  At most ``max_consecutive_skips`` groups are skipped in a row
    before the current group is accepted as a fallback to guard against
    pathological data.
    """
    params = trainable_parameters(model)
    if not params:
        raise RuntimeError("no trainable parameters; call attach_lora() first")
    optimizer = torch.optim.AdamW(params, lr=lr)

    steps = int(max_steps) if max_steps is not None else len(samples)
    history = []
    skipped_total = 0
    cursor = 0
    model.eval()
    for step in range(steps):
        consecutive_skips = 0
        step_skips = 0
        reward_rows = None
        while True:
            sample = samples[cursor % len(samples)]
            cursor += 1
            stats = compute_scene_uncertainty(model, sample)
            if "w_ocr_mean" not in stats:
                raise RuntimeError(
                    "scene uncertainty unavailable: UG-GRPO needs the OCR context "
                    "connector (connector_type='ocr_context') to expose "
                    "w_ocr_mean/w_vis_mean/uncertainty_mean"
                )
            w_ocr_mean = stats["w_ocr_mean"]
            uncertainty_mean = stats.get(
                "uncertainty_mean",
                1.0 - min(w_ocr_mean, stats.get("w_vis_mean", 0.0)),
            )

            prompt = inject_uncertainty_prompt(sample["question"], w_ocr_mean)
            input_ids = build_prompt_ids(model.tokenizer, template, prompt, device)

            if candidates is not None:
                used = list(candidates)
                used_ids = None
                reward_rows = None
                break
            sampled = sample_candidates_with_ids(
                model, sample, input_ids, num_generations,
                max_new_tokens, temperature=temperature, top_p=top_p,
            )
            used = [r["text"] for r in sampled]
            used_ids = [r["ids"] for r in sampled]
            reward_rows = [
                compute_rewards(
                    c, sample["gold_answers"], w_ocr_mean, uncertainty_mean,
                    w_ocr_threshold=w_ocr_threshold,
                    uncertainty_threshold=uncertainty_threshold,
                )
                for c in used
            ]
            rewards = [r["total"] for r in reward_rows]
            reward_std = (
                float(torch.as_tensor(rewards).std(unbiased=False))
                if len(rewards) > 1 else 0.0
            )
            if reward_std >= 1e-6:
                consecutive_skips = 0
                break

            consecutive_skips += 1
            step_skips += 1
            skipped_total += 1
            if consecutive_skips > max_consecutive_skips:
                log_fn(
                    f"[ug-grpo] dynamic-sampling fallback: skipped "
                    f"{consecutive_skips - 1} consecutive zero-advantage groups; "
                    f"accepting current group with reward_std={reward_std:.2e}"
                )
                break
            log_fn(
                f"[ug-grpo] dynamic-sampling skip zero-advantage group "
                f"(reward_std={reward_std:.2e}) sample={sample.get('id', '?')} "
                f"cond={sample.get('ocr_condition', '-')} "
                f"({consecutive_skips}/{max_consecutive_skips})"
            )

        metrics = grpo_update_from_candidates(
            model, sample, input_ids, used, optimizer,
            w_ocr_mean, uncertainty_mean,
            w_ocr_threshold=w_ocr_threshold,
            uncertainty_threshold=uncertainty_threshold,
            candidate_ids=used_ids,
            kl_coef=kl_coef,
            reward_rows=reward_rows,
        )
        metrics["step"] = step
        metrics["prompt"] = prompt
        metrics["skipped_groups"] = step_skips
        metrics["ocr_condition"] = sample.get("ocr_condition")
        history.append(metrics)
        log_fn(
            f"[ug-grpo] step {step + 1}/{steps} "
            f"loss={metrics['loss']:+.4f} kl={metrics['kl']:+.4f} "
            f"mean_reward={metrics['mean_reward']:+.3f} "
            f"w_ocr={w_ocr_mean:.3f} uncertainty={uncertainty_mean:.3f} "
            f"cond={sample.get('ocr_condition', '-')} "
            f"skipped={step_skips}"
        )
    return {
        "history": history,
        "steps": steps,
        "skipped_groups": skipped_total,
    }


def build_prompt_ids(tokenizer, template, prompt: str, device: str = "cpu") -> torch.Tensor:
    """Tokenize a prompt with the ``<image>`` placeholder, if a template is given."""
    if template is not None:
        formatted = template.prompt([prompt], [""])
        formatted = formatted.replace("<|im_end|>", "")
        ids = template.tokenizer_image_token(formatted, tokenizer, return_tensors="pt")
        return ids.unsqueeze(0).to(device)
    # Fallback: encode as-is (no image token). Useful only for text-only tests.
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)


# ---------------------------------------------------------------------------
# TRL integration helpers (optional; not used by the default backend)
# ---------------------------------------------------------------------------

def trl_available() -> bool:
    try:
        import trl  # noqa: F401
        return True
    except Exception:
        return False


def trl_reward_functions():
    """Return three ``reward_func(completions, **kwargs)`` callables for TRL.

    ``kwargs`` may carry per-sample lists ``w_ocr_mean``, ``uncertainty_mean``
    and ``gold_answers``. This is the plug-in point for a compatible
    ``GRPOTrainer``.
    """
    def _batch(fn, completions, kwargs):
        n = len(completions)
        w = kwargs.get("w_ocr_mean")
        u = kwargs.get("uncertainty_mean")
        g = kwargs.get("gold_answers")
        out = []
        for i, c in enumerate(completions):
            text = c if isinstance(c, str) else c
            gold = g[i] if isinstance(g, (list, tuple)) and len(g) == n else g
            wi = w[i] if isinstance(w, (list, tuple)) and len(w) == n else w
            ui = u[i] if isinstance(u, (list, tuple)) and len(u) == n else u
            out.append(fn(text, gold, wi, ui))
        return out

    return [
        lambda completions, **kw: _batch(
            lambda c, g, w, s: uncertainty_calibrated_accuracy_reward(c, g, w), completions, kw
        ),
        lambda completions, **kw: _batch(
            lambda c, g, w, s: honest_abstention_reward(c, s), completions, kw
        ),
        lambda completions, **kw: _batch(
            lambda c, g, w, s: token_f1_and_concise_reward(c, g), completions, kw
        ),
    ]


# ---------------------------------------------------------------------------
# Real-checkpoint driver
# ---------------------------------------------------------------------------

def _load_model_and_tokenizer(model_path: str, device: str, dtype: str = "auto"):
    from tinyllava.model.configuration_tinyllava import TinyLlavaConfig
    from tinyllava.model.modeling_tinyllava import TinyLlavaForConditionalGeneration

    if dtype == "auto":
        torch_dtype = (
            torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        )
    else:
        torch_dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype]

    config = TinyLlavaConfig.from_pretrained(model_path)
    model = TinyLlavaForConditionalGeneration(config)
    # Reuse the robustness-eval loader to avoid duplicating safetensors logic.
    from eval_scanqa_robustness import _load_state_dict

    state = _load_state_dict(model_path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[ug-grpo] load_state_dict: {len(missing)} missing, "
              f"{len(unexpected)} unexpected")
    model.to(device=device, dtype=torch_dtype)
    model.eval()
    return model, model.tokenizer


def _build_samples(
    model,
    dataset,
    max_samples: int,
    device: str,
    ocr_condition: str = "clean",
) -> List[Dict]:
    from oqpf.ocr_features import OCR_CONDITIONS

    mixed_conditions = list(OCR_CONDITIONS)
    samples = []
    original_condition = getattr(dataset, "ocr_condition", "clean")
    for i in range(min(len(dataset), max_samples)):
        src = dataset.list_data_dict[i]
        if ocr_condition == "mixed":
            cond = src.get("ocr_condition")
            if cond not in OCR_CONDITIONS:
                path_val = src.get("ocr_feat_path")
                if isinstance(path_val, dict):
                    # Balanced deterministic rotation across all four conditions.
                    cond = mixed_conditions[i % len(mixed_conditions)]
                elif isinstance(path_val, str):
                    base = os.path.basename(path_val)
                    cond = next(
                        (c for c in mixed_conditions if base.endswith(f"_{c}.pt")),
                        "clean",
                    )
                else:
                    cond = "clean"
            dataset.ocr_condition = cond
        else:
            cond = ocr_condition
            dataset.ocr_condition = ocr_condition
        try:
            item = dataset[i]
        finally:
            dataset.ocr_condition = original_condition
        question = src["conversations"][0]["value"]
        gold = src.get("answers")
        if gold is None:
            gold = [src["conversations"][1]["value"]]
        sample = {
            "id": src.get("id"),
            "question": question,
            "gold_answers": list(gold),
            "ocr_condition": cond,
            "images": item["image"].unsqueeze(0).to(device),
        }
        for key in ("ocr_embeds", "ocr_boxes", "ocr_conf", "ocr_vis_stats", "ocr_mask"):
            if key in item:
                sample[key] = item[key].unsqueeze(0).to(device)
        samples.append(sample)
    return samples


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UG-GRPO post-training for the OCR context VLM")
    p.add_argument("--model_path", required=True, help="SFT checkpoint directory")
    p.add_argument("--data_path", required=True, help="ScanQA-style training JSON")
    p.add_argument("--image_folder", default=None)
    p.add_argument("--ocr_feat_root", default=None)
    p.add_argument("--ocr_condition", default="ocr_drop_50",
                   choices=["clean", "ocr_drop_50", "ocr_corrupt_50", "empty", "mixed"],
                   help="OCR degradation condition for training; 'mixed' uses the "
                        "per-sample condition recorded in the data (or rotates "
                        "across all four conditions for dict-path datasets).")
    p.add_argument("--ocr_embed_dim", type=int, default=None)
    p.add_argument("--ocr_vis_stat_dim", type=int, default=2)
    p.add_argument("--image_aspect_ratio", default="square")
    p.add_argument("--conv_version", default="qwen2_instruct")
    p.add_argument("--max_samples", type=int, default=64)
    p.add_argument("--max_steps", type=int, default=100)
    p.add_argument("--num_generations", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--uncertainty_threshold", type=float,
                   default=DEFAULT_UNCERTAINTY_THRESHOLD)
    p.add_argument("--w_ocr_threshold", type=float, default=DEGRADED_WOCR_THRESHOLD)
    p.add_argument(
        "--kl_coef",
        type=float,
        default=0.02,
        help="Coefficient of the zero-extra-VRAM KL penalty against the base SFT "
             "policy (LoRA disabled via disable_adapter()).",
    )
    p.add_argument(
        "--max_consecutive_skips",
        type=int,
        default=10,
        help="Dynamic-sampling fallback: accept a zero-advantage group after "
             "skipping this many consecutive groups.",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float32", "float16", "bfloat16"),
        help="Model dtype; auto uses bfloat16 on CUDA and float32 on CPU.",
    )
    p.add_argument("--output_dir", default="checkpoints/uggrpo_out")
    p.add_argument("--backend", choices=["self", "trl", "auto"], default="auto")
    return p


def main(argv=None):
    args = build_arg_parser().parse_args(argv)

    if args.backend == "trl":
        if not trl_available():
            raise SystemExit(
                "`--backend trl` requested but `trl` is not installed. Install a "
                "compatible trl (see requirements_ext.txt) or use --backend self."
            )
        raise SystemExit(
            "TRL GRPOTrainer cannot pass per-sample images / point tokens through "
            "its default collator for this custom multimodal model, and the repo "
            "pins transformers==4.40.1 (modern trl needs >=4.45). Use "
            "--backend self; the reward helpers are exported via "
            "`trl_reward_functions()` for a future adapter."
        )
    if args.backend == "auto" and trl_available():
        print(
            "[ug-grpo] `trl` is importable but GRPOTrainer cannot carry the "
            "custom image/point inputs on this transformers pin; using the "
            "self-contained backend instead."
        )

    from types import SimpleNamespace
    _ensure_optional_deps()
    from tinyllava.data.dataset_ocr import LazySupervisedOCRDDataset
    from tinyllava.data.template import TemplateFactory

    model, tokenizer = _load_model_and_tokenizer(
        args.model_path, args.device, getattr(args, "dtype", "auto")
    )
    if getattr(args, "ocr_embed_dim", None) is None:
        args.ocr_embed_dim = int(getattr(model.config, "ocr_embed_dim", 2048))
    template = TemplateFactory(args.conv_version)()
    dataset_condition = (
        "clean" if args.ocr_condition == "mixed" else args.ocr_condition
    )
    data_args = SimpleNamespace(
        image_folder=args.image_folder or str(Path(args.data_path).parent),
        image_aspect_ratio=args.image_aspect_ratio,
        image_processor=getattr(model.vision_tower, "_image_processor", None),
        is_multimodal=True,
        conv_version=args.conv_version,
        is_ocr=True,
        ocr_feat_root=args.ocr_feat_root or str(Path(args.data_path).parent),
        ocr_condition=dataset_condition,
        ocr_embed_dim=int(args.ocr_embed_dim),
        ocr_vis_stat_dim=args.ocr_vis_stat_dim,
    )
    if data_args.image_processor is None:
        raise SystemExit("vision tower exposes no image processor; pass a real checkpoint")
    dataset = LazySupervisedOCRDDataset(
        data_path=args.data_path, tokenizer=tokenizer, data_args=data_args
    )
    samples = _build_samples(
        model, dataset, args.max_samples, args.device,
        ocr_condition=args.ocr_condition,
    )
    cond_counts = Counter(s.get("ocr_condition") for s in samples)
    print(f"[ug-grpo] loaded {len(samples)} samples; conditions={dict(cond_counts)}")

    attach_lora(
        model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout
    )
    if not has_lora_params(model):
        print("[ug-grpo] WARNING: no LoRA parameters detected; training all "
              "requires_grad params instead.")
    print(f"[ug-grpo] trainable parameters: "
          f"{sum(p.numel() for p in trainable_parameters(model)):,}")

    summary = run_self_contained_grpo(
        model, samples,
        num_generations=args.num_generations,
        max_steps=args.max_steps,
        max_new_tokens=args.max_new_tokens,
        lr=args.lr,
        temperature=args.temperature,
        top_p=args.top_p,
        device=args.device,
        template=template,
        w_ocr_threshold=args.w_ocr_threshold,
        uncertainty_threshold=args.uncertainty_threshold,
        kl_coef=args.kl_coef,
        max_consecutive_skips=args.max_consecutive_skips,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    connector_state = {
        k: v.detach().cpu() for k, v in model.connector.state_dict().items()
    }
    try:
        # Save at the output root (adapter_config.json + adapter_model.safetensors)
        # so scripts/merge_lora_checkpoint.py can consume it directly when
        # --base_checkpoint is the SFT baseline; keep lora_adapter/ too.
        model.language_model.save_pretrained(args.output_dir)
        model.language_model.save_pretrained(
            os.path.join(args.output_dir, "lora_adapter")
        )
    except Exception as exc:  # pragma: no cover
        print(f"[ug-grpo] could not save LoRA adapter: {exc}")
    connector_dir = os.path.join(args.output_dir, "connector")
    os.makedirs(connector_dir, exist_ok=True)
    torch.save(connector_state, os.path.join(connector_dir, "pytorch_model.bin"))
    torch.save(connector_state, os.path.join(args.output_dir, "connector_state.pt"))
    with open(os.path.join(args.output_dir, "grpo_history.json"), "w", encoding="utf-8") as f:
        json.dump(summary["history"], f, indent=2, ensure_ascii=False)
    print(f"[ug-grpo] wrote outputs to {args.output_dir}")
    return summary


if __name__ == "__main__":
    main()