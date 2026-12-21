from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import ast

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from . import LLMFactory, ConnectorFactory, VisionTowerFactory
from .configuration_tinyllava import TinyLlavaConfig
from ..utils.constants import *
# from tinyllava.utils.data_utils import get_value_from_kwargs

def get_value_from_kwargs(kwargs, name):
    if name in kwargs:
        return kwargs.pop(name)
    else:
        return None
    


class TinyLlavaPreTrainedModel(PreTrainedModel):
    config_class = TinyLlavaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlavaVisionAttention"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True

    def _init_weights(self, module):
        std = (
            self.config.initializer_range
            if hasattr(self.config, "initializer_range")
            else self.config.text_config.initializer_range
        )

        if hasattr(module, "class_embedding"):
            module.class_embedding.data.normal_(mean=0.0, std=std)

        if isinstance(module, (nn.Linear, nn.Conv2d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    @property
    def _supports_sdpa(self):
        return self.language_model._supports_sdpa


class TinyLlavaForConditionalGeneration(TinyLlavaPreTrainedModel):
    def __init__(self, config: TinyLlavaConfig):
        
        super().__init__(config)

        self.language_model = LLMFactory(config.llm_model_name_or_path)[0](config.text_config)
        self.vision_tower = VisionTowerFactory(config.vision_model_name_or_path)(config.vision_config)
        self.connector = ConnectorFactory(config.connector_type)(config)

        (Tokenizer, post_load) = LLMFactory(config.llm_model_name_or_path)[1]
        self.tokenizer = post_load(Tokenizer.from_pretrained(
            config.tokenizer_name_or_path,
            cache_dir = config.cache_dir,
            model_max_length = config.tokenizer_model_max_length,
            padding_side = config.tokenizer_padding_side,
            use_fast = config.tokenizer_use_fast,
        ))
        self.post_init()

        # Scene-level OCR quality summary, refreshed on every fused forward.
        # ``w_ocr_mean`` / ``w_vis_mean`` are masked means over valid OCR boxes
        # and ``uncertainty_mean = 1 - min(w_ocr_mean, w_vis_mean)``. All are
        # plain floats so callers (UG-GRPO prompting, evaluation, serving) can
        # read them without touching tensors.
        self.last_uncertainty_stats = {}
        # Dynamic OCR token-pruning bookkeeping (image tokens before/after).
        self.last_prune_stats = {"image_tokens_before": 0, "image_tokens_after": 0}
        # OCR quality auxiliary losses from the last forward pass.
        self.last_ocr_losses = {}


    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.language_model.set_output_embeddings(new_embeddings)

    def set_decoder(self, decoder):
        self.language_model.set_decoder(decoder)

    def get_decoder(self):
        return self.language_model.get_decoder()

    def tie_weights(self):
        return self.language_model.tie_weights()

    def resize_token_embeddings(self, new_num_tokens: Optional[int] = None, pad_to_multiple_of=None) -> nn.Embedding:
        model_embeds = self.language_model.resize_token_embeddings(new_num_tokens, pad_to_multiple_of)
        # update vocab size
        self.config.text_config.vocab_size = model_embeds.num_embeddings
        self.config.vocab_size = model_embeds.num_embeddings
        self.vocab_size = model_embeds.num_embeddings
        return model_embeds

    
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        # --- optional OCR region-context extension -------------------------
        ocr_embeds: Optional[torch.FloatTensor] = None,
        ocr_boxes: Optional[torch.FloatTensor] = None,
        ocr_conf: Optional[torch.FloatTensor] = None,
        ocr_vis_stats: Optional[torch.FloatTensor] = None,
        ocr_mask: Optional[torch.BoolTensor] = None,
        ocr_quality_target: Optional[torch.FloatTensor] = None,
        ocr_quality_mask: Optional[torch.BoolTensor] = None,
        ocr_vis_target: Optional[torch.FloatTensor] = None,
        prune_ocr_tokens: bool = False,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        self.last_ocr_losses = {}
        self.last_uncertainty_stats = {}
        self.last_prune_stats = {"image_tokens_before": 0, "image_tokens_after": 0}

        if hasattr(self.connector, "last_aux_out"):
            # Drop aux tensors from a previous step so a missing OCR input can
            # never silently reuse stale qualities.
            self.connector.last_aux_out = {}

        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
                image_sizes,
                ocr_embeds=ocr_embeds,
                ocr_boxes=ocr_boxes,
                ocr_conf=ocr_conf,
                ocr_vis_stats=ocr_vis_stats,
                ocr_mask=ocr_mask,
                prune_ocr_tokens=prune_ocr_tokens,
            )

        outputs = self.language_model.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )

        # OCR quality auxiliary objective. Only when the OCR context connector
        # actually produced quality predictions and a target was supplied.
        if (
            images is not None
            and self._is_ocr_quality_connector()
            and (ocr_quality_target is not None or ocr_vis_target is not None)
        ):
            aux_loss = self._compute_ocr_aux_loss(
                ocr_quality_target, ocr_quality_mask, ocr_vis_target
            )
            if aux_loss is not None:
                if isinstance(outputs, tuple):
                    if len(outputs) > 0 and outputs[0] is not None:
                        outputs = (outputs[0] + aux_loss,) + outputs[1:]
                elif getattr(outputs, "loss", None) is not None:
                    outputs.loss = outputs.loss + aux_loss

        return outputs

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        ocr_embeds: Optional[torch.Tensor] = None,
        ocr_boxes: Optional[torch.Tensor] = None,
        ocr_conf: Optional[torch.Tensor] = None,
        ocr_vis_stats: Optional[torch.Tensor] = None,
        ocr_mask: Optional[torch.Tensor] = None,
        prune_ocr_tokens: bool = False,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        self.last_uncertainty_stats = {}
        self.last_prune_stats = {"image_tokens_before": 0, "image_tokens_after": 0}
        if hasattr(self.connector, "last_aux_out"):
            self.connector.last_aux_out = {}

        if images is not None:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                images,
                image_sizes=image_sizes,
                ocr_embeds=ocr_embeds,
                ocr_boxes=ocr_boxes,
                ocr_conf=ocr_conf,
                ocr_vis_stats=ocr_vis_stats,
                ocr_mask=ocr_mask,
                prune_ocr_tokens=prune_ocr_tokens,
            )
        else:
            inputs_embeds = self.language_model.get_input_embeddings()(inputs)

        return self.language_model.generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs
        )

    def encode_images(
        self,
        images,
        ocr_embeds=None,
        ocr_boxes=None,
        ocr_conf=None,
        ocr_vis_stats=None,
        ocr_mask=None,
    ):
        kwargs = {}
        kwargs['vision_feature_layer'] = self.config.vision_feature_layer
        kwargs['vision_feature_select_strategy'] = self.config.vision_feature_select_strategy
        images = images.to(device=self.device, dtype=self.dtype)
        image_features = self.vision_tower(images, **kwargs)

        if self._supports_ocr():
            def _move(t, dtype):
                if t is None:
                    return None
                return t.to(device=image_features.device, dtype=dtype)

            image_features = self.connector(
                image_features,
                ocr_embeds=_move(ocr_embeds, image_features.dtype),
                ocr_boxes=_move(ocr_boxes, image_features.dtype),
                ocr_conf=_move(ocr_conf, image_features.dtype),
                ocr_vis_stats=_move(ocr_vis_stats, image_features.dtype),
                ocr_mask=_move(ocr_mask, torch.bool),
            )
        else:
            image_features = self.connector(image_features)
        self._update_uncertainty_stats()
        return image_features

    # ------------------------------------------------------------------
    # Scene-level OCR quality summary
    # ------------------------------------------------------------------
    def _update_uncertainty_stats(self):
        """Cache ``w_ocr_mean``, ``w_vis_mean`` and ``uncertainty_mean``.

        Both weights are masked means over valid OCR boxes.  The scene
        uncertainty is ``1 - min(w_ocr_mean, w_vis_mean)``.  With no valid OCR
        boxes (``M=0`` / all-masked / pure 2D input) ``w_ocr_mean`` and
        ``w_vis_mean`` are ``0.0`` and ``uncertainty_mean`` is ``1.0``.
        """
        self.last_uncertainty_stats = {}
        if not self._supports_ocr():
            return
        aux = getattr(self.connector, "last_aux_out", None) or {}
        w_ocr = aux.get("w_ocr")
        ocr_mask = aux.get("ocr_mask")
        if w_ocr is None or ocr_mask is None:
            return
        with torch.no_grad():
            valid = ocr_mask.detach().to(torch.bool)
            w_ocr_f = w_ocr.detach().float()
            w_vis = aux.get("w_vis")
            if valid.any():
                denom = valid.to(w_ocr_f.dtype).sum().clamp_min(1.0)
                w_ocr_mean = float((w_ocr_f * valid.to(w_ocr_f.dtype)).sum() / denom)
                if w_vis is not None:
                    w_vis_f = w_vis.detach().float()
                    w_vis_mean = float(
                        (w_vis_f * valid.to(w_vis_f.dtype)).sum() / denom
                    )
                else:
                    w_vis_mean = 0.0
            else:
                w_ocr_mean = 0.0
                w_vis_mean = 0.0
            uncertainty_mean = 1.0 - min(w_ocr_mean, w_vis_mean)
        self.last_uncertainty_stats = {
            "w_ocr_mean": w_ocr_mean,
            "w_vis_mean": w_vis_mean,
            "uncertainty_mean": float(uncertainty_mean),
        }

    # ------------------------------------------------------------------
    # Dynamic OCR token pruning
    # ------------------------------------------------------------------
    def _build_ocr_keep_mask(self, valid_ocr_mask, w_ocr, prune):
        """Per-sample OCR keep mask; all RGB tokens are always retained.

        ``valid_ocr_mask`` is ``[B, M]`` bool.  When ``prune`` is False every
        valid OCR box is kept (padding is always dropped).  When ``prune`` is
        True OCR tokens with ``w_ocr < ocr_prune_threshold`` are dropped; all
        OCR tokens may be pruned (leaving only the RGB visual tokens).
        """
        keep = valid_ocr_mask.to(torch.bool)
        if prune and w_ocr is not None:
            threshold = float(getattr(self.config, "ocr_prune_threshold", 0.3))
            keep = keep & (w_ocr.detach().to(keep.device) >= threshold)
        return keep

    # ------------------------------------------------------------------
    # OCR quality auxiliary losses
    # ------------------------------------------------------------------
    def _is_ocr_quality_connector(self):
        try:
            from .connector.ocr_projector import OCRContextConnector
        except Exception:
            return False
        return isinstance(self.connector, OCRContextConnector)

    def _supports_ocr(self):
        """Whether the active connector consumes OCR region features."""
        return bool(getattr(self.connector, "accepts_ocr", False))

    @staticmethod
    def _masked_mean(x, mask):
        m = mask.to(x.dtype)
        return (x * m).sum() / m.sum().clamp_min(1.0)

    def _compute_ocr_aux_loss(self, ocr_quality_target, ocr_quality_mask, ocr_vis_target):
        """Auxiliary objective for the OCR context connector.

        ``L = masked SmoothL1(w_ocr, s_ocr) + masked MSE(w_vis, s_vis)``.
        Missing targets / empty valid masks are skipped without producing NaN.
        """
        aux = getattr(self.connector, "last_aux_out", None) or {}
        w_ocr = aux.get("w_ocr")
        w_vis = aux.get("w_vis")
        ocr_mask = aux.get("ocr_mask")
        if w_ocr is None or ocr_mask is None:
            return None
        valid = ocr_mask.to(device=w_ocr.device, dtype=torch.bool)
        if not bool(valid.any()):
            return None

        device = w_ocr.device
        total = None
        losses = {}

        if ocr_quality_target is not None:
            target = ocr_quality_target.to(device=device, dtype=torch.float32)
            target = target.reshape(w_ocr.shape)
            q_valid = valid
            if ocr_quality_mask is not None:
                q_valid = q_valid & ocr_quality_mask.to(device=device, dtype=torch.bool)
            if bool(q_valid.any()):
                q_loss = F.smooth_l1_loss(
                    w_ocr.float()[q_valid], target[q_valid], reduction="mean"
                )
                losses["quality"] = float(q_loss.detach())
                total = q_loss if total is None else total + q_loss

        if ocr_vis_target is not None and w_vis is not None:
            target_v = ocr_vis_target.to(device=device, dtype=torch.float32)
            target_v = target_v.reshape(w_vis.shape)
            v_loss = F.mse_loss(
                w_vis.float()[valid], target_v[valid], reduction="mean"
            )
            losses["vis_quality"] = float(v_loss.detach())
            total = v_loss if total is None else total + v_loss

        if total is None:
            return None
        losses["total"] = float(total.detach())
        self.last_ocr_losses = losses
        return total



    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        inputs = self.language_model.prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if images is not None:
            inputs['images'] = images
        if image_sizes is not None:
            inputs['image_sizes'] = image_sizes
        return inputs
        
    def prepare_inputs_labels_for_multimodal(
        self, input_ids, position_ids, attention_mask, past_key_values, labels,
        images, image_sizes=None,
        ocr_embeds=None, ocr_boxes=None, ocr_conf=None, ocr_vis_stats=None,
        ocr_mask=None, prune_ocr_tokens=False,
    ):
        vision_tower = self.vision_tower
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        image_features = self.encode_images(
            images,
            ocr_embeds=ocr_embeds,
            ocr_boxes=ocr_boxes,
            ocr_conf=ocr_conf,
            ocr_vis_stats=ocr_vis_stats,
            ocr_mask=ocr_mask,
        )

        # OCR token compaction / pruning.  The feature tensor is
        # [B, N_vision + M_pad, D]: keep all N_vision RGB tokens for every
        # sample and only the valid (and, when pruning at inference, reliable)
        # OCR rows.  Labels are aligned automatically because the IGNORE block
        # below is sized from the kept feature count.
        self.last_prune_stats = {"image_tokens_before": 0, "image_tokens_after": 0}
        aux = getattr(self.connector, "last_aux_out", None) or {}
        if self._supports_ocr():
            valid_ocr_mask = aux.get("ocr_mask")
            w_ocr = aux.get("w_ocr")
            if valid_ocr_mask is None and ocr_mask is not None:
                valid_ocr_mask = ocr_mask
            if valid_ocr_mask is None:
                m_infer = int(ocr_embeds.shape[1]) if ocr_embeds is not None else 0
                valid_ocr_mask = torch.ones(
                    (image_features.shape[0], m_infer),
                    dtype=torch.bool,
                    device=image_features.device,
                )
            valid_ocr_mask = valid_ocr_mask.to(
                device=image_features.device, dtype=torch.bool
            )
        else:
            # Non-OCR connector: ignore OCR inputs and keep RGB tokens only.
            valid_ocr_mask = torch.zeros(
                (image_features.shape[0], 0),
                dtype=torch.bool,
                device=image_features.device,
            )
            w_ocr = None
        if valid_ocr_mask.shape[0] != image_features.shape[0]:
            raise ValueError(
                "OCR mask batch size mismatch: "
                f"{tuple(valid_ocr_mask.shape)} vs image_features "
                f"{tuple(image_features.shape[:2])}"
            )
        m_ocr = int(valid_ocr_mask.shape[1])
        n_vision = int(image_features.shape[1]) - m_ocr
        if n_vision < 0:
            raise ValueError(
                "connector output has fewer tokens than the OCR mask: "
                f"{tuple(image_features.shape[:2])} vs M={m_ocr}"
            )
        prune_active = bool(prune_ocr_tokens and not self.training)
        keep_ocr = self._build_ocr_keep_mask(valid_ocr_mask, w_ocr, prune_active)

        # TODO: image start / end is not implemented here to support pretraining.
        if getattr(self.config, 'tune_mm_mlp_adapter', False):
            raise NotImplementedError

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask -- FIXME
        _input_ids = input_ids
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_image_idx = 0
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            if num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.language_model.get_input_embeddings()(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                continue

            image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i]+1:image_token_indices[i+1]])
                cur_labels_noim.append(cur_labels[image_token_indices[i]+1:image_token_indices[i+1]])
            split_sizes = [x.shape[0] for x in cur_labels_noim]
            cur_input_embeds = self.language_model.get_input_embeddings()(torch.cat(cur_input_ids_noim))
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []

            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if i < num_images:
                    cur_image_features = image_features[cur_image_idx]
                    n_valid_ocr = int(valid_ocr_mask[cur_image_idx].sum())
                    n_kept_ocr = int(keep_ocr[cur_image_idx].sum())
                    n_before = n_vision + n_valid_ocr
                    n_after = n_vision + n_kept_ocr
                    keep_idx = torch.nonzero(
                        keep_ocr[cur_image_idx], as_tuple=False
                    ).squeeze(-1)
                    ocr_rows = cur_image_features[n_vision + keep_idx]
                    cur_image_features = torch.cat(
                        [cur_image_features[:n_vision], ocr_rows], dim=0
                    )
                    cur_image_idx += 1
                    self.last_prune_stats["image_tokens_before"] += n_before
                    self.last_prune_stats["image_tokens_after"] += n_after
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]

            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.config, 'tokenizer_model_max_length', None)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, 'tokenizer_padding_side', 'right') == "left":
                new_input_embeds_padded.append(torch.cat((
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                    cur_new_embed
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(torch.cat((
                    cur_new_embed,
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)
                ), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels
    

    
    
    def load_llm(self, **kwargs):
        language_model_name = get_value_from_kwargs(kwargs, 'model_name_or_path')
        pretrained_llm_path = get_value_from_kwargs(kwargs, 'pretrained_llm_path')
        if pretrained_llm_path is not None:
            language_model_name = pretrained_llm_path
        if language_model_name is not None:
            self.language_model = self.language_model.from_pretrained(
                language_model_name, **kwargs
            )
        print('loading language model from ', language_model_name)
        self.language_model.requires_grad_(False)
        
        self.config.text_config.torch_dtype = kwargs.get('torch_dtype', None)
        self.config.pad_token = getattr(self.tokenizer, 'pad_token', None)
        self.config.pad_token_id = getattr(self.tokenizer, 'pad_token_id', None)
        #self.config.tokenizer_padding_side = getattr(self.tokenizer, 'padding_side', None)
        #self.config.tokenizer_model_max_length =  getattr(self.tokenizer, 'model_max_length', None)
        
        
    def load_vision_tower(self, **kwargs):
        vision_tower_name = get_value_from_kwargs(kwargs, 'model_name_or_path')
        self.vision_tower.load_model(vision_tower_name, **kwargs)

        
    def load_connector(self, **kwargs):
        self.connector.load_model(**kwargs)

            

        
        
