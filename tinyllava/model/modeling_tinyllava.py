from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import ast

import torch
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

        # Scene-level uncertainty summary, refreshed on every fused forward.
        # ``w_P_mean`` is the mean point-fusion precision share and
        # ``sigma_total_mean`` the mean posterior total variance (trace over the
        # latent dims). Both are plain floats so callers (UG-GRPO prompting,
        # evaluation, serving) can read them without touching tensors.
        self.last_uncertainty_stats = {}
        # Dynamic foreground-pruning bookkeeping (image tokens before/after).
        self.last_prune_stats = {"image_tokens_before": 0, "image_tokens_after": 0}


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
        # --- optional 3D extension (OQPF quality-aware fusion) -------------
        pt_tokens: Optional[torch.FloatTensor] = None,
        patch_coords: Optional[torch.LongTensor] = None,
        token_mask: Optional[torch.BoolTensor] = None,
        token_has_point: Optional[torch.BoolTensor] = None,
        s_P: Optional[torch.FloatTensor] = None,
        prune_background_tokens: bool = False,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        self.last_oqpf_losses = {}
        self.last_uncertainty_stats = {}
        self.last_prune_stats = {"image_tokens_before": 0, "image_tokens_after": 0}

        oqpf_active = (
            pt_tokens is not None
            and images is not None
            and self._supports_3d()
        )
        if oqpf_active and hasattr(self.connector, "last_aux_out"):
            # Drop aux tensors from a previous step so a missing point cloud
            # can never silently reuse stale posteriors.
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
                pt_tokens=pt_tokens,
                patch_coords=patch_coords,
                token_mask=token_mask,
                token_has_point=token_has_point,
                prune_background_tokens=prune_background_tokens,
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

        # Quality-aware auxiliary objective. Only when the OQPF connector
        # actually fused a point cloud and a badness target was supplied.
        if oqpf_active and s_P is not None and self._is_oqpf_connector():
            aux_loss = self._compute_oqpf_aux_loss(s_P)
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
        pt_tokens: Optional[torch.Tensor] = None,
        patch_coords: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        token_has_point: Optional[torch.Tensor] = None,
        prune_background_tokens: bool = False,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        self.last_uncertainty_stats = {}
        self.last_prune_stats = {"image_tokens_before": 0, "image_tokens_after": 0}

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
                pt_tokens=pt_tokens,
                patch_coords=patch_coords,
                token_mask=token_mask,
                token_has_point=token_has_point,
                prune_background_tokens=prune_background_tokens,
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
        pt_tokens=None,
        patch_coords=None,
        token_mask=None,
        token_has_point=None,
    ):
        kwargs = {}
        kwargs['vision_feature_layer'] = self.config.vision_feature_layer
        kwargs['vision_feature_select_strategy'] = self.config.vision_feature_select_strategy
        images = images.to(device=self.device, dtype=self.dtype)
        image_features = self.vision_tower(images, **kwargs)

        if pt_tokens is not None and self._supports_3d():
            if image_features.shape[:2] != pt_tokens.shape[:2]:
                raise ValueError(
                    "OQPF connector needs one point token per image token: "
                    f"got image_features {tuple(image_features.shape[:2])} and "
                    f"pt_tokens {tuple(pt_tokens.shape[:2])}"
                )
            pt_tokens = pt_tokens.to(device=image_features.device, dtype=image_features.dtype)
            if patch_coords is not None:
                patch_coords = patch_coords.to(device=image_features.device, dtype=torch.long)
            if token_mask is not None:
                token_mask = token_mask.to(device=image_features.device, dtype=torch.bool)
            if token_has_point is not None:
                token_has_point = token_has_point.to(device=image_features.device, dtype=torch.bool)
            image_features = self.connector(
                image_features,
                pt_tokens=pt_tokens,
                patch_coords=patch_coords,
                token_mask=token_mask,
                token_has_point=token_has_point,
            )
        else:
            image_features = self.connector(image_features)
        self._update_uncertainty_stats()
        return image_features

    # ------------------------------------------------------------------
    # Scene-level uncertainty summary (task 1)
    # ------------------------------------------------------------------
    def _update_uncertainty_stats(self):
        """Cache ``w_P_mean`` and ``sigma_total_mean`` from the last fusion.

        ``w_P`` is the per-token precision share of the point modality,
        ``T_P_eff / (T_I + T_P_eff)``, averaged over the latent axis; the scene
        value is its mean over valid tokens. ``sigma_total`` is the posterior
        total variance ``trace(1/(T_I + T_P_eff))`` per token, averaged over
        valid tokens. Both are stored as floats in
        :attr:`last_uncertainty_stats`.
        """
        self.last_uncertainty_stats = {}
        if not self._is_oqpf_connector():
            return
        aux = getattr(self.connector, "last_aux_out", None) or {}
        T_I = aux.get("T_I")
        T_P = aux.get("T_P")
        if T_I is None or T_P is None:
            return
        has_point = aux.get("has_point")
        token_mask = aux.get("token_mask")
        with torch.no_grad():
            T_I = T_I.detach().float()
            T_P = T_P.detach().float()
            if has_point is None:
                ctx = torch.zeros_like(T_P)
            else:
                ctx = has_point.detach().to(T_P.dtype).unsqueeze(-1)
            t_p_eff = T_P * ctx
            lam = (T_I + t_p_eff).clamp_min(1e-8)
            w = t_p_eff / lam                       # [B, N, D]
            sigma = 1.0 / lam                       # [B, N, D]
            w_tok = w.mean(-1)                      # [B, N]
            sigma_tok = sigma.sum(-1)               # [B, N] (trace of posterior)
            if token_mask is not None:
                m = token_mask.detach().to(w_tok.dtype)
                denom = m.sum().clamp_min(1.0)
                w_mean = (w_tok * m).sum() / denom
                sigma_mean = (sigma_tok * m).sum() / denom
            else:
                w_mean = w_tok.mean()
                sigma_mean = sigma_tok.mean()
        self.last_uncertainty_stats = {
            "w_P_mean": float(w_mean),
            "sigma_total_mean": float(sigma_mean),
        }

    # ------------------------------------------------------------------
    # Dynamic multimodal token pruning (task 1)
    # ------------------------------------------------------------------
    def _compute_prune_mask(self, token_mask=None, token_has_point=None):
        """Build a per-image foreground mask from the connector grid.

        Foreground is the set of grid cells that actually own a 3D point
        (``token_has_point``) intersected with the valid-token mask. This is the
        signal that shrinks a real 24x24 scene from 576 to the ~120-300 occupied
        cells. If the caller did not pass ``token_has_point`` we fall back to the
        connector's 1-ring ``has_point`` context. Samples with no foreground at
        all keep every token so a pure-2D sample can never collapse to an empty
        sequence. Returns ``None`` when the connector exposes no token grid.
        """
        aux = getattr(self.connector, "last_aux_out", None) or {}
        fg = token_has_point
        if fg is None:
            fg = aux.get("has_point")
        if fg is None:
            return None
        fg = fg.detach().to(torch.bool)
        tm = token_mask
        if tm is None:
            tm = aux.get("token_mask")
        if tm is not None:
            tm = tm.detach().to(device=fg.device, dtype=torch.bool)
            if tm.shape == fg.shape:
                fg = fg & tm
        keep_any = fg.any(dim=-1)
        if not bool(keep_any.all()):
            fg = fg.clone()
            fg[~keep_any] = True
        return fg

    # ------------------------------------------------------------------
    # OQPF quality-aware auxiliary loss
    # ------------------------------------------------------------------
    def _is_oqpf_connector(self):
        try:
            from .connector.oqpf_projector import OQPFQualityConnector
        except Exception:
            return False
        return isinstance(self.connector, OQPFQualityConnector)

    def _supports_3d(self):
        """Whether the active connector consumes point tokens (OQPF, mlp_3d, ...)."""
        return bool(getattr(self.connector, "accepts_3d", False))

    @staticmethod
    def _diag_kl(mu_1, var_1, mu_2, var_2):
        """KL(N(mu_1, var_1) || N(mu_2, var_2)) summed over the latent axis."""
        var_1 = var_1.clamp_min(1e-6)
        var_2 = var_2.clamp_min(1e-6)
        return 0.5 * (
            var_1 / var_2
            + (mu_1 - mu_2).pow(2) / var_2
            + var_2.log()
            - var_1.log()
            - 1.0
        ).sum(-1)

    @classmethod
    def _prior_kl(cls, mu, var):
        """KL(N(mu, var) || N(0, I)) summed over the latent axis."""
        var = var.clamp_min(1e-6)
        return 0.5 * (var + mu.pow(2) - var.log() - 1.0).sum(-1)

    @staticmethod
    def _masked_mean(x, mask):
        m = mask.to(x.dtype)
        return (x * m).sum() / m.sum().clamp_min(1.0)

    def _compute_oqpf_aux_loss(self, s_P):
        """Auxiliary objective for the quality-aware gPoE connector.

        ``L = L_quality + 0.002 * L_align + 0.006 * L_kl``

        * ``L_quality``: masked MSE between predicted badness ``s_hat`` and the
          geometric badness target ``s_P`` on tokens with point context.
        * ``L_align``: symmetric KL between the image and point posteriors.
        * ``L_kl``: KL of both posteriors to the standard-normal prior.

        Returns ``None`` (and leaves ``last_oqpf_losses`` empty) when no
        usable posterior is available.
        """
        aux = getattr(self.connector, "last_aux_out", None) or {}
        s_hat = aux.get("s_hat")
        mu_I = aux.get("mu_I")
        Sigma_I = aux.get("Sigma_I")
        mu_P = aux.get("mu_P")
        varsigma_P = aux.get("varsigma_P")
        if any(x is None for x in (s_hat, mu_I, Sigma_I, mu_P, varsigma_P)):
            return None

        dtype = torch.float32
        device = s_hat.device
        s_hat = s_hat.reshape(s_hat.shape[0], s_hat.shape[1], -1)[..., 0].to(dtype)
        s_P = s_P.reshape(s_P.shape[0], s_P.shape[1], -1)[..., 0].to(device=device, dtype=dtype)
        if s_hat.shape != s_P.shape:
            raise ValueError(
                "s_P must match the fused token grid: "
                f"got s_P {tuple(s_P.shape)} vs s_hat {tuple(s_hat.shape)}"
            )

        token_mask = aux.get("token_mask")
        if token_mask is None:
            token_mask = torch.ones_like(s_hat, dtype=torch.bool)
        else:
            token_mask = token_mask.to(device=device, dtype=torch.bool)
        has_point = aux.get("has_point")
        if has_point is None:
            has_point = torch.ones_like(token_mask)
        else:
            has_point = has_point.to(device=device, dtype=torch.bool)
        valid = token_mask & has_point
        if not bool(valid.any()):
            return None

        mu_I = mu_I.to(dtype)
        Sigma_I = Sigma_I.to(dtype)
        mu_P = mu_P.to(dtype)
        varsigma_P = varsigma_P.to(dtype)

        l_quality = self._masked_mean((s_hat - s_P).pow(2), valid)

        kl_ip = self._diag_kl(mu_I, Sigma_I, mu_P, varsigma_P)
        kl_pi = self._diag_kl(mu_P, varsigma_P, mu_I, Sigma_I)
        l_align = self._masked_mean(0.5 * (kl_ip + kl_pi), valid)

        l_kl = self._masked_mean(self._prior_kl(mu_I, Sigma_I), token_mask)
        l_kl = l_kl + self._masked_mean(self._prior_kl(mu_P, varsigma_P), valid)

        aux_loss = l_quality + 0.002 * l_align + 0.006 * l_kl
        self.last_oqpf_losses = {
            "quality": float(l_quality.detach()),
            "align": float(l_align.detach()),
            "kl": float(l_kl.detach()),
            "total": float(aux_loss.detach()),
        }
        return aux_loss
    
    
    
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
        pt_tokens=None, patch_coords=None, token_mask=None, token_has_point=None,
        prune_background_tokens=False,
    ):
        vision_tower = self.vision_tower
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels


        image_features = self.encode_images(
            images,
            pt_tokens=pt_tokens,
            patch_coords=patch_coords,
            token_mask=token_mask,
            token_has_point=token_has_point,
        )

        # Dynamic foreground compression: only at inference, only when the
        # connector exposes a token-level grid. Dropping image rows here keeps
        # labels aligned automatically because the IGNORE block below is sized
        # from the (possibly pruned) feature count.
        prune_masks = None
        if prune_background_tokens and not self.training and self._supports_3d():
            prune_masks = self._compute_prune_mask(token_mask, token_has_point)
            if prune_masks is not None and prune_masks.shape[1] != image_features.shape[1]:
                prune_masks = None
        self.last_prune_stats = {"image_tokens_before": 0, "image_tokens_after": 0}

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
                    n_before = int(cur_image_features.shape[0])
                    if prune_masks is not None:
                        m = prune_masks[cur_image_idx]
                        if m.shape[0] == n_before and bool(m.any()):
                            cur_image_features = cur_image_features[m]
                    cur_image_idx += 1
                    self.last_prune_stats["image_tokens_before"] += n_before
                    self.last_prune_stats["image_tokens_after"] += int(cur_image_features.shape[0])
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

            

        
        
