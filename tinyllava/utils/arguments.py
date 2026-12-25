from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, TYPE_CHECKING
import transformers


if TYPE_CHECKING:
    import transformers

@dataclass
class ModelArguments:
    cache_dir: Optional[str] = field(default=None)
    
    model_name_or_path: Optional[str] = field(default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    tokenizer_name_or_path: Optional[str] = field(default=None)
    attn_implementation: Optional[str] = field(default=None)
    vision_tower: Optional[str] = field(default='')
    vision_tower2: Optional[str] = field(default='')
    connector_type: str = field(default='linear')
    
    mm_vision_select_layer: Optional[int] = field(default=-1)  # default to the last layer
    mm_patch_merge_type: Optional[str] = field(default='flat')
    mm_vision_select_feature: Optional[str] = field(default="patch")
    resampler_hidden_size: Optional[int] = field(default=768)
    num_queries: Optional[int] = field(default=128)
    num_resampler_layers: Optional[int] = field(default=3)
    model_max_length: int = field(
        default=512,
        metadata={
            "help":
                "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    tokenizer_use_fast: bool = field(default=False)
    tokenizer_padding_side: str = field(default='right')

    # --- OCR region-level context connector ------------------------------
    ocr_embed_dim: int = field(
        default=2048,
        metadata={
            "help": "Dimension of OCR text embeddings in the LLM hidden space "
            "(mean-pooled frozen Qwen embed_tokens)."
        },
    )
    ocr_vis_stat_dim: int = field(
        default=2,
        metadata={"help": "Local visual clarity stat channels (height + Laplacian)."})
    ocr_hidden_dim: int = field(default=256)
    ocr_num_heads: int = field(default=4)
    ocr_grid_size: str = field(
        default="24,24", metadata={"help": "CLIP visual patch grid 'H,W'."})
    ocr_prune_threshold: float = field(
        default=0.3,
        metadata={"help": "Drop OCR tokens with w_ocr below this at inference."})
    ocr_cross_use_rgb_llm: bool = field(
        default=False,
        metadata={
            "help": "Use the LLM-aligned rgb_llm visual stream (instead of raw "
            "CLIP rgb_tokens) as keys/values in OCR cross-attention."
        },
    )
    pretrained_rgb_connector_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to a pretrained MLP2x-GELU connector pytorch_model.bin "
            "whose two linear layers initialize the RGB branch (rgb_llm_proj)."
        },
    )
    freeze_rgb_llm_proj: bool = field(
        default=False,
        metadata={"help": "Keep rgb_llm_proj frozen during connector/LoRA training."},
    )


@dataclass
class DataArguments:
    data_path: str = field(default=None,
                           metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = True
    image_folder: Optional[str] = field(default=None)
    image_aspect_ratio: str = 'square'
    conv_version: str = 'pretrain'

    # --- Optional OCR region-context pipeline ----------------------------
    is_ocr: bool = field(default=False,
                         metadata={"help": "Use LazySupervisedOCRDDataset + OCR collator."})
    ocr_feat_root: Optional[str] = field(
        default=None,
        metadata={"help": "Root directory for relative ocr_feat_path entries."})
    ocr_condition: str = field(
        default="clean",
        metadata={"help": "OCR condition (clean / ocr_drop_50 / ocr_corrupt_50 / empty)."})
    # ``ocr_embed_dim`` / ``ocr_vis_stat_dim`` are defined on ModelArguments
    # (single CLI flag); train.py copies them onto DataArguments after parsing.


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    training_recipe: str = field(default='common')
    tune_type_llm: str = field(default="frozen") # support only: frozen, full, lora, qlora_int4, qlora_int8
    tune_type_vision_tower: str = field(default="frozen") # support only: frozen, full, partially-tune
    tune_vision_tower_from_layer: Optional[int] = field(default=10)
    tune_type_connector: str = field(default="full") # support only: frozen, full
    tune_embed_tokens: Optional[int] = field(default=False)
    
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."}
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."}
    )
    bits: int = field(
        default=16,
        metadata={"help": "How many bits to use."}
    )
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)
    vision_tower_lr: Optional[float] = None
    pretrained_model_path: Optional[str] = field(default=None)
    
    
    
   
