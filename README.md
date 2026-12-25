# UG-OCR-VLM: Quality-Aware Multimodal Connector with Uncertainty-Guided GRPO

面向 OCR-heavy 场景理解的多模态大模型，基于 [TinyLLaVA Factory](https://github.com/TinyLLaVA/TinyLLaVA_Factory)，语言主干为 **Qwen2.5-3B-Instruct**，视觉塔为 **CLIP ViT-L/14-336**。

核心思路：将 OCR 文本框向量直接对齐到 Qwen 原生词表空间，通过「双质量解耦 + OCR 自注意力 + 跨模态视觉检索 + 零初始化残差门控」把 OCR 区域信息注入视觉-语言序列；再使用 **UG-GRPO**（零额外显存 KL + DAPO 动态重采样 + 四工况混合奖励）对齐答案格式与 OCR 利用能力。

---

## ① 项目简介与核心架构亮点

### 模型总览

- **视觉流**：冻结 CLIP ViT-L/14-336 输出 `576` 个 `24×24` patch token（`1024` 维），再经冻结的预训练 `rgb_llm_proj`（`1024 → 2048 → 2048`，初始化自 `pretrain_connector.bin`）投影到 Qwen 词表空间，得到 `rgb_llm [B, 576, 2048]`。
- **OCR 文本流**：使用冻结 Qwen `embed_tokens` 对每个 OCR 文本框文本做 token 化并**均值池化**，得到原生对齐的 `ocr_embeds [B, M, 2048]`，不再使用 MiniLM 384 维嵌入。
- **双质量解耦**：
  - `w_ocr_j`：严格只从文本侧特征 `[E_ocr_j; b_j; q_j]`（2053 维）预测，监督目标为 `s_ocr = 1 - CER`；
  - `w_vis_j`：从局部视觉清晰度统计 `v_j^stat` 与 region-pooled CLIP 特征预测，监督目标为自监督 `s_vis`。
  - 两个质量头在语言模型路径中均使用 `detach()`，只由辅助质量损失更新，避免被 LM loss 劫持。
- **Step 1 — 质量引导 OCR 自注意力**：注意力 logits 加入 2D 相对布局偏置与 key 侧质量对数偏置 `softplus(γ)·log(w_ocr_k + ε)`，让清晰框可补全模糊框、乱码框被全局抑制。
- **Step 2 — 跨模态相对精度检索**：默认以**原始 CLIP `rgb_tokens`** 作为 cross-attention 的 K/V（保留 24×24 空间布局），叠加空间高斯偏置；残差强度由相对精度门控 `β_j = tanh(α) · w_vis_j / (w_vis_j + w_ocr_j + ε)` 控制。
- **Step 3 — 零初始化残差 + 主质量门控**：
  - `z_j = E_ocr_j + zero_init_proj(h2_j)`，初始化时残差输出为 0，可靠 OCR 框直接无损使用原始 Qwen 词向量；
  - `z_gated_j = w_ocr_j · z_j + (1 - w_ocr_j) · e_unreliable`，低置信乱码框被屏蔽到可学习的不可靠占位向量；
  - 最终序列为 `[rgb_llm; z_gated]`（`576 + M` 个 2048 维 token）输入 Qwen2.5-3B。
- **训练配置**：冻结 `vision_tower` 与 `rgb_llm_proj`；开放 OCR 增量分支（2053 维输入 + 双质量门 + 双向检索 + zero-init residual）与 Qwen2.5-3B LoRA（`r=16, alpha=32`）；SFT 在 3292 条四工况混合样本 `scanqa_train_mixed.json` 上训练 3 epoch。
- **后训练对齐**：`scripts/train_grpo.py` 实现自包含 UG-GRPO，包含：
  - 不确定性感知可验证奖励（精度、诚实拒答、Token-F1/简洁度）；
  - `--kl_coef 0.02` 零额外显存 KL（复用 PEFT `disable_adapter()`，不加载参考模型）；
  - DAPO 风格动态重采样（跳过组内奖励标准差为 0 的零梯度题）；
  - `--ocr_condition mixed` 四工况混合训练；
  - 逐候选反传降低峰值显存，可在单卡 RTX 3090 24GB 上训练。

**主要结果（全量 819 验证集，`ocr_corrupt_50` 等四工况）**
- SFT baseline clean `EM@1 = 0.090`、`ANLS@0.5 = 0.182`；
- GRPO-300 clean `EM@1 = 0.342`、`ANLS@0.5 = 0.498`（约 3.8× / 2.7×）；
- `rgb_tokens` cross-attention 相比 `rgb_llm` 消融，在 clean 上 `EM@1` 相对领先 **42.8%**（0.090 vs 0.063）。

---

## ② 端到端数据流图

```mermaid
flowchart LR
  subgraph IN["输入与离线特征"]
    IMG["RGB 图像"] --> CLIP["冻结 CLIP ViT-L/14-336<br/>24×24 = 576 patch tokens"]
    OCRTXT["OCR 文本 + 框坐标 + 置信度"] --> EMB["冻结 Qwen embed_tokens<br/>mean-pool → E_ocr [M, 2048]"]
    OCRTXT --> GEO["框归一化 b_j(4) + 置信度 q_j(1)<br/>局部清晰度 v_j(2)"]
  end

  subgraph MOD["OCRContextGatedModule（可训练）"]
    U["u_j = [E_ocr; b_j; q_j]<br/>2053 维"] --> WH["w_ocr 质量头<br/>纯文本侧 MLP"]
    U --> P["ocr_token_proj → 256"]
    P --> SA["Step 1 质量引导 OCR 自注意力<br/>layout bias + log(w_ocr) key bias"]
    SA --> CA["Step 2 跨模态视觉检索<br/>24×24 空间高斯偏置<br/>β_j = tanh(α)·w_vis/(w_vis+w_ocr)"]
    CLIP -->|"K/V: raw CLIP rgb_tokens (默认)"| CA
    GEO --> VS["视觉清晰度头 → w_vis"]
    CLIP --> VS
    VS --> CA
    CA --> RES["Step 3 零初始化残差<br/>z_j = E_ocr_j + zero_init_proj(h2_j)"]
    WH --> G["主质量门控<br/>z_gated = w_ocr·z + (1-w_ocr)·e_unreliable"]
    RES --> G
  end

  CLIP --> RPROJ["冻结预训练 rgb_llm_proj<br/>rgb_llm [576, 2048]"]
  G --> CAT["拼接 [rgb_llm; z_gated]<br/>[576+M, 2048]"]
  RPROJ --> CAT
  CAT --> QWEN["Qwen2.5-3B-Instruct + LoRA<br/>r=16, alpha=32"]
  QWEN --> OUT["答案文本"]
  QWEN -.->|"UG-GRPO: KL + 动态采样 + 混合工况奖励"| RL["GRPO-300 策略"]

  classDef frozen fill:#eef3fb,stroke:#257de0,color:#191919;
  classDef trainable fill:#fff3e8,stroke:#e76624,color:#191919;
  class CLIP,EMB,RPROJ frozen;
  class WH,VS,CA,RES,G trainable;
```

> 消融开关 `ocr_cross_use_rgb_llm=True` 会将 Step 2 的 cross K/V 从原始 CLIP `rgb_tokens` 替换为 LLM 空间的 `rgb_llm`；全量 819 条验证显示该变体在四工况下均更差，因此默认保持 `False`。

---

## ③ 三联可解释性案例展示

从 `ocr_corrupt_50` 验证样本中选取 GRPO-300 答对的典型样例：原图文字本身清晰，但上游 OCR 文本嵌入受到污染，因此不能仅凭图像判断门控对错。左图为双质量门控（绿色实线 `w_ocr >= 0.45` 放行；红色虚线 `w_ocr < 0.45` 屏蔽，并在框标签上明确标注 `[Corrupted OCR]` 及对应 `w_ocr`，避免误读为模型把清晰图像判错）；中图为**门控加权后的全局跨模态检索热力图**：将全部有效 OCR 框的 4 头平均 cross-attention 按各自门控权重聚合为 `sum_m w_ocr_m * attn_m`（24×24 CLIP patch 网格），经 Min-Max 归一化后以双线性插值叠加在原图上（alpha=0.5），用于观察所有有效 Query 共同聚焦的视觉区域；右图为问题、标准答案、输入 OCR 列表及 SFT / GRPO-300 预测对比。

> `ocr_corrupt_50` 对 50% 文本框在 2048 维 Qwen 嵌入空间叠加高斯噪声；右图卡片中的乱码字形代表被污染嵌入，并在括号中给出原始 OCR 文本以便对照。

![GRPO-300 可解释性案例 1：Muffins sign](assets/demo_case1.png)

*案例 1 — 样本 `35010_00343`，问题“what kind of food is mentioned here?”。4 个 OCR 框中有 2 个清晰框（`BIG` `w=0.89`、`NICE` `w=0.94`）与 2 个污染框（`BAPS` `w=0.21`、`MUFFINS` `w=0.17`）；SFT 基线预测 `2`，GRPO-300 精准输出 `muffins`。*

![GRPO-300 可解释性案例 2：CASIO watch](assets/demo_case2.png)

*案例 2 — 样本 `35324_00617`，问题“what brand of watch is this?”。清晰框 `G-SHOCK` `w=0.95`、`HOCK` `w=0.94`、`G-LIDE` `w=0.94` 被门控放行，污染框 `PROTECTION` `w=0.32` 与 `CASIO` `w=0.18` 被红色虚线屏蔽；SFT 基线预测 `2010`，GRPO-300 精准输出 `casio`。*

---

## ④ 全量 819 条四工况对比与消融

评测设置：`scanqa_val.json` 共 **819 条**，逐条运行 `clean / ocr_drop_50 / ocr_corrupt_50 / empty` 四种 OCR 工况；`image_aspect_ratio=pad`、`conv_version=qwen2_instruct`、bfloat16、`max_new_tokens=32`。

### 4.1 四工况主结果

| 模型 | 工况 | EM@1 | Substring | ANLS@0.5 | ANLS_raw | BLEU-4 | w_ocr_mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT baseline | clean | 0.090 | 0.171 | 0.182 | 0.245 | 0.00 | 0.8715 |
| SFT baseline | ocr_drop_50 | 0.085 | 0.167 | 0.183 | 0.247 | 0.07 | 0.8162 |
| SFT baseline | ocr_corrupt_50 | 0.089 | 0.172 | 0.184 | 0.245 | 0.00 | 0.5639 |
| SFT baseline | empty | 0.077 | 0.165 | 0.179 | 0.250 | 0.00 | 0.0000 |
| GRPO-100 | clean | 0.309 | 0.408 | 0.464 | 0.549 | 0.13 | 0.8715 |
| GRPO-100 | ocr_drop_50 | 0.306 | 0.410 | 0.462 | 0.550 | 0.15 | 0.8162 |
| GRPO-100 | ocr_corrupt_50 | 0.308 | 0.408 | 0.461 | 0.547 | 0.12 | 0.5639 |
| GRPO-100 | empty | 0.302 | 0.403 | 0.453 | 0.540 | 0.12 | 0.0000 |
| **GRPO-300** | **clean** | **0.342** | **0.440** | **0.498** | **0.583** | **0.18** | 0.8715 |
| **GRPO-300** | **ocr_drop_50** | **0.343** | **0.444** | **0.496** | **0.584** | **0.17** | 0.8162 |
| **GRPO-300** | **ocr_corrupt_50** | **0.341** | **0.437** | **0.497** | **0.581** | **0.18** | 0.5639 |
| **GRPO-300** | **empty** | **0.336** | **0.440** | **0.486** | **0.577** | **0.17** | 0.0000 |

- GRPO-100 相比 SFT 在全部工况上提升约 3 倍 EM，GRPO-300 继续在四工况上带来约 +0.03 EM / +0.03 ANLS 的稳定增益。
- **极端退化下的强抗噪与兜底鲁棒性**：在 50% 乱码污染（`ocr_corrupt_50`，EM@1=0.341）与 50% 漏检（`ocr_drop_50`，EM@1=0.343）下几乎零准确率衰减；在 OCR 完全失效的极端工况（`empty`，EM@1=0.336）下，质量主闸门自动屏蔽空缺分支并无缝回退至全局视觉流兜底，有效阻断了高噪声 OCR 诱发的跨模态幻觉。

![四工况性能与门控阶梯](assets/robustness_and_gate.png)

*左图：SFT baseline、GRPO-100、GRPO-300 在四工况下的 EM@1 与 ANLS@0.5；右图：场景平均门控权重 `w_ocr_mean` 从 0.8715 → 0.8162 → 0.5639 → 0.0000 的单调阶梯响应，虚线为门控阈值 0.45。*

### 4.2 跨模态检索消融：`rgb_tokens` vs `rgb_llm`

| Cross K/V 来源 | 工况 | EM@1 | Substring | ANLS@0.5 | ANLS_raw | BLEU-4 | w_ocr_mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **raw CLIP `rgb_tokens`（采纳）** | clean | **0.090** | **0.171** | **0.182** | **0.245** | 0.00 | 0.8715 |
| `rgb_llm` | clean | 0.063 | 0.160 | 0.165 | 0.230 | 0.05 | 0.8800 |
| **raw CLIP `rgb_tokens`（采纳）** | ocr_drop_50 | **0.085** | **0.167** | **0.183** | **0.247** | **0.07** | 0.8162 |
| `rgb_llm` | ocr_drop_50 | 0.067 | 0.160 | 0.165 | 0.230 | 0.04 | 0.8246 |
| **raw CLIP `rgb_tokens`（采纳）** | ocr_corrupt_50 | **0.089** | **0.172** | **0.184** | **0.245** | 0.00 | 0.5639 |
| `rgb_llm` | ocr_corrupt_50 | 0.065 | 0.161 | 0.169 | 0.234 | 0.05 | 0.5573 |
| **raw CLIP `rgb_tokens`（采纳）** | empty | **0.077** | **0.165** | **0.179** | **0.250** | 0.00 | 0.0000 |
| `rgb_llm` | empty | 0.063 | 0.156 | 0.165 | 0.234 | 0.04 | 0.0000 |

- 以 `rgb_tokens` 作为 cross-attention 的 K/V 在四工况上均优于 `rgb_llm`；clean 工况下 EM@1 相对领先 **42.8%**（0.090 vs 0.063），验证“先做原始视觉 patch 检索、再做词表空间残差融合”的设计。
- 代码默认 `ocr_cross_use_rgb_llm=False`，消融开关保留在 `ModelArguments` 与 `OCRContextGatedModule` 中以便复现。

---

## ⑤ 强化学习训练动态轨迹

GRPO-300 正式训练配置：

| 项目 | 设置 |
| --- | --- |
| 起点 | `qav3d-qwen-embed-ocr-context-3ep-merged`（SFT baseline） |
| 数据 | `scanqa_train_mixed.json`，`max_samples=1024`，`--ocr_condition mixed` |
| 有效更新步数 | 300（动态重采样跳过 495 个零梯度组，1 次兜底） |
| 采样 | `num_generations=4`，`max_new_tokens=16`，`temperature=1.0`，`top_p=0.95` |
| LoRA | 仅 `model.language_model`，`r=16, alpha=32, lr=5e-5` |
| KL 约束 | `--kl_coef 0.02`，通过 `disable_adapter()` 计算参考 SFT log-prob |
| 主要奖励 | 精度（可靠 +1.0 / 退化正确 +1.5 / 退化错误 -1.0）+ 诚实拒答 +0.8 + Token-F1/简洁度 |

<p align="center">
  <img src="assets/grpo_reward_curve.png" width="49%" />
  <img src="assets/grpo_kl_curve.png" width="49%" />
</p>

<p align="center"><em>左：每步组平均奖励与 15 步滑动平均；右：每步序列级 KL 散度（对 SFT 参考模型）。</em></p>

- **奖励**：全程均值 `1.079`，15 步滑动平均从早期低点约 `0.66` 爬升至约 `1.2` 后稳定，最终 `1.04`。
- **KL**：全程均值 `5.48` nats，中位数 `5.19`，最大 `15.37`（第 210 步）；15 步滑动平均峰值约 `8.89`，最终回落至 `6.17`。序列级 KL 散度在 16-token 回答上累加后于第 150~300 步平稳收敛在 6.0 ~ 7.5 区间，表明 `kl_coef=0.02` 在充分释放模型读图与实体提取潜能的同时有效遏制了策略偏移，保障验证集指标持续稳步提升。
- 训练记录：`grpo_history.json`（每步含 `kl / loss / policy_loss / mean_reward / ocr_condition / skipped_groups`）；日志：`logs/train_grpo_ug_mixed_300step.log`。

---

## ⑥ 项目目录与一键复现命令

### 目录结构

```
.
├── oqpf/
│   ├── ocr_context.py                 # OCRContextGatedModule：双质量头 + 自注意力 + 跨模态检索 + 零初始化门控
│   ├── ocr_features.py                # CLIP 画布几何、Laplacian 清晰度、退化条件工具
│   └── __init__.py
├── tinyllava/
│   ├── model/
│   │   ├── connector/ocr_projector.py # 注册名 ocr_context：OCR 区域上下文连接器
│   │   ├── connector/mlp_ocr.py       # 注册名 mlp_ocr：MLP 基线
│   │   ├── modeling_tinyllava.py      # OCR 输入透传、辅助质量损失、场景统计、动态剪枝
│   │   └── configuration_tinyllava.py # ocr_embed_dim=2048 / ocr_cross_use_rgb_llm=False 等配置
│   ├── data/
│   │   ├── dataset_ocr.py             # LazySupervisedOCRDDataset + 动态 M padding collator
│   │   └── ...
│   ├── train/train.py                 # SFT 训练入口
│   └── utils/arguments.py             # ModelArguments / DataArguments / TrainingArguments
├── scripts/
│   ├── prepare_ocr_features.py        # 离线生成 OCR 特征包（四种退化条件）
│   ├── convert_ocr_embeds_to_qwen.py  # 将 OCR 文本转为 Qwen 原生 2048-d embed_tokens 均值池化特征
│   ├── eval_scanqa_robustness.py      # 四工况 EM@1 / Substring / ANLS / BLEU-4 评测
│   ├── train_grpo.py                  # UG-GRPO：奖励 + 零显存 KL + 动态重采样 + mixed 工况
│   ├── merge_lora_checkpoint.py       # 合并 LoRA adapter（自动识别 full / language_model 作用域）
│   ├── benchmark_serving.py           # Table 1 / Table 2 推理与鲁棒性基准
│   ├── test_ocr_context_unit.py       # 单元测试（门控/残差/坐标系/消融开关）
│   ├── test_vlm_e2e_smoke.py          # 连接器前向/反向 smoke test
│   ├── test_train_eval_smoke.py       # 数据 → Trainer → eval 闭环 smoke test
│   └── test_grpo_serving_smoke.py     # 奖励 / 剪枝 / LoRA GRPO / 表格 smoke test
├── assets/
│   ├── demo_case1.png                 # 三联可解释性案例 1
│   ├── demo_case2.png                 # 三联可解释性案例 2
│   ├── robustness_and_gate.png        # 四工况性能 + 门控阶梯图
│   ├── grpo_reward_curve.png          # GRPO-300 奖励曲线
│   └── grpo_kl_curve.png              # GRPO-300 KL 曲线
├── data/                              # 本地/服务器数据目录（不入库）
├── logs/                              # 训练与评测日志（不入库）
├── requirements_ext.txt
└── README.md
```

> 服务器工作目录：`/root/qav3d`；模型权重：`/root/models/Qwen2.5-3B-Instruct`、`/root/models/clip-vit-large-patch14-336`、`/root/models/pretrain_connector.bin`；数据：`/root/qav3d/data/textvqa_raw`、`/root/qav3d/data/textvqa_ocr_qwen_embed`；权重检查点：`/root/qav3d/checkpoints`。

### 环境

```bash
conda activate py310                       # Python 3.10
# torch 2.6.0+cu126 / transformers 4.40.1 / peft 0.10.0 / deepspeed 0.20.2
pip install -e .
```

> Python 3.11+ 下 `tinyllava.data.template` 可能因 `StringFormatter` 默认值报错，建议固定 Python 3.10。

### 一键复现（单卡 RTX 3090 24GB 路径）

```bash
export ROOT=/root/qav3d
export PY=/usr/local/miniconda3/envs/py310/bin/python
cd $ROOT

# 0) OCR 文本 → Qwen 原生 2048-d 特征包（保留 clean/drop/corrupt/empty 四种工况）
$PY scripts/convert_ocr_embeds_to_qwen.py \
  --src_dir $ROOT/data/textvqa_ocr_full \
  --dst_dir $ROOT/data/textvqa_ocr_qwen_embed \
  --qwen_model /root/models/Qwen2.5-3B-Instruct \
  --raw_ocr_json $ROOT/data/textvqa_raw/textvqa_val_full.json

# 1) SFT：冻结 vision_tower + rgb_llm_proj，训练 OCR 分支 + LoRA（核心超参）
deepspeed --include localhost:0 tinyllava/train/train.py \
  --deepspeed scripts/zero2.json \
  --model_name_or_path /root/models/Qwen2.5-3B-Instruct \
  --vision_tower /root/models/clip-vit-large-patch14-336 \
  --connector_type ocr_context \
  --pretrained_rgb_connector_path /root/models/pretrain_connector.bin \
  --freeze_rgb_llm_proj True \
  --tune_type_vision_tower frozen \
  --tune_type_llm lora --training_recipe lora \
  --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
  --tune_type_connector full \
  --ocr_embed_dim 2048 --ocr_vis_stat_dim 2 --ocr_hidden_dim 256 \
  --ocr_num_heads 4 --ocr_grid_size 24,24 \
  --data_path $ROOT/data/textvqa_ocr_qwen_embed/scanqa_train_mixed.json \
  --image_folder $ROOT/data/textvqa_raw \
  --ocr_feat_root $ROOT/data/textvqa_ocr_qwen_embed \
  --is_ocr True --image_aspect_ratio pad --conv_version qwen2_instruct \
  --tokenizer_use_fast False --model_max_length 1024 \
  --bf16 True --num_train_epochs 3 \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 4 \
  --learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0.03 \
  --gradient_checkpointing True \
  --output_dir $ROOT/checkpoints/qav3d-qwen-embed-ocr-context-3ep
# 按仓库脚本合并 SFT LoRA/connector 为 SFT baseline:
#   $ROOT/checkpoints/qav3d-qwen-embed-ocr-context-3ep-merged

# 2) UG-GRPO 正式 300 步（四工况混合 + KL 0.02 + DAPO 动态采样）
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
$PY -u scripts/train_grpo.py \
  --model_path $ROOT/checkpoints/qav3d-qwen-embed-ocr-context-3ep-merged \
  --data_path $ROOT/data/textvqa_ocr_qwen_embed/scanqa_train_mixed.json \
  --image_folder $ROOT/data/textvqa_raw \
  --ocr_feat_root $ROOT/data/textvqa_ocr_qwen_embed \
  --ocr_condition mixed --image_aspect_ratio pad --conv_version qwen2_instruct \
  --dtype bfloat16 --max_samples 1024 --max_steps 300 --num_generations 4 \
  --max_new_tokens 16 --temperature 1.0 --top_p 0.95 \
  --lora_r 16 --lora_alpha 32 --lora_dropout 0.0 --lr 5e-5 \
  --kl_coef 0.02 --max_consecutive_skips 10 --device cuda \
  --output_dir $ROOT/checkpoints/qav3d-qwen-embed-ocr-context-3ep-uggrpo-300step \
  --backend self

# 3) 合并 GRPO LoRA 到 SFT baseline
$PY scripts/merge_lora_checkpoint.py \
  --base_checkpoint $ROOT/checkpoints/qav3d-qwen-embed-ocr-context-3ep-merged \
  --lora_checkpoint $ROOT/checkpoints/qav3d-qwen-embed-ocr-context-3ep-uggrpo-300step \
  --output_dir $ROOT/checkpoints/qav3d-qwen-embed-ocr-context-3ep-uggrpo-300step-merged \
  --dtype bfloat16

# 4) 全量 819 × 4 工况评测
$PY -u scripts/eval_scanqa_robustness.py \
  --model_path $ROOT/checkpoints/qav3d-qwen-embed-ocr-context-3ep-uggrpo-300step-merged \
  --data_path $ROOT/data/textvqa_ocr_qwen_embed/scanqa_val.json \
  --ocr_feat_root $ROOT/data/textvqa_ocr_qwen_embed \
  --image_folder $ROOT/data/textvqa_raw \
  --image_aspect_ratio pad --conv_version qwen2_instruct --dtype bfloat16 \
  --max_samples 1000 --max_new_tokens 32 \
  --output_md $ROOT/logs/eval_grpo_300step_robustness.md \
  --dump_predictions $ROOT/logs/eval_grpo_300step_predictions.json
```

### 离线回归测试

```bash
$PY scripts/test_ocr_context_unit.py
$PY scripts/test_vlm_e2e_smoke.py
$PY scripts/test_train_eval_smoke.py
$PY scripts/test_grpo_serving_smoke.py
```

全部测试可在 CPU 上离线运行（不下载 Hub 模型，缺失的可选依赖会被 stub）。

---

## Acknowledgements

- Base framework: [TinyLLaVA Factory](https://github.com/TinyLLaVA/TinyLLaVA_Factory) (Apache-2.0).
- Earlier 3D operator research codebase: [OQPF](https://github.com/chackchang/OQPF).

Licensed under Apache-2.0, inherited from TinyLLaVA Factory.
