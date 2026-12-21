"""Local end-to-end smoke test: dummy OCR ScanQA data -> Trainer -> eval.

Runs the *real* TinyLLaVA training loop (``LLaVATrainer``) for two steps on
synthetic OCR samples produced by ``prepare_ocr_features.py --dummy_mode``
with the OCR dataset/collator, saves a tiny checkpoint, then evaluates it with
``eval_scanqa_robustness.py`` on all OCR conditions (including ``empty`` /
``M=0``).

Everything is CPU-only and offline; the working directory is removed on exit
(use ``--keep`` to inspect it).

    python scripts/test_train_eval_smoke.py
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import _tiny_fixture as fx  # noqa: E402  (must come before tinyllava imports)

PROJECT_ROOT = fx.PROJECT_ROOT
sys.path.insert(0, str(PROJECT_ROOT))

import eval_scanqa_robustness as ev  # noqa: E402
import prepare_ocr_features as prep  # noqa: E402
from tinyllava.data.dataset import make_supervised_data_module  # noqa: E402
from tinyllava.data.dataset_ocr import OCR_FLOAT_KEYS  # noqa: E402
from tinyllava.train.tinyllava_trainer import LLaVATrainer  # noqa: E402
from tinyllava.utils.arguments import TrainingArguments  # noqa: E402

GRID = (8, 8)
OCR_DIM = fx.OCR_EMBED_DIM
IGNORE_INDEX = -100


def make_data_args(data_dir, data_path, conv_version="qwen2_instruct", condition="clean"):
    return SimpleNamespace(
        data_path=data_path,
        image_folder=data_dir,
        image_aspect_ratio="square",
        image_processor=fx._DummyImageProcessor(),
        is_multimodal=True,
        conv_version=conv_version,
        is_ocr=True,
        ocr_feat_root=data_dir,
        ocr_condition=condition,
        ocr_embed_dim=OCR_DIM,
        ocr_vis_stat_dim=fx.OCR_VIS_STAT_DIM,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--max_steps", type=int, default=2)
    args_cli = parser.parse_args()

    workdir = tempfile.mkdtemp(prefix="qav3d_ocr_smoke_")
    data_dir = os.path.join(workdir, "data")
    print(f"[smoke] workdir: {workdir}")
    try:
        # ------------------------------------------------------------------
        # 1. Dummy OCR data (10 train / 4 eval, all 4 conditions each).
        #    Dummy M pattern is (3, 0, 2, 1) -> includes M=0 samples.
        # ------------------------------------------------------------------
        prep.main(
            [
                "--dummy_mode",
                "--output_dir", data_dir,
                "--dummy_train_samples", "10",
                "--dummy_eval_samples", "4",
                "--dummy_image_size", "32",
                "--img_size", "32",
                "--ocr_embed_dim", str(OCR_DIM),
                "--seed", "0",
            ]
        )
        train_json = os.path.join(data_dir, "scanqa_train.json")
        eval_json = os.path.join(data_dir, "scanqa_eval.json")
        assert os.path.isfile(train_json) and os.path.isfile(eval_json)
        with open(eval_json, encoding="utf-8") as f:
            assert len(json.load(f)) == 4
        print("[smoke] dummy OCR data ready")

        # ------------------------------------------------------------------
        # 2. Tiny model + OCR dataset/collator (variable M in one batch).
        # ------------------------------------------------------------------
        model = fx.build_tiny_model("ocr_context", grid_size=GRID)
        tokenizer = model.tokenizer
        data_args = make_data_args(data_dir, train_json)
        data_module = make_supervised_data_module(tokenizer, data_args)
        dataset = data_module["train_dataset"]
        collator = data_module["data_collator"]

        item = dataset[0]
        for key in ("ocr_embeds", "ocr_boxes", "ocr_conf", "ocr_vis_stats",
                    "ocr_mask", "ocr_quality_target", "ocr_quality_mask",
                    "ocr_vis_target"):
            assert key in item, f"dataset missing {key}"
        assert item["ocr_embeds"].shape == (3, OCR_DIM), item["ocr_embeds"].shape
        assert item["ocr_boxes"].shape == (3, 4)
        assert item["ocr_vis_stats"].shape == (3, fx.OCR_VIS_STAT_DIM)
        assert bool(item["ocr_mask"].any())
        assert bool(item["ocr_quality_mask"].any())
        assert bool((item["labels"] != IGNORE_INDEX).any()), "all labels masked"

        # sample 0 has M=3, sample 1 has M=0 -> padded batch with row1 masked.
        batch = collator([dataset[0], dataset[1]])
        assert batch["ocr_embeds"].shape == (2, 3, OCR_DIM), batch["ocr_embeds"].shape
        assert batch["ocr_mask"].shape == (2, 3)
        assert bool(batch["ocr_mask"][0].all())
        assert not bool(batch["ocr_mask"][1].any())
        assert batch["images"].shape[0] == 2
        print(
            f"[smoke] batch: input_ids={tuple(batch['input_ids'].shape)} "
            f"ocr_embeds={tuple(batch['ocr_embeds'].shape)} "
            f"ocr_mask={batch['ocr_mask'].tolist()}"
        )

        # Empty condition: every sample has M=0 and must stay finite.
        empty_ds = type(dataset)(
            data_path=train_json, tokenizer=tokenizer,
            data_args=make_data_args(data_dir, train_json, condition="empty"),
        )
        empty_batch = collator([empty_ds[0], empty_ds[1]])
        assert empty_batch["ocr_embeds"].shape == (2, 0, OCR_DIM), empty_batch["ocr_embeds"].shape
        assert empty_batch["ocr_mask"].shape == (2, 0)
        model.eval()
        with torch.no_grad():
            out_empty = model(**empty_batch)
        assert torch.isfinite(out_empty.loss)
        assert model.last_uncertainty_stats["w_ocr_mean"] == 0.0
        assert model.last_uncertainty_stats["uncertainty_mean"] == 1.0
        assert model.last_prune_stats["image_tokens_before"] == 2 * 64
        assert model.last_prune_stats["image_tokens_after"] == 2 * 64
        assert model.last_ocr_losses == {}
        model.train()
        print("[smoke] empty condition (M=0) forward ok")

        # ------------------------------------------------------------------
        # 3. Two real Trainer steps.
        # ------------------------------------------------------------------
        train_args = TrainingArguments(
            output_dir=os.path.join(workdir, "train_out"),
            max_steps=args_cli.max_steps,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            logging_steps=1,
            save_strategy="no",
            evaluation_strategy="no",
            report_to=[],
            use_cpu=True,
            remove_unused_columns=False,
            dataloader_num_workers=0,
            learning_rate=1e-3,
            warmup_steps=0,
            weight_decay=0.0,
            seed=0,
            data_seed=0,
            fp16=False,
            bf16=False,
            disable_tqdm=True,
            log_level="error",
        )
        trainer = LLaVATrainer(
            model=model,
            tokenizer=tokenizer,
            args=train_args,
            **data_module,
        )
        trainer.train()
        assert trainer.state.global_step == args_cli.max_steps, trainer.state.global_step
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
        assert losses and all(torch.isfinite(torch.tensor(x)) for x in losses)
        print(
            f"[smoke] trained {trainer.state.global_step} steps "
            f"(last loss={losses[-1] if losses else None})"
        )

        # ------------------------------------------------------------------
        # 4. Save a checkpoint and run the robustness eval on all conditions.
        # ------------------------------------------------------------------
        ckpt = os.path.join(workdir, "ckpt")
        os.makedirs(ckpt, exist_ok=True)
        model.config.save_pretrained(ckpt)
        torch.save(
            {k: v.detach().cpu() for k, v in model.state_dict().items()},
            os.path.join(ckpt, "pytorch_model.bin"),
        )

        eval_args = SimpleNamespace(
            model_path=ckpt,
            data_path=eval_json,
            image_folder=data_dir,
            ocr_feat_root=data_dir,
            ocr_embed_dim=OCR_DIM,
            ocr_vis_stat_dim=fx.OCR_VIS_STAT_DIM,
            image_aspect_ratio="square",
            ocr_condition="clean",
            conditions=list(ev.CONDITIONS),
            conv_version="qwen2_instruct",
            max_samples=2,
            max_new_tokens=4,
            device="cpu",
            output_md=os.path.join(workdir, "eval.md"),
            dump_predictions=os.path.join(workdir, "preds.json"),
        )
        rows, predictions = ev.run_eval(eval_args)
        assert len(rows) == len(ev.CONDITIONS)
        assert set(predictions) == set(ev.CONDITIONS)
        assert os.path.isfile(eval_args.output_md)
        for row in rows:
            assert 0.0 <= row["em"] <= 1.0
            assert 0.0 <= row["bleu4"] <= 1.0
            assert 0.0 <= row["w_ocr_mean"] <= 1.0, row
        print("[smoke] eval markdown:\n" + Path(eval_args.output_md).read_text())

        # ------------------------------------------------------------------
        # 5. 2D-only sample (no ocr_feat_path) -> M=0 placeholders; mlp_ocr
        #    ablation consumes the same OCR batch with CE-only loss.
        # ------------------------------------------------------------------
        with open(train_json, encoding="utf-8") as f:
            entries = json.load(f)
        entry_2d = dict(entries[0])
        entry_2d.pop("ocr_feat_path", None)
        path_2d = os.path.join(data_dir, "scanqa_2d.json")
        with open(path_2d, "w", encoding="utf-8") as f:
            json.dump([entry_2d], f)

        ds_2d = type(dataset)(
            data_path=path_2d,
            tokenizer=tokenizer,
            data_args=make_data_args(data_dir, path_2d),
        )
        item_2d = ds_2d[0]
        assert item_2d["ocr_embeds"].shape == (0, OCR_DIM)
        batch_2d = collator([ds_2d[0]])
        assert batch_2d["ocr_embeds"].shape == (1, 0, OCR_DIM)
        assert batch_2d["ocr_mask"].shape == (1, 0)
        with torch.no_grad():
            model.eval()
            out_2d = model(**batch_2d)
        assert torch.isfinite(out_2d.loss)
        assert model.last_ocr_losses == {}
        assert model.last_uncertainty_stats["uncertainty_mean"] == 1.0
        print("[smoke] 2D-only sample (no OCR pack) stays finite")

        model_mlp = fx.build_tiny_model("mlp_ocr", grid_size=GRID)
        assert model_mlp._supports_ocr()
        with torch.no_grad():
            model_mlp.eval()
            out_mlp = model_mlp(**batch)
        assert torch.isfinite(out_mlp.loss)
        assert model_mlp.last_ocr_losses == {}
        print("[smoke] mlp_ocr ablation forward ok (CE-only loss)")

        print("\nSMOKE TEST PASSED")
    finally:
        if args_cli.keep:
            print(f"[smoke] kept workdir: {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
