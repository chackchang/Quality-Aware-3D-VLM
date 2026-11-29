"""Local end-to-end smoke test: dummy ScanQA data -> Trainer -> robustness eval.

Runs the *real* TinyLLaVA training loop (``LLaVATrainer``) for two steps on
synthetic ScanQA samples produced by ``prepare_scanqa_features.py --dummy_mode``
with the 3D dataset/collator, saves a tiny checkpoint, then evaluates it with
``eval_scanqa_robustness.py`` on all three degradation conditions.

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
import prepare_scanqa_features as prep  # noqa: E402
from tinyllava.data.dataset import make_supervised_data_module  # noqa: E402
from tinyllava.train.tinyllava_trainer import LLaVATrainer  # noqa: E402
from tinyllava.utils.arguments import TrainingArguments  # noqa: E402

GRID = (8, 8)
POINT_DIM = 64
IGNORE_INDEX = -100


def make_data_args(data_dir, data_path, conv_version="qwen2_instruct"):
    return SimpleNamespace(
        data_path=data_path,
        image_folder=data_dir,
        image_aspect_ratio="square",
        image_processor=fx._DummyImageProcessor(),
        is_multimodal=True,
        conv_version=conv_version,
        is_3d=True,
        point_feat_root=data_dir,
        point_condition="clean",
        point_grid_size=f"{GRID[0]},{GRID[1]}",
        point_feature_dim=POINT_DIM,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--max_steps", type=int, default=2)
    args_cli = parser.parse_args()

    workdir = tempfile.mkdtemp(prefix="qav3d_smoke_")
    data_dir = os.path.join(workdir, "data")
    print(f"[smoke] workdir: {workdir}")
    try:
        # ------------------------------------------------------------------
        # 1. Dummy ScanQA data (10 train / 4 eval, 3 conditions each).
        # ------------------------------------------------------------------
        prep.main(
            [
                "--dummy_mode",
                "--output_dir", data_dir,
                "--dummy_train_samples", "10",
                "--dummy_eval_samples", "4",
                "--dummy_image_size", "32",
                "--grid_size", str(GRID[0]),
                "--point_dim", str(POINT_DIM),
                "--seed", "0",
            ]
        )
        train_json = os.path.join(data_dir, "scanqa_train.json")
        eval_json = os.path.join(data_dir, "scanqa_eval.json")
        assert os.path.isfile(train_json) and os.path.isfile(eval_json)
        with open(eval_json, encoding="utf-8") as f:
            assert len(json.load(f)) == 4
        print("[smoke] dummy data ready")

        # ------------------------------------------------------------------
        # 2. Tiny model + 3D dataset/collator.
        # ------------------------------------------------------------------
        model = fx.build_tiny_model(
            "oqpf_gpoe", grid_size=GRID, point_dim=POINT_DIM
        )
        tokenizer = model.tokenizer
        data_args = make_data_args(data_dir, train_json)
        data_module = make_supervised_data_module(tokenizer, data_args)
        dataset = data_module["train_dataset"]
        collator = data_module["data_collator"]

        item = dataset[0]
        for key in ("pt_tokens", "patch_coords", "token_mask", "token_has_point", "s_P"):
            assert key in item, f"dataset missing {key}"
        assert item["pt_tokens"].shape == (GRID[0] * GRID[1], POINT_DIM)
        assert bool(item["token_has_point"].any()), "no point tokens in dummy sample"
        assert bool((item["labels"] != IGNORE_INDEX).any()), "all labels masked"
        batch = collator([dataset[0], dataset[1]])
        assert batch["pt_tokens"].shape[0] == 2
        assert batch["images"].shape[0] == 2
        print(
            f"[smoke] batch: input_ids={tuple(batch['input_ids'].shape)} "
            f"pt_tokens={tuple(batch['pt_tokens'].shape)}"
        )

        # Grid-level degradation operators (used for feature-space ablations).
        from oqpf.degradation_3d import (
            apply_gaussian_noise,
            apply_random_dropout,
            apply_spatial_hole,
        )

        pt_grid = item["pt_tokens"]
        has_grid = item["token_has_point"]
        _, has_dropped = apply_random_dropout(
            pt_tokens=pt_grid, token_has_point=has_grid, drop_ratio=0.5
        )
        assert 0 < int(has_dropped.sum()) < int(has_grid.sum())
        _, has_hole = apply_spatial_hole(
            pt_tokens=pt_grid,
            token_has_point=has_grid,
            hole_ratio=0.25,
            grid_size=GRID,
        )
        assert int(has_hole.sum()) < int(has_grid.sum())
        pt_noisy, has_noisy = apply_gaussian_noise(
            pt_tokens=pt_grid, token_has_point=has_grid, std=0.01
        )
        assert pt_noisy.shape == pt_grid.shape
        assert torch.equal(has_noisy, has_grid)
        print("[smoke] grid-level degradation operators ok")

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
            point_feat_root=data_dir,
            point_grid_size=f"{GRID[0]},{GRID[1]}",
            point_feature_dim=POINT_DIM,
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
            assert 0.0 <= row["w_P_mean"] <= 1.0
        print("[smoke] eval markdown:\n" + Path(eval_args.output_md).read_text())

        # ------------------------------------------------------------------
        # 5. Backward compatibility: 2D-only sample drops the 3D keys, and the
        #    mlp_3d ablation connector consumes the same inputs.
        # ------------------------------------------------------------------
        with open(train_json, encoding="utf-8") as f:
            entries = json.load(f)
        entry_2d = dict(entries[0])
        entry_2d.pop("point_feat_path", None)
        entry_2d["conversations"] = entry_2d["conversations"]
        path_2d = os.path.join(data_dir, "scanqa_2d.json")
        with open(path_2d, "w", encoding="utf-8") as f:
            json.dump([entry_2d], f)

        ds_2d = type(dataset)(
            data_path=path_2d,
            tokenizer=tokenizer,
            data_args=make_data_args(data_dir, path_2d),
        )
        batch_2d = collator([ds_2d[0]])
        assert "pt_tokens" not in batch_2d, "2D-only batch must not carry 3D keys"
        with torch.no_grad():
            model.eval()
            out_2d = model(**batch_2d)
        assert torch.isfinite(out_2d.loss)
        print("[smoke] 2D-only batch stays on the original path")

        model_mlp = fx.build_tiny_model(
            "mlp_3d", grid_size=GRID, point_dim=POINT_DIM
        )
        assert model_mlp._supports_3d()
        batch_3d = collator([dataset[0], dataset[1]])
        with torch.no_grad():
            model_mlp.eval()
            out_mlp = model_mlp(**batch_3d)
        assert torch.isfinite(out_mlp.loss)
        assert model_mlp.last_oqpf_losses == {}
        print("[smoke] mlp_3d ablation forward ok (CE-only loss)")

        print("\nSMOKE TEST PASSED")
    finally:
        if args_cli.keep:
            print(f"[smoke] kept workdir: {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()