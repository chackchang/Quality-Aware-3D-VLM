"""Validate the offline OCR feature pipeline on prepared TextVQA sample packs.

Checks (all offline):

1. Metadata and file completeness (``meta.json`` + 4 condition ``.pt`` files per
   sample).
2. Tensor physical values and degradation distribution (L2 norm of embeddings,
   visual stats/targets in ``[0, 1]`` and non-zero, clean vs
   ``ocr_corrupt_50`` quality/confidence/mask, condition M statistics).
3. Real ``LazySupervisedOCRDDataset`` + ``DataCollatorForOCRSVDDataset`` loading
   and variable-length batch collation including ``M=0`` samples.
4. Visual-coordinate alignment debug images built with
   ``build_canvas_image`` + ``boxes_to_canvas``.

Usage::

    python scripts/validate_ocr_pipeline.py \
        --raw_json data/textvqa_raw/textvqa_val_50.json \
        --image_folder data/textvqa_raw \
        --output_dir data/textvqa_ocr_50 \
        --img_size 336 --image_aspect_ratio pad
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageOps  # noqa: E402

import _tiny_fixture as fx  # noqa: E402  (stubs optional deepspeed/peft)

PROJECT_ROOT = fx.PROJECT_ROOT
sys.path.insert(0, str(PROJECT_ROOT))

from oqpf.ocr_features import (  # noqa: E402
    OCR_CONDITIONS,
    boxes_to_canvas,
    build_canvas_image,
    image_geometry,
)
from tinyllava.data.dataset_ocr import (  # noqa: E402
    DataCollatorForOCRSVDDataset,
    LazySupervisedOCRDDataset,
    OCR_FLOAT_KEYS,
    load_ocr_feature_pack,
)
import prepare_ocr_features as prep  # noqa: E402


def _stats(x: torch.Tensor):
    x = x.detach().float().reshape(-1)
    if x.numel() == 0:
        return None
    return {
        "count": int(x.numel()),
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
        "median": float(x.median()),
    }


def _make_clip_processor(img_size: int):
    from transformers import CLIPImageProcessor

    return CLIPImageProcessor(
        do_resize=True,
        size={"shortest_edge": int(img_size)},
        do_center_crop=True,
        crop_size={"height": int(img_size), "width": int(img_size)},
        do_rescale=True,
        rescale_factor=1.0 / 255.0,
        do_normalize=True,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
        image_std=[0.26862954, 0.26130258, 0.27577711],
        do_convert_rgb=True,
    )


def _data_args(data_path, image_folder, processor, condition, img_size, feat_root):
    return SimpleNamespace(
        data_path=data_path,
        image_folder=image_folder,
        image_aspect_ratio="pad",
        image_processor=processor,
        is_multimodal=True,
        conv_version="qwen2_instruct",
        is_ocr=True,
        ocr_feat_root=str(feat_root),
        ocr_condition=condition,
        ocr_embed_dim=384,
        ocr_vis_stat_dim=2,
    )


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--raw_json", default="data/textvqa_raw/textvqa_val_50.json")
    p.add_argument("--image_folder", default="data/textvqa_raw")
    p.add_argument("--output_dir", default="data/textvqa_ocr_50")
    p.add_argument("--img_size", type=int, default=336)
    p.add_argument("--image_aspect_ratio", default="pad")
    p.add_argument("--debug_count", type=int, default=2)
    p.add_argument("--dataset_sample_limit", type=int, default=0,
                   help="If >0, load at most this many samples per condition in "
                        "the Dataset/Collator check (all packs are still checked "
                        "in the completeness/tensor sections).")
    args = p.parse_args(argv)

    out_dir = Path(args.output_dir)
    checks = {}
    report = {}

    # ==================================================================
    # 1. Metadata & file completeness
    # ==================================================================
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    entries = json.loads(
        (out_dir / "scanqa_features.json").read_text(encoding="utf-8")
    )
    raw_records = json.loads(Path(args.raw_json).read_text(encoding="utf-8"))

    meta_ok = (
        int(meta["img_size"]) == int(args.img_size)
        and meta["image_aspect_ratio"] == args.image_aspect_ratio
        and int(meta["ocr_embed_dim"]) == 384
        and list(meta["conditions"]) == list(OCR_CONDITIONS)
    )
    checks["meta_matches"] = bool(meta_ok)

    missing_files = []
    bad_meta = []
    per_cond_m = {c: [] for c in OCR_CONDITIONS}
    clean_has_ocr = 0
    clean_no_ocr = 0
    loaded_packs = {}
    for entry in entries:
        sid = entry["id"]
        paths = entry.get("ocr_feat_path", {})
        loaded_packs[sid] = {}
        for cond in OCR_CONDITIONS:
            rel = paths.get(cond)
            fpath = out_dir / rel if rel else None
            if fpath is None or not fpath.is_file():
                missing_files.append(f"{sid}:{cond}")
                continue
            pack = load_ocr_feature_pack(str(fpath))
            loaded_packs[sid][cond] = pack
            m = int(pack["ocr_embeds"].shape[0])
            per_cond_m[cond].append(m)
            tm = pack.get("ocr_transform_meta") or {}
            if (
                tm.get("aspect_ratio") != args.image_aspect_ratio
                or int(tm.get("canvas_h", -1)) != int(args.img_size)
                or int(tm.get("canvas_w", -1)) != int(args.img_size)
            ):
                bad_meta.append(f"{sid}:{cond}:{tm}")
        if "clean" in loaded_packs[sid]:
            if loaded_packs[sid]["clean"]["ocr_embeds"].shape[0] > 0:
                clean_has_ocr += 1
            else:
                clean_no_ocr += 1

    pt_files = sorted((out_dir / "features").glob("*.pt"))
    expected_pt = len(entries) * len(OCR_CONDITIONS)
    checks["all_4_condition_pt_exist"] = (
        not missing_files and len(pt_files) == expected_pt
    )
    checks["all_pack_transform_meta_ok"] = not bad_meta
    cond_m_summary = {}
    for cond in OCR_CONDITIONS:
        ms = per_cond_m[cond]
        cond_m_summary[cond] = {
            "n_samples": len(ms),
            "n_nonempty": int(sum(m > 0 for m in ms)),
            "n_empty": int(sum(m == 0 for m in ms)),
            "M_min": int(min(ms)) if ms else None,
            "M_max": int(max(ms)) if ms else None,
            "M_mean": float(sum(ms) / len(ms)) if ms else None,
            "total_boxes": int(sum(ms)),
        }
    report["completeness"] = {
        "meta": meta,
        "meta_ok": bool(meta_ok),
        "expected_pt_files": expected_pt,
        "found_pt_files": len(pt_files),
        "missing_files": missing_files,
        "bad_transform_meta": bad_meta,
        "clean_samples_with_ocr": clean_has_ocr,
        "clean_samples_without_ocr": clean_no_ocr,
        "condition_M_summary": cond_m_summary,
    }

    # ==================================================================
    # 2. Tensor physical checks & degradation distribution
    # ==================================================================
    clean_embeds = []
    all_nonempty_embeds = []
    vis_stats_all = []
    vis_target_all = []
    target_consistency = []
    clean_minus_one_epsilon = 1e-6

    for sid, packs in loaded_packs.items():
        for cond, pack in packs.items():
            if pack["ocr_embeds"].shape[0] == 0:
                continue
            norms = pack["ocr_embeds"].float().norm(dim=-1)
            all_nonempty_embeds.append(norms)
        pack = packs.get("clean")
        if pack is not None and pack["ocr_embeds"].shape[0] > 0:
            clean_embeds.append(pack["ocr_embeds"].float().norm(dim=-1))
            vis_stats_all.append(pack["ocr_vis_stats"].float())
            vis_target_all.append(pack["ocr_vis_target"].float())
            # local_visual_stats sets s_vis = 0.5 * (h_norm + lap_norm),
            # which equals mean over the two stat channels.
            expected_t = pack["ocr_vis_stats"].float().mean(dim=-1, keepdim=True)
            target_consistency.append((pack["ocr_vis_target"].float() - expected_t).abs().max())

    clean_norms = torch.cat(clean_embeds)
    all_norms = torch.cat(all_nonempty_embeds)
    vis_stats = torch.cat(vis_stats_all)
    vis_target = torch.cat(vis_target_all)
    max_target_err = float(torch.stack(target_consistency).max())

    h_norm = vis_stats[:, 0]
    lap_norm = vis_stats[:, 1]
    h_px = torch.expm1(h_norm * math.log1p(float(args.img_size)))
    lap_var = torch.expm1(lap_norm * math.log1p(500.0))

    in_range_stats = bool(
        (vis_stats >= 0).all() and (vis_stats <= 1).all()
        and (vis_target >= 0).all() and (vis_target <= 1).all()
    )
    not_all_zero = bool(
        (vis_stats.abs().sum() > 0) and (vis_target.abs().sum() > 0)
    )
    checks["embeds_l2_norm_unit"] = bool(
        torch.allclose(clean_norms, torch.ones_like(clean_norms), atol=1e-4)
    )
    checks["all_condition_embeds_unit_norm"] = bool(
        torch.allclose(all_norms, torch.ones_like(all_norms), atol=1e-4)
    )
    checks["vis_stats_and_target_in_0_1"] = in_range_stats
    checks["vis_stats_and_target_nonzero"] = not_all_zero
    checks["vis_target_equals_mean_stats"] = max_target_err < 1e-5

    # Clean vs corrupt_50 per-sample comparison.
    compared_samples = 0
    boxes_total = 0
    corrupt_boxes = 0
    clean_conf_drop = 0
    clean_q_drop = 0
    mask_checks = True
    mask_true_clean = 0
    mask_true_corrupt = 0
    clean_q_values = []
    corrupt_q_values = []
    clean_conf_values = []
    corrupt_conf_values = []
    drop_info = []
    for sid, packs in loaded_packs.items():
        pc = packs.get("clean")
        pg = packs.get("ocr_corrupt_50")
        pd = packs.get("ocr_drop_50")
        if pc is None or pg is None:
            mask_checks = False
            continue
        mc = int(pc["ocr_embeds"].shape[0])
        mg = int(pg["ocr_embeds"].shape[0])
        if mc != mg:
            mask_checks = False
        if pd is not None:
            drop_info.append((mc, int(pd["ocr_embeds"].shape[0])))
        if mc == 0:
            continue
        compared_samples += 1
        boxes_total += mc
        clean_q = pc["ocr_quality_target"].float().reshape(-1)
        cor_q = pg["ocr_quality_target"].float().reshape(-1)
        clean_conf = pc["ocr_conf"].float().reshape(-1)
        cor_conf = pg["ocr_conf"].float().reshape(-1)
        clean_q_values.append(clean_q)
        corrupt_q_values.append(cor_q)
        clean_conf_values.append(clean_conf)
        corrupt_conf_values.append(cor_conf)
        c_mask = pc["ocr_quality_mask"].bool().reshape(-1)
        g_mask = pg["ocr_quality_mask"].bool().reshape(-1)
        if not torch.equal(c_mask, g_mask):
            mask_checks = False
        mask_true_clean += int(c_mask.sum())
        mask_true_corrupt += int(g_mask.sum())
        # Boxes modified by make_condition_pack have conf*0.2 and q_target*0.1.
        # Negative (s_ocr=0) boxes stay at 0.0 after corruption too.
        conf_drop = cor_conf < (clean_conf * 0.5 + 1e-6)
        q_drop = (clean_q > 0.5) & (cor_q < (clean_q * 0.5 + 1e-6))
        clean_conf_drop += int(conf_drop.sum())
        clean_q_drop += int(q_drop.sum())
        corrupt_boxes += int(conf_drop.sum())
        expected_q = torch.where(conf_drop, clean_q * 0.1, clean_q)
        expected_conf = torch.where(conf_drop, clean_conf * 0.2, clean_conf)
        if not torch.allclose(cor_q, expected_q, atol=1e-6):
            mask_checks = False
        if not torch.allclose(cor_conf, expected_conf, atol=1e-6):
            mask_checks = False
        # Unmodified boxes must be identical.
        unchanged = ~conf_drop
        if unchanged.any():
            if not torch.equal(cor_q[unchanged], clean_q[unchanged]):
                mask_checks = False
            if not torch.equal(cor_conf[unchanged], clean_conf[unchanged]):
                mask_checks = False

    clean_q_all = torch.cat(clean_q_values)
    corrupt_q_all = torch.cat(corrupt_q_values)
    clean_zero_q = int((clean_q_all.abs() < 1e-6).sum())
    clean_one_q = int(((clean_q_all - 1.0).abs() < 1e-6).sum())
    clean_neg_mask_true = int(
        sum(
            int(
                (
                    packs["clean"]["ocr_quality_mask"].bool().reshape(-1)
                    & (packs["clean"]["ocr_quality_target"].float().reshape(-1) < 1e-6)
                ).sum()
            )
            for packs in loaded_packs.values()
            if "clean" in packs
        )
    )

    # Drop condition subset relation counts.
    drops = sum(mc - md for mc, md in drop_info)
    drop_frac = drops / float(boxes_total) if boxes_total else 0.0
    corrupt_frac = corrupt_boxes / float(boxes_total) if boxes_total else 0.0

    checks["corrupt_about_half_boxes"] = 0.35 <= corrupt_frac <= 0.65
    checks["corrupt_quality_mask_consistent"] = bool(mask_checks)
    checks["drop_about_half_boxes"] = 0.35 <= drop_frac <= 0.65
    checks["empty_all_M0"] = all(m == 0 for m in per_cond_m["empty"])
    checks["clean_quality_mask_valid"] = bool(
        mask_true_clean == boxes_total and mask_true_clean > 0
    )
    checks["corrupt_quality_mask_valid"] = bool(
        mask_true_corrupt == mask_true_clean and mask_true_corrupt > 0
    )
    checks["clean_has_both_quality_1_and_0"] = bool(
        clean_zero_q > 0 and clean_one_q > 0
    )
    checks["clean_quality_targets_are_0_or_1"] = bool(
        clean_zero_q + clean_one_q == boxes_total
    )

    report["tensors"] = {
        "clean_embed_L2_norm": _stats(clean_norms),
        "all_conditions_embed_L2_norm": _stats(all_norms),
        "embed_norm_max_abs_dev_from_1": float((clean_norms - 1.0).abs().max()),
        "vis_stats_channel0_height_norm": _stats(h_norm),
        "vis_stats_channel1_laplacian_norm": _stats(lap_norm),
        "vis_target_s_vis": _stats(vis_target),
        "vis_stats_nonzero_fraction": float((vis_stats.abs().sum(dim=-1) > 0).float().mean()),
        "effective_box_height_px": _stats(h_px),
        "laplacian_variance": _stats(lap_var),
        "vis_target_max_abs_err_vs_mean_stats": max_target_err,
        "clean_quality_distribution": {
            "boxes_total": boxes_total,
            "s_ocr_equals_1_count": clean_one_q,
            "s_ocr_equals_0_count": clean_zero_q,
            "s_ocr_equals_1_fraction": clean_one_q / float(boxes_total) if boxes_total else 0.0,
            "s_ocr_equals_0_fraction": clean_zero_q / float(boxes_total) if boxes_total else 0.0,
            "negative_boxes_quality_mask_true": clean_neg_mask_true,
        },
        "clean_vs_corrupt": {
            "samples_compared": compared_samples,
            "boxes_total": boxes_total,
            "corrupted_boxes_detected": corrupt_boxes,
            "corrupted_fraction": corrupt_frac,
            "conf_drop_boxes": clean_conf_drop,
            "quality_drop_boxes": clean_q_drop,
            "clean_quality_target": _stats(clean_q_all),
            "corrupt_quality_target": _stats(corrupt_q_all),
            "clean_conf": _stats(torch.cat(clean_conf_values)),
            "corrupt_conf": _stats(torch.cat(corrupt_conf_values)),
            "clean_quality_mask_true": mask_true_clean,
            "corrupt_quality_mask_true": mask_true_corrupt,
            "clean_quality_mask_true_fraction": mask_true_clean / float(boxes_total),
            "corrupt_samples_quality_mean": float(corrupt_q_all.mean()),
            "clean_samples_quality_mean": float(clean_q_all.mean()),
        },
        "drop_condition": {
            "clean_total_boxes": boxes_total,
            "dropped_boxes": drops,
            "kept_fraction": 1.0 - drop_frac,
        },
    }

    # ==================================================================
    # 3. Dataset + collator on real packs
    # ==================================================================
    processor = _make_clip_processor(args.img_size)
    tokenizer = fx._CharTokenizer()
    dataset_report = {}
    dataset_items = {}
    entry_id_to_index = {e["id"]: i for i, e in enumerate(entries)}
    for cond in OCR_CONDITIONS:
        data_args = _data_args(
            str(out_dir / "scanqa_features.json"),
            args.image_folder,
            processor,
            cond,
            args.img_size,
            out_dir,
        )
        ds = LazySupervisedOCRDDataset(
            data_path=str(out_dir / "scanqa_features.json"),
            tokenizer=tokenizer,
            data_args=data_args,
        )
        collator = DataCollatorForOCRSVDDataset(tokenizer=tokenizer)
        all_indices = list(range(len(ds)))
        if args.dataset_sample_limit > 0 and len(ds) > args.dataset_sample_limit:
            limit = args.dataset_sample_limit
            m_by_index = []
            for entry in entries:
                pack = loaded_packs.get(entry["id"], {}).get(cond)
                m_by_index.append(
                    int(pack["ocr_embeds"].shape[0]) if pack is not None else 0
                )
            zero_idx = [i for i, m in enumerate(m_by_index) if m == 0]
            nonzero_idx = sorted(
                (i for i, m in enumerate(m_by_index) if m > 0),
                key=lambda i: (m_by_index[i], i),
            )
            chosen = set(zero_idx[: min(5, len(zero_idx))])
            if nonzero_idx:
                chosen.add(nonzero_idx[0])
                chosen.add(nonzero_idx[-1])
                chosen.add(nonzero_idx[len(nonzero_idx) // 2])
                step = max(1, len(nonzero_idx) // max(1, limit))
                for i in nonzero_idx[::step]:
                    if len(chosen) >= limit:
                        break
                    chosen.add(i)
            for i in all_indices:
                if len(chosen) >= limit:
                    break
                chosen.add(i)
            all_indices = sorted(chosen)
        ms = []
        box_min, box_max = 1.0, 0.0
        boxes_ok = True
        mask_ok = True
        items = []
        for i in all_indices:
            item = ds[i]
            items.append(item)
            m = int(item["ocr_embeds"].shape[0])
            ms.append(m)
            for key in OCR_FLOAT_KEYS:
                if key not in item:
                    mask_ok = False
            if m > 0:
                if item["ocr_boxes"].numel() > 0:
                    box_min = min(box_min, float(item["ocr_boxes"].min()))
                    box_max = max(box_max, float(item["ocr_boxes"].max()))
                    if not (
                        (item["ocr_boxes"] >= 0).all()
                        and (item["ocr_boxes"] <= 1).all()
                    ):
                        boxes_ok = False
                if not (
                    item["ocr_mask"].dtype == torch.bool
                    and item["ocr_quality_mask"].dtype == torch.bool
                    and (item["ocr_quality_mask"] <= item["ocr_mask"]).all()
                ):
                    mask_ok = False
        dataset_items[cond] = (ds, collator, items)
        dataset_report[cond] = {
            "dataset_len": len(ds),
            "dataset_sample_limit": int(args.dataset_sample_limit),
            "checked_indices": all_indices[:20] if len(all_indices) > 20 else all_indices,
            "checked_indices_count": len(all_indices),
            "loaded_samples": len(items),
            "M_nonempty": int(sum(m > 0 for m in ms)),
            "M_zero": int(sum(m == 0 for m in ms)),
            "M_min": int(min(ms)) if ms else None,
            "M_max": int(max(ms)) if ms else None,
            "box_norm_min": box_min if box_max > 0 else None,
            "box_norm_max": box_max if box_max > 0 else None,
            "boxes_in_unit_range": bool(boxes_ok),
            "ocr_keys_and_masks_ok": bool(mask_ok),
        }

    # Explicit variable-length mixed batch including M=0 from clean condition.
    clean_ds, clean_collator, clean_items = dataset_items["clean"]
    idx_long = max(range(len(clean_items)), key=lambda i: clean_items[i]["ocr_embeds"].shape[0])
    idx_zero = next(i for i, it in enumerate(clean_items) if it["ocr_embeds"].shape[0] == 0)
    idx_mid = next(
        i for i, it in enumerate(clean_items)
        if 0 < it["ocr_embeds"].shape[0] < clean_items[idx_long]["ocr_embeds"].shape[0]
    )
    batch_indices = [idx_long, idx_zero, idx_mid]
    mixed_batch = clean_collator([clean_items[i] for i in batch_indices])
    ms_batch = [int(clean_items[i]["ocr_embeds"].shape[0]) for i in batch_indices]
    m_max = max(ms_batch)
    bsz = len(batch_indices)
    mixed_shapes_ok = (
        mixed_batch["ocr_embeds"].shape == (bsz, m_max, 384)
        and mixed_batch["ocr_boxes"].shape == (bsz, m_max, 4)
        and mixed_batch["ocr_conf"].shape == (bsz, m_max, 1)
        and mixed_batch["ocr_vis_stats"].shape == (bsz, m_max, 2)
        and mixed_batch["ocr_quality_target"].shape == (bsz, m_max, 1)
        and mixed_batch["ocr_vis_target"].shape == (bsz, m_max, 1)
        and mixed_batch["ocr_mask"].shape == (bsz, m_max)
        and mixed_batch["ocr_quality_mask"].shape == (bsz, m_max)
    )
    mixed_mask_ok = bool(
        int(mixed_batch["ocr_mask"][1].sum()) == 0
        and int(mixed_batch["ocr_mask"][0].sum()) == ms_batch[0]
        and int(mixed_batch["ocr_mask"][2].sum()) == ms_batch[2]
        and mixed_batch["ocr_embeds"][1].abs().sum() == 0
        and mixed_batch["ocr_mask"].dtype == torch.bool
        and mixed_batch["ocr_quality_mask"].dtype == torch.bool
        and bool((mixed_batch["ocr_quality_mask"] <= mixed_batch["ocr_mask"]).all())
    )
    mixed_image_ok = (
        "images" in mixed_batch
        and tuple(mixed_batch["images"].shape) == (bsz, 3, args.img_size, args.img_size)
        and "input_ids" in mixed_batch
        and "labels" in mixed_batch
    )

    empty_ds, empty_collator, empty_items = dataset_items["empty"]
    empty_batch = empty_collator([empty_items[0], empty_items[1]])
    empty_shapes_ok = (
        empty_batch["ocr_embeds"].shape == (2, 0, 384)
        and empty_batch["ocr_boxes"].shape == (2, 0, 4)
        and empty_batch["ocr_mask"].shape == (2, 0)
        and empty_batch["ocr_quality_mask"].shape == (2, 0)
        and "images" in empty_batch
    )

    expected_checked = (
        min(len(entries), args.dataset_sample_limit)
        if args.dataset_sample_limit > 0
        else len(entries)
    )
    dataset_secure_ok = (
        all(
            v["loaded_samples"] == v["checked_indices_count"]
            and v["checked_indices_count"] == expected_checked
            and v["boxes_in_unit_range"]
            and v["ocr_keys_and_masks_ok"]
            for v in dataset_report.values()
        )
        and mixed_shapes_ok
        and mixed_mask_ok
        and mixed_image_ok
        and empty_shapes_ok
    )
    checks["dataset_and_collator_valid"] = bool(dataset_secure_ok)

    report["dataset_collator"] = {
        "per_condition": dataset_report,
        "mixed_batch": {
            "indices": batch_indices,
            "sample_M": ms_batch,
            "M_max": m_max,
            "ocr_embeds_shape": list(mixed_batch["ocr_embeds"].shape),
            "ocr_boxes_shape": list(mixed_batch["ocr_boxes"].shape),
            "ocr_mask_shape": list(mixed_batch["ocr_mask"].shape),
            "ocr_mask_sum_per_row": [int(v) for v in mixed_batch["ocr_mask"].sum(dim=1)],
            "quality_mask_sum_per_row": [
                int(v) for v in mixed_batch["ocr_quality_mask"].sum(dim=1)
            ],
            "images_shape": list(mixed_batch["images"].shape),
            "input_ids_shape": list(mixed_batch["input_ids"].shape),
            "labels_shape": list(mixed_batch["labels"].shape),
            "shapes_ok": bool(mixed_shapes_ok),
            "mask_and_zero_padding_ok": bool(mixed_mask_ok),
            "images_and_text_ok": bool(mixed_image_ok),
        },
        "empty_condition_batch": {
            "ocr_embeds_shape": list(empty_batch["ocr_embeds"].shape),
            "ocr_boxes_shape": list(empty_batch["ocr_boxes"].shape),
            "ocr_mask_shape": list(empty_batch["ocr_mask"].shape),
            "images_shape": list(empty_batch["images"].shape),
            "shapes_ok": bool(empty_shapes_ok),
        },
    }

    # ==================================================================
    # 4. Visualization: canvas + red OCR boxes on 2 non-square images
    # ==================================================================
    prep_processor = prep._processor_from_args(
        SimpleNamespace(dummy_mode=False, img_size=int(args.img_size))
    )
    raw_by_id = {str(r.get("id")): r for r in raw_records}
    entry_by_id = {e["id"]: e for e in entries}

    candidates = []
    seen_images = set()
    for entry in entries:
        sid = entry["id"]
        # Entry id is f"{scene_id}_{i:05d}" where scene_id is the raw record id.
        raw_id = sid.rsplit("_", 1)[0]
        rec = raw_by_id.get(raw_id)
        if rec is None:
            continue
        img_path = os.path.join(args.image_folder, rec["image"])
        if not os.path.isfile(img_path):
            continue
        img = Image.open(img_path)
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        if w == h:
            continue
        pack = loaded_packs[sid]["clean"]
        if pack["ocr_embeds"].shape[0] == 0:
            continue
        # Prefer distinct image files.
        if rec["image"] in seen_images:
            continue
        seen_images.add(rec["image"])
        candidates.append(
            {
                "sid": sid,
                "image_rel": rec["image"],
                "image_path": img_path,
                "image": img,
                "w": w,
                "h": h,
                "orientation": "landscape" if w > h else "portrait",
                "pack": pack,
            }
        )
    selected = []
    orientations_used = set()
    for c in candidates:
        if len(selected) >= args.debug_count:
            break
        if c["orientation"] not in orientations_used:
            selected.append(c)
            orientations_used.add(c["orientation"])
    for c in candidates:
        if len(selected) >= args.debug_count:
            break
        if c not in selected:
            selected.append(c)

    vis_report = []
    for k, c in enumerate(selected[: args.debug_count]):
        img = c["image"]
        pack = c["pack"]
        canvas_img, geom = build_canvas_image(
            img, prep_processor, args.image_aspect_ratio
        )
        norm, valid = boxes_to_canvas(
            pack["ocr_boxes_px"], img.size, prep_processor, args.image_aspect_ratio
        )
        # Compute pre-clipping coordinates to count any out-of-canvas boxes.
        boxes_px = pack["ocr_boxes_px"].float()
        raw_x1 = ((boxes_px[:, 0] + geom["ox"]) * geom["sx"] - geom["cx"]) / geom["canvas_w"]
        raw_y1 = ((boxes_px[:, 1] + geom["oy"]) * geom["sy"] - geom["cy"]) / geom["canvas_h"]
        raw_x2 = ((boxes_px[:, 2] + geom["ox"]) * geom["sx"] - geom["cx"]) / geom["canvas_w"]
        raw_y2 = ((boxes_px[:, 3] + geom["oy"]) * geom["sy"] - geom["cy"]) / geom["canvas_h"]
        raw_min = float(torch.stack([raw_x1, raw_y1, raw_x2, raw_y2]).min())
        raw_max = float(torch.stack([raw_x1, raw_y1, raw_x2, raw_y2]).max())
        raw_oob = int(
            ((raw_x1 < -1e-6) | (raw_y1 < -1e-6) | (raw_x2 > 1 + 1e-6) | (raw_y2 > 1 + 1e-6)).sum()
        )
        clip_count = int(((norm < 0) | (norm > 1)).sum())

        canvas = canvas_img.copy()
        draw = ImageDraw.Draw(canvas)
        cw, ch = canvas.size
        drawn = 0
        for j in range(norm.shape[0]):
            if not bool(valid[j]):
                continue
            x1, y1, x2, y2 = [float(v) for v in norm[j].tolist()]
            px1 = int(round(x1 * cw))
            py1 = int(round(y1 * ch))
            px2 = int(round(x2 * cw))
            py2 = int(round(y2 * ch))
            px1 = max(0, min(cw - 1, px1))
            py1 = max(0, min(ch - 1, py1))
            px2 = max(0, min(cw - 1, px2))
            py2 = max(0, min(ch - 1, py2))
            if px2 <= px1:
                px2 = min(cw - 1, px1 + 1)
            if py2 <= py1:
                py2 = min(ch - 1, py1 + 1)
            draw.rectangle([px1, py1, px2, py2], outline=(255, 0, 0), width=2)
            drawn += 1
        out_path = out_dir / f"debug_align_{k}.jpg"
        canvas.save(out_path, quality=95)
        vis_report.append(
            {
                "debug_image": str(out_path).replace("\\", "/"),
                "sample_id": c["sid"],
                "source_image": c["image_rel"],
                "orig_w": c["w"],
                "orig_h": c["h"],
                "orientation": c["orientation"],
                "canvas_size": list(canvas.size),
                "geom_mode": geom["mode"],
                "pad_offsets_ox_oy": [geom["ox"], geom["oy"]],
                "scale_sx_sy": [geom["sx"], geom["sy"]],
                "scale_uniform": abs(geom["sx"] - geom["sy"]) < 1e-6,
                "num_boxes": int(norm.shape[0]),
                "num_valid_boxes": int(valid.sum()),
                "num_drawn_boxes": drawn,
                "raw_norm_min": raw_min,
                "raw_norm_max": raw_max,
                "preclip_out_of_bounds_boxes": raw_oob,
                "postclip_out_of_range_values": clip_count,
                "boxes_shape_ok": bool(norm.shape == pack["ocr_boxes_px"].shape),
                "black_or_mean_pad_bg": [int(round(v * 255)) for v in prep_processor.image_mean],
            }
        )

    vis_ok = (
        len(vis_report) >= min(args.debug_count, len(selected))
        and all(r["canvas_size"] == [args.img_size, args.img_size] for r in vis_report)
        and all(r["scale_uniform"] for r in vis_report)
        and all(r["preclip_out_of_bounds_boxes"] == 0 for r in vis_report)
        and all(r["boxes_shape_ok"] for r in vis_report)
        and all(r["num_drawn_boxes"] > 0 for r in vis_report)
    )
    checks["visual_alignment_debug_images_ok"] = bool(vis_ok)
    report["visualization"] = vis_report

    report["checks"] = checks
    report["all_passed"] = all(checks.values())

    report_path = out_dir / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n[validate] report saved to {report_path}")
    print(f"[validate] ALL PASSED = {report['all_passed']}")
    if not report["all_passed"]:
        failed = [k for k, v in checks.items() if not v]
        raise SystemExit(f"validation failed: {failed}")


if __name__ == "__main__":
    main()
