"""Build a condition-mixed ScanQA train split and add the short-answer prompt.

The train/val split stays image-disjoint (``scanqa_train.json`` and
``scanqa_val.json`` were already split by ``image_id``).  For every training
record this script assigns exactly one OCR condition with global proportions
50% clean / 25% ocr_corrupt_50 / 15% ocr_drop_50 / 10% empty and writes that
condition's ``.pt`` feature path into ``ocr_feat_path``.  The short-answer
suffix is appended to every human question in both the mixed train file and
``scanqa_val.json``.

Usage::

    python scripts/build_mixed_train_split.py \
        --data_dir data/textvqa_ocr_full \
        --seed 42
"""

import argparse
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."
# Order here is also the tie-break order for the tiny rounding remainder.
CONDITION_PROPORTIONS = (
    ("clean", 0.50),
    ("ocr_corrupt_50", 0.25),
    ("ocr_drop_50", 0.15),
    ("empty", 0.10),
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data_dir",
        default=str(Path(__file__).resolve().parents[1] / "data" / "textvqa_ocr_full"),
    )
    p.add_argument("--train_json", default="scanqa_train.json")
    p.add_argument("--val_json", default="scanqa_val.json")
    p.add_argument("--mixed_json", default="scanqa_train_mixed.json")
    p.add_argument("--meta_json", default="mixed_split_meta.json")
    p.add_argument("--val_backup_json", default="scanqa_val_orig.json")
    p.add_argument("--feature_root", default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _append_suffix(records):
    for rec in records:
        for msg in rec.get("conversations", []):
            if msg.get("from") == "human":
                value = msg.get("value", "")
                if not value.endswith(PROMPT_SUFFIX):
                    msg["value"] = value.rstrip() + PROMPT_SUFFIX
        if "question" in rec:
            value = rec["question"]
            if not value.endswith(PROMPT_SUFFIX):
                rec["question"] = value.rstrip() + PROMPT_SUFFIX


def _condition_counts(n):
    exact = [(name, n * p) for name, p in CONDITION_PROPORTIONS]
    counts = {name: int(v) for name, v in exact}
    remainder = n - sum(counts.values())
    # Give leftover records to the largest fractional remainders.
    order = sorted(
        exact,
        key=lambda kv: (kv[1] - int(kv[1]), -CONDITION_PROPORTIONS.index(
            next(p for p in CONDITION_PROPORTIONS if p[0] == kv[0])
        )),
        reverse=True,
    )
    for i in range(remainder):
        counts[order[i][0]] += 1
    return counts


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    feature_root = Path(args.feature_root) if args.feature_root else data_dir
    train_path = data_dir / args.train_json
    val_path = data_dir / args.val_json
    mixed_path = data_dir / args.mixed_json
    meta_path = data_dir / args.meta_json
    backup_path = data_dir / args.val_backup_json

    with open(train_path, "r", encoding="utf-8") as f:
        train_records = json.load(f)
    with open(val_path, "r", encoding="utf-8") as f:
        val_records = json.load(f)

    if not backup_path.exists():
        shutil.copy2(val_path, backup_path)
    _append_suffix(val_records)
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_records, f, ensure_ascii=False, indent=2)

    n = len(train_records)
    counts = _condition_counts(n)
    conditions = []
    for name, _ in CONDITION_PROPORTIONS:
        conditions.extend([name] * counts[name])
    assert len(conditions) == n, (len(conditions), n)
    rng = random.Random(args.seed)
    rng.shuffle(conditions)

    missing = []
    for rec, cond in zip(train_records, conditions):
        sid = rec["id"]
        rel = f"features/{sid}_{cond}.pt"
        if not (feature_root / rel).is_file():
            missing.append(str(feature_root / rel))
        rec["ocr_feat_path"] = rel
        rec["ocr_condition"] = cond
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} OCR feature packs missing, e.g. {missing[:5]}"
        )
    _append_suffix(train_records)
    with open(mixed_path, "w", encoding="utf-8") as f:
        json.dump(train_records, f, ensure_ascii=False, indent=2)

    train_images = {rec.get("image_id", rec.get("image")) for rec in train_records}
    val_images = {rec.get("image_id", rec.get("image")) for rec in val_records}
    meta = {
        "seed": args.seed,
        "prompt_suffix": PROMPT_SUFFIX,
        "proportions": dict(CONDITION_PROPORTIONS),
        "train_total": n,
        "condition_counts": dict(Counter(rec["ocr_condition"] for rec in train_records)),
        "val_total": len(val_records),
        "train_unique_images": len(train_images),
        "val_unique_images": len(val_images),
        "image_overlap": len(train_images & val_images),
        "source_train_json": str(train_path),
        "mixed_train_json": str(mixed_path),
        "val_json": str(val_path),
        "val_backup_json": str(backup_path),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
