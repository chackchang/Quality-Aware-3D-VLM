"""Offline ScanQA feature preparation for the OQPF 3D connector.

For every ScanQA sample this script projects the scene point cloud onto the
visual token grid and writes one ``.pt`` feature bundle per degradation
condition (``clean``, ``sparse_50``, ``hole_cutout``). The bundles feed
``LazySupervised3DDataset`` directly.

Two modes
---------
Real data::

    python scripts/prepare_scanqa_features.py \
        --scanqa_json data/scanqa/scanqa_train.json \
        --pc_dir data/scannet/points \
        --image_folder data/scannet/frames \
        --poses_json data/scannet/camera_poses.json \
        --output_dir data/scanqa_qav3d

Expected real-data format (adapt the loaders if your ScanQA export differs):

* JSON: list of ``{"scene_id", "question", "answers" | "answer",
  "image" (optional, relative to ``--image_folder``)}``;
* point clouds: ``<pc_dir>/<scene_id>.npy`` (``[M,3]`` or ``[M,6]``) or
  ``<pc_dir>/<scene_id>.npz`` with a ``points`` / ``xyz`` key;
* poses: optional ``{scene_id: 4x4 world->camera matrix}``. Without it the
  cloud is assumed to be in camera coordinates.

Dummy mode (no ScanNet download)::

    python scripts/prepare_scanqa_features.py --dummy_mode \
        --output_dir data/scanqa_dummy --dummy_train_samples 10 \
        --dummy_eval_samples 4 --grid_size 8 --point_dim 1152

Writes ``scanqa_train.json`` / ``scanqa_eval.json``, dummy images, ``meta.json``
and all feature bundles.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from oqpf.degradation_3d import (  # noqa: E402
    apply_random_dropout,
    apply_spatial_hole,
    load_point_encoder,
    project_points_to_grid,
)

CONDITIONS = ("clean", "sparse_50", "hole_cutout")


# ---------------------------------------------------------------------------
# Camera / IO helpers
# ---------------------------------------------------------------------------

def default_intrinsics(img_size, fov_deg=60.0):
    w, h = float(img_size[0]), float(img_size[1])
    fx = (w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    return {"fx": fx, "fy": fx, "cx": w / 2.0, "cy": h / 2.0}


def load_points(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        import numpy as np

        arr = np.load(path)
        if arr.ndim == 2 and arr.shape[0] == 3:  # [3, M]
            arr = arr.T
        return torch.from_numpy(arr[:, :3]).float()
    if ext == ".npz":
        import numpy as np

        data = np.load(path)
        for key in ("points", "xyz", "coords", "vertices"):
            if key in data:
                arr = data[key]
                if arr.ndim == 2 and arr.shape[0] == 3:
                    arr = arr.T
                return torch.from_numpy(arr[:, :3]).float()
        raise KeyError(f"{path}: npz has no points/xyz key (found {list(data.keys())})")
    if ext in (".txt", ".xyz"):
        import numpy as np

        arr = torch.from_numpy(np.loadtxt(path))
        return arr[:, :3].float()
    if ext == ".ply":
        raise NotImplementedError(
            f"{path}: .ply is not parsed here; export ScanNet points as .npy/.npz "
            "or add a reader."
        )
    raise ValueError(f"unsupported point cloud format: {path}")


def degrade_points(points, condition, intrinsics, img_size, seed=0):
    g = torch.Generator().manual_seed(seed)
    if condition == "clean":
        return points
    if condition == "sparse_50":
        return apply_random_dropout(points, drop_ratio=0.5, generator=g)
    if condition == "hole_cutout":
        return apply_spatial_hole(
            points,
            hole_ratio=0.25,
            intrinsics=intrinsics,
            img_size=img_size,
            generator=g,
        )
    raise ValueError(f"unknown condition {condition!r}")


# ---------------------------------------------------------------------------
# Feature writing
# ---------------------------------------------------------------------------

def nominal_from_clean(points, intrinsics, img_size, grid_size):
    """Expected points per fully-occupied patch, measured on the clean cloud."""
    stats = project_points_to_grid(
        points, intrinsics=intrinsics, img_size=img_size, grid_size=grid_size
    )
    n_patches = grid_size[0] * grid_size[1]
    return max(1.0, float(stats["patch_counts"].sum()) / float(n_patches))


def write_features(
    sid,
    points,
    encoder,
    out_features_dir,
    intrinsics,
    img_size,
    grid_size,
    conditions,
    seed=0,
):
    nominal = nominal_from_clean(points, intrinsics, img_size, grid_size)
    paths = {}
    for cond in conditions:
        pts = degrade_points(points, cond, intrinsics, img_size, seed=seed)
        pack = project_points_to_grid(
            pts,
            intrinsics=intrinsics,
            img_size=img_size,
            grid_size=grid_size,
            encoder=encoder,
            nominal_per_patch=nominal,
        )
        if pack["pt_tokens"] is None:
            raise RuntimeError("project_points_to_grid returned no pt_tokens; encoder missing?")
        saved = {
            "pt_tokens": pack["pt_tokens"].float().contiguous(),
            "patch_coords": pack["patch_coords"].long().contiguous(),
            "token_mask": pack["token_mask"].bool().contiguous(),
            "token_has_point": pack["token_has_point"].bool().contiguous(),
            "s_P": pack["s_P"].float().contiguous(),
        }
        path = os.path.join(out_features_dir, f"{sid}_{cond}.pt")
        torch.save(saved, path)
        # Store POSIX-style relative paths so a dataset prepared on Windows
        # works unchanged on an Ubuntu training box.
        rel = os.path.relpath(path, os.path.dirname(out_features_dir))
        paths[cond] = rel.replace(os.sep, "/")
    return paths


def to_entry(sid, image_rel, question, answers, feat_paths):
    answer = answers[0] if answers else ""
    return {
        "id": sid,
        "image": image_rel,
        "conversations": [
            {"from": "human", "value": "<image>\n" + question},
            {"from": "gpt", "value": answer},
        ],
        "answers": answers,
        "point_feat_path": feat_paths,
    }


# ---------------------------------------------------------------------------
# Dummy mode
# ---------------------------------------------------------------------------

OBJECTS = ("chair", "table", "sofa", "bed", "door", "cabinet")
COLORS = ("gray", "brown", "black", "white")


def synth_cloud(seed, n_points=8000):
    g = torch.Generator().manual_seed(seed)
    z = torch.empty(n_points).uniform_(2.0, 6.0, generator=g)
    lim = z * math.tan(math.radians(30.0)) * 0.9
    x = (torch.rand(n_points, generator=g) * 2 - 1) * lim
    y = (torch.rand(n_points, generator=g) * 2 - 1) * lim
    return torch.stack([x, y, z], dim=-1)


def synth_qa(i):
    obj = OBJECTS[i % len(OBJECTS)]
    color = COLORS[(i // len(OBJECTS)) % len(COLORS)]
    question = f"What color is the {obj}?"
    answers = [color, f"the {obj} is {color}", color]
    return question, answers


def make_dummy_image(path, size, seed):
    from PIL import Image

    g = torch.Generator().manual_seed(seed)
    arr = (torch.rand(size, size, 3, generator=g) * 255).to(torch.uint8).numpy()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path, quality=90)


def run_dummy(args, encoder, intrinsics, grid_size):
    out = Path(args.output_dir)
    feat_dir = out / "features"
    img_dir = out / "images"
    feat_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": args.dummy_train_samples,
        "eval": args.dummy_eval_samples,
    }
    counts = {}
    for split, n in splits.items():
        entries = []
        for i in range(n):
            sid = f"{split}_{i:04d}"
            question, answers = synth_qa(i)
            cloud = synth_cloud(seed=args.seed + i)
            make_dummy_image(str(img_dir / f"{sid}.jpg"), args.dummy_image_size, args.seed + i)
            paths = write_features(
                sid,
                cloud,
                encoder,
                str(feat_dir),
                intrinsics,
                (args.img_size, args.img_size),
                grid_size,
                args.conditions,
                seed=args.seed + i,
            )
            entries.append(
                to_entry(sid, f"images/{sid}.jpg", question, answers, paths)
            )
        path = out / f"scanqa_{split}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)
        counts[split] = len(entries)
    return counts


def run_real(args, encoder, intrinsics, grid_size):
    out = Path(args.output_dir)
    feat_dir = out / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    with open(args.scanqa_json, "r", encoding="utf-8") as f:
        records = json.load(f)
    if isinstance(records, dict):
        records = records.get("data", records.get("questions", []))

    poses = {}
    if args.poses_json:
        with open(args.poses_json, "r", encoding="utf-8") as f:
            poses = json.load(f)

    entries = []
    for i, rec in enumerate(records):
        scene_id = rec.get("scene_id") or rec.get("scene") or rec.get("id")
        if scene_id is None:
            raise KeyError(f"record {i} has no scene_id")
        question = rec.get("question") or rec.get("prompt")
        answers = rec.get("answers")
        if answers is None:
            single = rec.get("answer")
            answers = [single] if isinstance(single, str) else list(single or [])
        if not question or not answers:
            raise KeyError(f"record {i}: missing question or answers")
        sid = f"{scene_id}_{i:05d}"

        pc_path = None
        for ext in (".npy", ".npz", ".txt", ".xyz"):
            candidate = os.path.join(args.pc_dir, str(scene_id) + ext)
            if os.path.isfile(candidate):
                pc_path = candidate
                break
        if pc_path is None:
            raise FileNotFoundError(
                f"no point cloud for scene {scene_id} in {args.pc_dir} "
                "(.npy/.npz/.txt/.xyz)"
            )
        cloud = load_points(pc_path)
        extrinsics = poses.get(str(scene_id))
        if extrinsics is not None:
            extrinsics = torch.as_tensor(extrinsics, dtype=torch.float32)

        # NOTE: write_features projects with camera-frame points. If a pose is
        # provided, points are world-frame and must go through the same
        # world->camera transform here; we pre-transform for consistency with
        # the degradation operators' 3D-box fallback.
        camera_cloud = cloud
        if extrinsics is not None and extrinsics.shape == (4, 4):
            camera_cloud = cloud @ extrinsics[:3, :3].t() + extrinsics[:3, 3]

        paths = write_features(
            sid,
            camera_cloud,
            encoder,
            str(feat_dir),
            intrinsics,
            (args.img_size, args.img_size),
            grid_size,
            args.conditions,
            seed=args.seed + i,
        )
        image_rel = rec.get("image") or rec.get("image_path")
        if image_rel is None:
            raise KeyError(f"record {i}: missing image path")
        entries.append(to_entry(sid, image_rel, question, answers, paths))

    path = out / (args.output_json or "scanqa_features.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
    return {"entries": len(entries)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--dummy_mode", action="store_true")
    p.add_argument("--dummy_train_samples", type=int, default=10)
    p.add_argument("--dummy_eval_samples", type=int, default=4)
    p.add_argument("--dummy_image_size", type=int, default=32)

    p.add_argument("--scanqa_json", default=None)
    p.add_argument("--pc_dir", default=None)
    p.add_argument("--image_folder", default=None)
    p.add_argument("--poses_json", default=None)
    p.add_argument("--output_json", default=None)

    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--encoder", default="pointnet",
                   help="'pointnet' or 'module.path:factory' (e.g. masked Point-MAE).")
    p.add_argument("--point_dim", type=int, default=1152)
    p.add_argument("--grid_size", type=int, default=24)
    p.add_argument("--img_size", type=int, default=336)
    p.add_argument("--fov", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.dummy_mode:
        missing = [k for k in ("scanqa_json", "pc_dir") if getattr(args, k) is None]
        if missing:
            raise SystemExit(f"real mode needs --{missing[0]} (or pass --dummy_mode)")

    torch.manual_seed(args.seed)
    grid_size = (args.grid_size, args.grid_size)
    img_size = (args.img_size, args.img_size)
    intrinsics = default_intrinsics(img_size, args.fov)
    encoder = load_point_encoder(args.encoder, out_dim=args.point_dim)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.dummy_mode:
        summary = run_dummy(args, encoder, intrinsics, grid_size)
    else:
        summary = run_real(args, encoder, intrinsics, grid_size)

    meta = {
        "conditions": args.conditions,
        "grid_size": list(grid_size),
        "img_size": list(img_size),
        "point_dim": args.point_dim,
        "encoder": args.encoder,
        "fov": args.fov,
        "summary": summary,
    }
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()