"""Download a small TextVQA validation sample (with OCR boxes) for OCR pipeline checks.

The HuggingFace ``facebook/textvqa`` repository only contains the legacy
loading script; its validation split is backed by the official TextVQA
annotation JSON and the Rosetta OCR annotations on ``dl.fbaipublicfiles.com``
(the same URLs used by the HF loading script).  Downloading the full image zip
is several GB, so this script:

1. downloads the validation annotations + Rosetta OCR annotations to
   ``--work_dir`` (default ``E:/desktop/textVQA``);
2. selects 50 validation questions while guaranteeing both images with OCR
   boxes and images without OCR boxes;
3. downloads only the images needed for those questions (via the Flickr URLs
   embedded in the validation annotations) into ``--raw_dir/images``;
4. converts Rosetta OCR ``ocr_info`` normalized xywh boxes to pixel xyxy and
   writes ``--raw_dir/textvqa_val_50.json`` in the format expected by
   ``scripts/prepare_ocr_features.py``;
5. applies an offline OCR quality check on each box crop (grayscale std,
   local gradient variance) and OCR word (garbled symbols / abnormal case
   mixing).  Clearly blank or garbled boxes are turned into negative quality
   samples (at most 2 per record): ``confidence=0.15`` and ``gt_text=""`` so
   ``prepare_ocr_features.py`` yields ``s_ocr = 1 - CER = 0.0``.  Normal clear
   boxes keep ``confidence=0.90`` and ``gt_text=word``.

BOX coordinates are scaled to the actual downloaded image size (some Flickr
URLs serve an aspect-preserving downscaled copy); normalized OCR boxes remain
exact under this scaling.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VAL_ANN_URL = "https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json"
ROSETTA_OCR_URL = (
    "https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_Rosetta_OCR_v0.2_val.json"
)

# Common punctuation that can legitimately appear in scene-text OCR tokens.
# Any other symbol (e.g. ! @ * ~ _ + = [ ] { } ©) is treated as garble.
BENIGN_PUNCT = set(".,-'\"?()[]/$%#&:;")
GARBLED_SYMBOL_HINT = "garbled_symbol"


def _text_garbled_reason(word: str) -> Optional[str]:
    """Heuristic text-quality check for Rosetta OCR tokens.

    Flags tokens with no alphanumeric content, suspicious symbols, or abnormal
    upper/lower case mixing such as ``oFeI`` / ``swAaVd`` / ``KRisTa`` while
    allowing common title-case, ALL CAPS, lowercase, and camel-case forms
    such as ``MacBook`` or hyphenated ``Single-Use``.
    """
    s = "" if word is None else str(word).strip()
    if not s:
        return "empty_text"
    if not any(c.isalnum() for c in s):
        return "no_alnum"
    if any(
        (not c.isalnum()) and (not c.isspace()) and c not in BENIGN_PUNCT
        for c in s
    ):
        return GARBLED_SYMBOL_HINT

    # Check each contiguous letter segment independently so hyphenated/slashed
    # titles like "Single-Use" or "Gleamlight/PhilippeMolitor" are not glued
    # into one pseudo-word.
    for seg in re.findall(r"[A-Za-z]+", s):
        if len(seg) < 3:
            continue
        if seg.islower() or seg.isupper() or seg.istitle():
            continue
        transitions = sum(
            1
            for a, b in zip(seg, seg[1:])
            if a.islower() != b.islower()
        )
        upper_ratio = sum(c.isupper() for c in seg) / float(len(seg))
        weird_case_run = bool(
            re.search(r"[a-z][A-Z]{2,}", seg)
            or re.search(r"[A-Z]{2,}[a-z]", seg)
        )
        if (
            weird_case_run
            or (transitions >= 3 and upper_ratio >= 0.30)
            or (transitions >= 2 and upper_ratio >= 0.45)
        ):
            return "mixed_case"
    return None


def _crop_visual_stats(
    gray_image: Image.Image, box: Sequence[float]
) -> Tuple[float, float]:
    """Return (grayscale_std, local_gradient_variance) for an xyxy box crop."""
    width, height = gray_image.size
    x1, y1, x2, y2 = [float(v) for v in box]
    px1 = max(0, min(width - 1, int(math.floor(x1))))
    py1 = max(0, min(height - 1, int(math.floor(y1))))
    px2 = max(px1 + 1, min(width, int(math.ceil(x2))))
    py2 = max(py1 + 1, min(height, int(math.ceil(y2))))
    crop = gray_image.crop((px1, py1, px2, py2))
    arr = np.asarray(crop, dtype=np.float32)
    if arr.size <= 1:
        return 0.0, 0.0
    gray_std = float(arr.std())
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        grad_var = 0.0
    else:
        gy, gx = np.gradient(arr)
        grad_mag = np.hypot(gx, gy)
        grad_var = float(grad_mag.var())
    return gray_std, grad_var


def _box_quality_reasons(
    word: str,
    gray_std: Optional[float],
    grad_var: Optional[float],
    low_std_threshold: float,
    low_gradvar_threshold: float,
) -> List[str]:
    """Return all reasons a Rosetta OCR box should become a negative sample."""
    reasons: List[str] = []
    if (
        gray_std is not None
        and grad_var is not None
        and gray_std < low_std_threshold
        and grad_var < low_gradvar_threshold
    ):
        reasons.append("low_contrast")
    text_reason = _text_garbled_reason(word)
    if text_reason:
        reasons.append(text_reason)
    return reasons


def _download_file(url: str, path: Path, timeout: int = 180) -> None:
    if path.is_file() and path.stat().st_size > 0:
        print(f"[textvqa] exists: {path} ({path.stat().st_size} bytes)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[textvqa] downloading {url} -> {path}")
    t0 = time.time()
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "wb") as f:
        f.write(resp.content)
    os.replace(tmp, path)
    print(
        f"[textvqa] saved {path} ({len(resp.content)} bytes, "
        f"{time.time() - t0:.1f}s)"
    )


def _hf_metadata(work_dir: Path) -> None:
    """Best-effort copy of the HF dataset card/script for provenance."""
    try:
        from huggingface_hub import hf_hub_download

        for fn in ("README.md", "textvqa.py"):
            out = hf_hub_download(
                "facebook/textvqa",
                fn,
                repo_type="dataset",
                local_dir=str(work_dir / "hf_facebook_textvqa"),
            )
            print(f"[textvqa] HF metadata: {out}")
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[textvqa] WARNING: could not fetch HF metadata: {exc}")


def _has_boxes(info: Optional[Dict]) -> bool:
    if not info:
        return False
    return bool(info.get("ocr_info")) and bool(info.get("ocr_tokens"))


def _select_samples(
    val_data: List[Dict],
    rosetta: Dict[str, Dict],
    num_samples: int,
    num_no_ocr: int,
) -> List[Tuple[int, Dict, Dict]]:
    if num_no_ocr < 0 or num_no_ocr > num_samples:
        raise ValueError("num_no_ocr must be in [0, num_samples]")
    want_with = num_samples - num_no_ocr
    with_ocr: List[Tuple[int, Dict, Dict]] = []
    without_ocr: List[Tuple[int, Dict, Dict]] = []
    for idx, rec in enumerate(val_data):
        info = rosetta.get(rec["image_id"], {})
        if _has_boxes(info):
            if len(with_ocr) < want_with:
                with_ocr.append((idx, rec, info))
        else:
            if len(without_ocr) < num_no_ocr:
                without_ocr.append((idx, rec, info))
        if len(with_ocr) >= want_with and len(without_ocr) >= num_no_ocr:
            break
    if len(with_ocr) < want_with or len(without_ocr) < num_no_ocr:
        raise RuntimeError(
            f"could not select sample: with_ocr={len(with_ocr)}/{want_with}, "
            f"no_ocr={len(without_ocr)}/{num_no_ocr}"
        )
    selected = sorted(with_ocr + without_ocr, key=lambda x: x[0])
    return selected


def _fetch_url_to_file(url: str, dst: Path, timeout: int = 30) -> None:
    """Download ``url`` to ``dst``; prefer system curl when available.

    On some Windows/Python-OpenSSL combinations requests fails TLS handshakes
    with Flickr `staticflickr.com` while the system curl (schannel) works.
    """
    curl = shutil.which("curl")
    tmp = dst.with_name(dst.name + ".part")
    if tmp.exists():
        tmp.unlink(missing_ok=True)
    if curl:
        proc = subprocess.run(
            [
                curl,
                "-L",
                "--silent",
                "--show-error",
                "--connect-timeout",
                "10",
                "--max-time",
                str(timeout),
                "-o",
                str(tmp),
                "-w",
                "%{http_code}",
                url,
            ],
            capture_output=True,
            text=True,
        )
        status = (proc.stdout or "").strip()[-3:]
        if proc.returncode != 0 or status != "200":
            tmp.unlink(missing_ok=True)
            http_error = RuntimeError(
                f"curl rc={proc.returncode} http={status} "
                f"{proc.stderr.strip()[:200]} url={url}"
            )
            http_error.status_code = int(status) if status.isdigit() else None
            raise http_error
    else:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            f.write(resp.content)
    try:
        with Image.open(tmp) as im:
            im.verify()
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dst)


def _fetch_image(rec: Dict, image_path: Path) -> Tuple[int, int]:
    """Download image if missing; return actual (width, height)."""
    if image_path.is_file():
        try:
            with Image.open(image_path) as im:
                return im.size
        except Exception:
            image_path.unlink(missing_ok=True)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    urls = [rec.get("flickr_300k_url"), rec.get("flickr_original_url")]
    urls = [u for u in urls if u]
    # Deduplicate identical URL variants while preserving 300k-first order.
    seen_urls = set()
    urls = [u for u in urls if not (u in seen_urls or seen_urls.add(u))]
    last_exc = None
    for url in urls:
        for attempt in range(2):
            try:
                _fetch_url_to_file(url, image_path, timeout=30)
                with Image.open(image_path) as im:
                    return im.size
            except Exception as exc:
                last_exc = exc
                status = getattr(exc, "status_code", None)
                if status in (404, 410):
                    break
                if attempt == 0:
                    time.sleep(0.5)
    raise RuntimeError(f"failed to download image {rec['image_id']}: {last_exc}")


def _prefetch_images(
    val_data: List[Dict], raw_dir: Path, workers: int
) -> Dict[str, Tuple[Optional[Tuple[int, int]], Optional[str]]]:
    """Download all unique validation images concurrently.

    Returns ``{image_id: (size, error_message)}``; existing files are reused.
    """
    unique: Dict[str, Dict] = {}
    for rec in val_data:
        unique.setdefault(rec["image_id"], rec)
    total = len(unique)
    print(
        f"[textvqa] prefetching {total} unique images with {workers} workers ...",
        flush=True,
    )
    t0 = time.time()

    def _one(args):
        image_id, rec = args
        image_path = raw_dir / "images" / f"{image_id}.jpg"
        try:
            return image_id, _fetch_image(rec, image_path), None
        except Exception as exc:
            return image_id, None, str(exc)

    results: Dict[str, Tuple[Optional[Tuple[int, int]], Optional[str]]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = [
            pool.submit(_one, (image_id, rec))
            for image_id, rec in unique.items()
        ]
        for fut in as_completed(futures):
            image_id, size, err = fut.result()
            results[image_id] = (size, err)
            done += 1
            if err:
                print(f"[textvqa] WARNING: prefetch failed {image_id} ({err})")
            if done % 200 == 0 or done == total:
                print(
                    f"[textvqa] prefetched {done}/{total} images "
                    f"in {time.time() - t0:.1f}s "
                    f"(failed={sum(1 for s, e in results.values() if e)})",
                    flush=True,
                )
    return results


def convert_record(
    rec: Dict,
    info: Dict,
    image_rel: str,
    actual_size: Tuple[int, int],
    confidence: float,
    gray_image: Optional[Image.Image] = None,
    low_std_threshold: float = 6.0,
    low_gradvar_threshold: float = 10.0,
    negative_confidence: float = 0.15,
    max_negative_per_record: int = 2,
    quality_stats: Optional[Dict] = None,
) -> Dict:
    img_w, img_h = int(actual_size[0]), int(actual_size[1])
    tokens = info.get("ocr_tokens") or []
    ocr_info = info.get("ocr_info") or []
    candidates: List[Dict] = []

    def _bump(key: str, n: int = 1) -> None:
        if quality_stats is not None:
            quality_stats[key] = int(quality_stats.get(key, 0)) + n

    for j, box_info in enumerate(ocr_info):
        word = box_info.get("word")
        if word is None and j < len(tokens):
            word = tokens[j]
        word = "" if word is None else str(word)
        bb = box_info.get("bounding_box") or {}
        x = float(bb.get("top_left_x", 0.0))
        y = float(bb.get("top_left_y", 0.0))
        w = float(bb.get("width", 0.0))
        h = float(bb.get("height", 0.0))
        x1 = max(0.0, min(1.0, x)) * img_w
        y1 = max(0.0, min(1.0, y)) * img_h
        x2 = max(0.0, min(1.0, x + w)) * img_w
        y2 = max(0.0, min(1.0, y + h)) * img_h
        if x2 <= x1 or y2 <= y1:
            continue
        _bump("boxes_seen")
        if not word.strip():
            # An empty OCR string cannot produce s_ocr=0 under the
            # ``1 - CER`` formula without corrupting its text, so skip it.
            _bump("empty_word_skipped")
            continue

        gray_std = grad_var = None
        if gray_image is not None:
            gray_std, grad_var = _crop_visual_stats(
                gray_image, (x1, y1, x2, y2)
            )
        reasons = _box_quality_reasons(
            word,
            gray_std,
            grad_var,
            low_std_threshold=low_std_threshold,
            low_gradvar_threshold=low_gradvar_threshold,
        )
        candidates.append(
            {
                "word": word,
                "box": [x1, y1, x2, y2],
                "reasons": reasons,
                "gray_std": gray_std,
                "grad_var": grad_var,
            }
        )

    flagged_indices = [
        k for k, c in enumerate(candidates) if c["reasons"]
    ]
    for k in flagged_indices:
        _bump("flagged_low_quality_boxes")
        if quality_stats is not None:
            reason_counts = quality_stats.setdefault("reasons", {})
            for reason in candidates[k]["reasons"]:
                reason_counts[reason] = int(reason_counts.get(reason, 0)) + 1

    # Keep at most ``max_negative_per_record`` flagged boxes per sample.
    # Prioritise a pure-background visual false positive first, then a clearly
    # garbled-symbol box, then abnormal case mixing, then symbol-only tokens;
    # ties keep the original OCR order.
    def _negative_priority(k: int) -> Tuple[int, int]:
        reasons = set(candidates[k]["reasons"])
        if "low_contrast" in reasons:
            rank = 0
        elif GARBLED_SYMBOL_HINT in reasons:
            rank = 1
        elif "mixed_case" in reasons:
            rank = 2
        elif "no_alnum" in reasons:
            rank = 3
        else:
            rank = 4
        return rank, k

    chosen: set = set()
    if max_negative_per_record > 0:
        priority = sorted(flagged_indices, key=_negative_priority)
        chosen = set(priority[:max_negative_per_record])

    ocr_items = []
    for k, c in enumerate(candidates):
        if c["reasons"]:
            if k in chosen:
                ocr_items.append(
                    {
                        "text": c["word"],
                        "box": c["box"],
                        "confidence": float(negative_confidence),
                        "gt_text": "",
                    }
                )
                _bump("kept_negative_boxes")
                _bump("output_boxes")
            else:
                _bump("dropped_extra_low_quality_boxes")
        else:
            ocr_items.append(
                {
                    "text": c["word"],
                    "box": c["box"],
                    "confidence": float(confidence),
                    "gt_text": c["word"],
                }
            )
            _bump("output_boxes")

    answers = rec.get("answers") or []
    if not answers:
        answers = [""]
    return {
        "id": str(rec.get("question_id")),
        "question_id": rec.get("question_id"),
        "image_id": rec.get("image_id"),
        "image": image_rel,
        "question": rec["question"],
        "answers": list(answers),
        "ocr": ocr_items,
        "image_width": img_w,
        "image_height": img_h,
        "annotation_image_width": rec.get("image_width"),
        "annotation_image_height": rec.get("image_height"),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work_dir", default=r"E:\desktop\textVQA",
                   help="Where official TextVQA validation annotations are stored.")
    p.add_argument("--raw_dir", default="data/textvqa_raw",
                   help="Output folder for sampled images + JSON.")
    p.add_argument("--num_samples", type=int, default=50)
    p.add_argument("--num_no_ocr", type=int, default=10,
                   help="How many selected questions must have zero OCR boxes.")
    p.add_argument("--all_records", action="store_true",
                   help="Process every validation question with a downloadable "
                        "image (ignores --num_samples / --num_no_ocr quotas).")
    p.add_argument("--output_json", default="textvqa_val_50.json",
                   help="Output JSON filename under --raw_dir.")
    p.add_argument("--summary_json", default="summary.json",
                   help="Summary JSON filename under --raw_dir.")
    p.add_argument("--download_workers", type=int, default=1,
                   help="If >1, prefetch all unique validation images concurrently.")
    p.add_argument("--confidence", type=float, default=0.90)
    p.add_argument("--negative_confidence", type=float, default=0.15,
                   help="Confidence assigned to flagged low-quality OCR boxes.")
    p.add_argument("--max_negatives_per_record", type=int, default=2,
                   help="Keep at most this many flagged low-quality boxes per sample.")
    p.add_argument("--low_std_threshold", type=float, default=6.0,
                   help="Grayscale std below this (with low gradient variance) "
                        "marks a pure-background false-positive box.")
    p.add_argument("--low_gradvar_threshold", type=float, default=10.0,
                   help="Local gradient variance below this (with low gray std) "
                        "marks a pure-background false-positive box.")
    p.add_argument("--no_hf_metadata", action="store_true")
    args = p.parse_args(argv)

    work_dir = Path(args.work_dir)
    raw_dir = Path(args.raw_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_hf_metadata:
        _hf_metadata(work_dir)

    val_path = work_dir / "TextVQA_0.5.1_val.json"
    ocr_path = work_dir / "TextVQA_Rosetta_OCR_v0.2_val.json"
    _download_file(VAL_ANN_URL, val_path)
    _download_file(ROSETTA_OCR_URL, ocr_path)

    val_data = json.loads(val_path.read_text(encoding="utf-8"))["data"]
    rosetta_data = json.loads(ocr_path.read_text(encoding="utf-8"))["data"]
    rosetta = {x["image_id"]: x for x in rosetta_data}
    print(
        f"[textvqa] val questions={len(val_data)}, "
        f"rosetta images={len(rosetta)}"
    )

    want_with = None
    if not args.all_records:
        want_with = args.num_samples - args.num_no_ocr
        if args.num_no_ocr < 0 or want_with < 0:
            raise ValueError("num_no_ocr must be in [0, num_samples]")

    prefetch = None
    if args.download_workers > 1:
        prefetch = _prefetch_images(val_data, raw_dir, args.download_workers)

    out_records = []
    image_sizes = {}
    failed_image_ids = set()
    quality_stats = {
        "boxes_seen": 0,
        "empty_word_skipped": 0,
        "flagged_low_quality_boxes": 0,
        "reasons": {},
        "kept_negative_boxes": 0,
        "dropped_extra_low_quality_boxes": 0,
        "output_boxes": 0,
    }
    n_with_ocr = 0
    n_without_ocr = 0
    for idx, rec in enumerate(val_data):
        if (
            not args.all_records
            and n_with_ocr >= want_with
            and n_without_ocr >= args.num_no_ocr
        ):
            break
        info = rosetta.get(rec["image_id"], {})
        has_boxes = _has_boxes(info)
        if not args.all_records:
            if has_boxes and n_with_ocr >= want_with:
                continue
            if not has_boxes and n_without_ocr >= args.num_no_ocr:
                continue
        image_id = rec["image_id"]
        if image_id in failed_image_ids:
            continue
        image_rel = f"images/{image_id}.jpg"
        image_path = raw_dir / "images" / f"{image_id}.jpg"
        if prefetch is not None:
            size, err = prefetch.get(image_id, (None, "not prefetched"))
            if err or size is None:
                failed_image_ids.add(image_id)
                continue
        else:
            try:
                size = _fetch_image(rec, image_path)
            except Exception as exc:
                print(f"[textvqa] WARNING: skip {image_id} ({exc})")
                failed_image_ids.add(image_id)
                continue
        image_sizes[image_id] = size
        with Image.open(image_path) as im:
            gray_image = im.convert("L")
        entry = convert_record(
            rec,
            info,
            image_rel,
            size,
            args.confidence,
            gray_image=gray_image,
            low_std_threshold=args.low_std_threshold,
            low_gradvar_threshold=args.low_gradvar_threshold,
            negative_confidence=args.negative_confidence,
            max_negative_per_record=args.max_negatives_per_record,
            quality_stats=quality_stats,
        )
        if entry["ocr"]:
            n_with_ocr += 1
        else:
            n_without_ocr += 1
        out_records.append(entry)
        if len(out_records) % 500 == 0:
            print(
                f"[textvqa] converted {len(out_records)} records "
                f"(with_ocr={n_with_ocr}, no_ocr={n_without_ocr}, "
                f"failed_images={len(failed_image_ids)})",
                flush=True,
            )

    if args.all_records:
        if not out_records:
            raise RuntimeError("no validation records could be processed")
    else:
        if len(out_records) < args.num_samples:
            raise RuntimeError(
                f"only selected {len(out_records)}/{args.num_samples} samples with "
                f"downloadable images (with_ocr={n_with_ocr}, no_ocr={n_without_ocr})"
            )
        out_records = out_records[:args.num_samples]

    out_json = raw_dir / args.output_json
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_records, f, indent=2, ensure_ascii=False)

    summary = {
        "source_val_json": str(val_path),
        "source_ocr_json": str(ocr_path),
        "all_records": bool(args.all_records),
        "total_val_questions": len(val_data),
        "num_records": len(out_records),
        "with_ocr_boxes": n_with_ocr,
        "without_ocr_boxes": n_without_ocr,
        "unique_images": len(image_sizes),
        "failed_images_count": len(failed_image_ids),
        "failed_image_ids": sorted(failed_image_ids),
        "confidence": args.confidence,
        "negative_confidence": args.negative_confidence,
        "max_negatives_per_record": args.max_negatives_per_record,
        "low_std_threshold": args.low_std_threshold,
        "low_gradvar_threshold": args.low_gradvar_threshold,
        "quality_filter": quality_stats,
        "image_sizes": {k: list(v) for k, v in image_sizes.items()},
        "output_json": str(out_json),
    }
    summary_path = raw_dir / args.summary_json
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    preview = {
        k: v for k, v in summary.items()
        if k not in ("image_sizes", "failed_image_ids")
    }
    print(json.dumps(preview, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
