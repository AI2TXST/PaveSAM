#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
yolo_box_sam3_to_coco_duallabel.py

Pipeline:
    images/ + labels/ (YOLO det bbox txt)
 -> SAM3 segmentation inside each bbox
 -> ONE COCO json that contains:
        - segmentation annotations with label: class_{id}
        - bbox-only annotations with label: class_{id}_box  (for CVAT UI assist)

So in CVAT you can:
    - use *_box rectangles to quickly locate/adjust
    - finalize masks/polygons under class_{id}
    - export YOLO-seg later (and optionally delete *_box if you want zero risk)

Directory:
    images/
    labels/   # YOLO det: cls xc yc w h  (normalized)
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import torch
from sam3.model_builder import build_sam3_image_model


# ----------------------------
# SAM3 wrapper: set_image + predict_one_box (xyxy) -> (mask_uint8, score)
# ----------------------------
class SAM3BoxWrapper:
    def __init__(self, device: Optional[str] = None, bpe_path: Optional[str] = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        if bpe_path is None:
            # default path you used
            bpe_path = "F:/Tao/hf_models/facebook_sam3/merges.txt.gz"
        self.bpe_path = bpe_path

        # IMPORTANT:
        # load_from_HF=True so it fetches correct ckpt/config automatically
        self.model = build_sam3_image_model(
            bpe_path=self.bpe_path,
            device=self.device,
            eval_mode=True,
            checkpoint_path=None,
            load_from_HF=True,
            enable_inst_interactivity=True,
            enable_segmentation=True,
            compile=False,
        )

        self.pred = self.model.inst_interactive_predictor

        # Fix for your environment: predictor内部tracker模型backbone=None，手动注入
        pm = self.pred.model
        for attr in ["backbone", "transformer", "input_geometry_encoder", "segmentation_head", "dot_prod_scoring"]:
            if hasattr(pm, attr) and getattr(pm, attr) is None and hasattr(self.model, attr):
                setattr(pm, attr, getattr(self.model, attr))

        self._image_set = False

    def set_image(self, image_bgr: np.ndarray) -> None:
        if image_bgr is None:
            raise ValueError("image is None (cv2.imread failed?)")
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            self.pred.set_image(img_rgb)
        self._image_set = True

    def predict_one_box(self, box_xyxy: Tuple[float, float, float, float]) -> Tuple[np.ndarray, float]:
        if not self._image_set:
            raise RuntimeError("Call set_image() before predict_one_box().")

        box = np.array([box_xyxy], dtype=np.float32)  # (1, 4)
        with torch.inference_mode():
            masks, scores, _logits = self.pred.predict(box=box, multimask_output=False)

        # masks: (1,H,W) float32 -> uint8 0/1
        mask = (masks[0] > 0.5).astype(np.uint8)
        score = float(scores[0])
        return mask, score


# ----------------------------
# YOLO det label -> pixel bbox
# ----------------------------
def read_yolo_det_labels(txt_path: Path, img_w: int, img_h: int) -> List[Tuple[int, float, float, float, float]]:
    """
    YOLO det line:
        class x_center y_center width height  (normalized)
    return list:
        (cls_id, x1, y1, x2, y2)  pixels
    """
    if not txt_path.is_file():
        return []

    out: List[Tuple[int, float, float, float, float]] = []
    with txt_path.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            parts = s.split()
            if len(parts) < 5:
                print(f"[WARN] invalid line in {txt_path}: {s}")
                continue

            cls_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])

            x_center = xc * img_w
            y_center = yc * img_h
            w_px = w * img_w
            h_px = h * img_h

            x1 = x_center - w_px / 2.0
            y1 = y_center - h_px / 2.0
            x2 = x_center + w_px / 2.0
            y2 = y_center + h_px / 2.0

            # clamp
            x1 = max(0.0, min(img_w - 1.0, x1))
            y1 = max(0.0, min(img_h - 1.0, y1))
            x2 = max(0.0, min(img_w - 1.0, x2))
            y2 = max(0.0, min(img_h - 1.0, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            out.append((cls_id, x1, y1, x2, y2))
    return out


# ----------------------------
# mask -> polygon (largest contour)
# ----------------------------
def mask_to_polygon(mask: np.ndarray, min_area: float = 20.0, max_points: int = 120) -> List[Tuple[float, float]]:
    """
    Return ONE polygon (largest contour) in pixel coords.
    """
    if mask.dtype != np.uint8:
        mask_u8 = (mask > 0.5).astype(np.uint8) * 255
    else:
        mask_u8 = mask * 255

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    largest = contours[0]
    area = cv2.contourArea(largest)
    if area < min_area:
        return []

    pts = largest.reshape(-1, 2)  # (N,2)
    if len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points).astype(int)
        pts = pts[idx]

    if len(pts) < 3:
        return []

    return [(float(x), float(y)) for x, y in pts]


def polygon_area(xs: List[float], ys: List[float]) -> float:
    if len(xs) < 3:
        return 0.0
    x = np.array(xs)
    y = np.array(ys)
    return float(0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def build_categories(class_ids: List[int], names_map: Optional[Dict[int, str]] = None, box_suffix: str = "_box") -> List[Dict]:
    """
    For each cls_id, create TWO COCO categories:
        seg: id = cls_id*2 + 1  name = <name>
        box: id = cls_id*2 + 2  name = <name> + box_suffix
    """
    cats: List[Dict] = []
    for cid in sorted(set(class_ids)):
        base = names_map.get(cid, f"class_{cid}") if names_map else f"class_{cid}"
        seg_id = cid * 2 + 1
        box_id = cid * 2 + 2
        cats.append({"id": seg_id, "name": base, "supercategory": ""})
        cats.append({"id": box_id, "name": f"{base}{box_suffix}", "supercategory": ""})
    return cats


def main():
    parser = argparse.ArgumentParser(description="YOLO box + SAM3 -> COCO with seg label + box-assist label.")
    parser.add_argument("--images-dir", required=True, help="images dir")
    parser.add_argument("--labels-dir", required=True, help="YOLO det labels dir (cls xc yc w h)")
    parser.add_argument("--output-json", required=True, help="output coco json path")
    parser.add_argument("--device", default=None, help="cuda/cpu (default auto)")
    parser.add_argument("--bpe-path", default="F:/Tao/hf_models/facebook_sam3/merges.txt.gz", help="SAM3 BPE merges (.gz) path")
    parser.add_argument("--min-sam-score", type=float, default=0.0, help="if score < threshold, skip seg (still keep box)")
    # backward compatible alias (so your old command won't break)
    parser.add_argument("--min-sam2-score", type=float, default=None, help=argparse.SUPPRESS)

    parser.add_argument("--box-suffix", default="_box", help="suffix for box-only label name")
    parser.add_argument("--save-debug-vis", default=None, help="optional dir to save overlay images")
    args = parser.parse_args()

    # backward-compat: if user still passes --min-sam2-score, use it
    if args.min_sam2_score is not None:
        args.min_sam_score = float(args.min_sam2_score)

    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    output_json = Path(args.output_json)
    debug_dir = Path(args.save_debug_vis) if args.save_debug_vis else None

    # collect images
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    img_paths = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    print(f"[INFO] Found {len(img_paths)} images in {images_dir}")

    sam3 = SAM3BoxWrapper(device=args.device, bpe_path=args.bpe_path)

    coco_images: List[Dict] = []
    coco_anns: List[Dict] = []
    seen_cls: List[int] = []

    img_id = 1
    ann_id = 1

    for img_path in img_paths:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] cannot read image: {img_path}")
            continue
        H, W = img.shape[:2]

        coco_images.append({
            "id": img_id,
            "file_name": img_path.name,
            "width": W,
            "height": H,
        })

        det_txt = labels_dir / f"{img_path.stem}.txt"
        boxes = read_yolo_det_labels(det_txt, W, H)
        if not boxes:
            img_id += 1
            continue

        sam3.set_image(img)

        # optional debug overlay
        vis = img.copy() if debug_dir else None

        for (cls_id, x1, y1, x2, y2) in boxes:
            seen_cls.append(cls_id)

            bbox_coco = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
            box_area = float(bbox_coco[2] * bbox_coco[3])

            # 1) BOX-ONLY annotation (assist)
            box_cat_id = cls_id * 2 + 2
            coco_anns.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": box_cat_id,
                "bbox": bbox_coco,
                "segmentation": [],
                "area": box_area,
                "iscrowd": 0,
            })
            ann_id += 1

            # 2) SEG annotation (from SAM3)
            mask, score = sam3.predict_one_box((x1, y1, x2, y2))
            if score < args.min_sam_score:
                continue

            poly = mask_to_polygon(mask)
            if not poly:
                continue

            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            seg_flat: List[float] = []
            for xx, yy in zip(xs, ys):
                seg_flat.extend([float(xx), float(yy)])

            area = polygon_area(xs, ys)
            if area <= 0:
                continue

            seg_cat_id = cls_id * 2 + 1
            coco_anns.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": seg_cat_id,
                "bbox": bbox_coco,              # bbox uses YOLO box (not derived from mask)
                "segmentation": [seg_flat],
                "area": float(area),
                "iscrowd": 0,
            })
            ann_id += 1

            if vis is not None:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
                pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
                cv2.putText(vis, f"cls={cls_id} sc={score:.2f}",
                            (int(x1), max(0, int(y1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

        if debug_dir is not None and vis is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_dir / f"{img_path.stem}_vis.png"), vis)

        img_id += 1

    cats = build_categories(seen_cls, names_map=None, box_suffix=args.box_suffix)

    coco = {
        "images": coco_images,
        "annotations": coco_anns,
        "categories": cats,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2, ensure_ascii=False)

    print(f"[OK] COCO saved: {output_json}")
    print(f"[INFO] images={len(coco_images)} anns={len(coco_anns)} cats={len(cats)}")
    print("[INFO] In CVAT you should see labels like: class_0 and class_0_box, class_1 and class_1_box ...")


if __name__ == "__main__":
    main()
