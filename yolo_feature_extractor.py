import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

try:
    from ultralytics import YOLO
except Exception as exc:  # pragma: no cover - dependency import guard
    YOLO = None


def configure_logging(verbosity: int) -> None:
    level = logging.DEBUG if verbosity > 0 else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s %(levelname)s: %(message)s',
        stream=sys.stdout,
    )


def list_frame_dirs(frames_root: str) -> List[str]:
    """
    Return list of leaf directories containing frames.
    Expected layout: frames_root/<class>/<video_id>/frame_*.jpg
    """
    leaves: List[str] = []
    for class_dir in sorted(Path(frames_root).glob('*')):
        if not class_dir.is_dir():
            continue
        for video_dir in sorted(class_dir.glob('*')):
            if video_dir.is_dir():
                leaves.append(str(video_dir))
    return leaves


def detect_yolo_features(model: 'YOLO', image_bgr: np.ndarray, max_detections: int, keep_classes: List[int] | None) -> np.ndarray:
    """
    Run YOLO inference and return a fixed-size feature vector derived from detections.
    We aggregate per-class counts, mean confidence, and top-K confidences.
    """
    results = model.predict(image_bgr[:, :, ::-1], verbose=False)  # expects RGB
    if not results:
        # 2 (count, mean_conf) + max_detections (top-K) + 80 (COCO per-class counts)
        return np.zeros(2 + max_detections + 80, dtype=np.float32)
    r = results[0]
    if r.boxes is None or r.boxes.data is None or len(r.boxes) == 0:
        return np.zeros(2 + max_detections + 80, dtype=np.float32)

    boxes = r.boxes
    conf = boxes.conf.cpu().numpy() if hasattr(boxes, 'conf') else np.array([])
    cls = boxes.cls.cpu().numpy().astype(int) if hasattr(boxes, 'cls') else np.array([], dtype=int)

    if keep_classes is not None and len(keep_classes) > 0:
        mask = np.isin(cls, np.array(keep_classes))
        conf = conf[mask]
        cls = cls[mask]

    # Aggregates
    count = len(conf)
    mean_conf = float(np.mean(conf)) if count > 0 else 0.0
    topk = np.sort(conf)[-max_detections:] if count > 0 else np.zeros((0,), dtype=np.float32)
    if topk.shape[0] < max_detections:
        topk = np.pad(topk, (max_detections - topk.shape[0], 0)).astype(np.float32)

    # Per-class counts for first 80 classes (COCO)
    per_class_counts = np.zeros((80,), dtype=np.float32)
    if count > 0:
        clamped = np.clip(cls, 0, 79)
        for c in clamped:
            per_class_counts[c] += 1.0

    feature = np.concatenate([
        np.array([count, mean_conf], dtype=np.float32),
        topk.astype(np.float32),
        per_class_counts,
    ])
    return feature


def process_video_dir(model: 'YOLO', video_dir: str, out_path: str, max_frames: int, stride: int, max_detections: int, keep_classes: List[int] | None) -> None:
    if os.path.exists(out_path):
        logging.info("Skipping existing features: %s", out_path)
        return
    frame_paths = sorted(Path(video_dir).glob('frame_*.jpg'))
    if not frame_paths:
        logging.warning("No frames found in %s", video_dir)
        return
    frames_to_use = frame_paths[::max(1, stride)][:max_frames] if max_frames > 0 else frame_paths[::max(1, stride)]
    feats: List[np.ndarray] = []
    for fp in tqdm(frames_to_use, desc=f"YOLO {Path(video_dir).name}", leave=False):
        img = cv2.imread(str(fp))
        if img is None:
            logging.warning("Failed to read image: %s", fp)
            continue
        vec = detect_yolo_features(model, img, max_detections=max_detections, keep_classes=keep_classes)
        feats.append(vec)
    if not feats:
        logging.warning("No features extracted for %s", video_dir)
        return
    arr = np.stack(feats, axis=0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, arr)
    logging.info("Saved YOLO features: %s (shape=%s)", out_path, arr.shape)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract YOLO-based features from extracted frames.")
    parser.add_argument('--frames_root', type=str, default='/home/student/Desktop/frames', help='Root frames directory produced by frame_extractor.py')
    parser.add_argument('--out_root', type=str, default='/home/student/Desktop/yolo_features', help='Output directory to save YOLO features (.npy)')
    parser.add_argument('--yolo_weights', type=str, default='yolov8n.pt', help='Path or name of YOLO weights')
    parser.add_argument('--device', type=str, default='cuda', help='cuda, cpu, or auto')
    parser.add_argument('--stride', type=int, default=1, help='Use every Nth frame')
    parser.add_argument('--max_frames', type=int, default=128, help='Max frames per video (0 for all)')
    parser.add_argument('--max_detections', type=int, default=20, help='Top-K confidences to include')
    parser.add_argument('--keep_classes', type=int, nargs='*', default=None, help='Optional list of class ids to keep (COCO indices)')
    parser.add_argument('-v', '--verbose', action='count', default=0, help='Increase verbosity')
    args = parser.parse_args()

    configure_logging(args.verbose)
    if YOLO is None:
        raise RuntimeError("ultralytics not installed. Please install requirements.txt")

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = YOLO(args.yolo_weights)
    model.to(device)

    video_dirs = list_frame_dirs(args.frames_root)
    if not video_dirs:
        logging.error("No video frame directories found under %s", args.frames_root)
        sys.exit(1)

    for vd in tqdm(video_dirs, desc='YOLO feature extraction'):
        class_name = Path(vd).parent.name
        video_id = Path(vd).name
        out_dir = os.path.join(args.out_root, class_name)
        out_path = os.path.join(out_dir, f"{video_id}.npy")
        process_video_dir(
            model=model,
            video_dir=vd,
            out_path=out_path,
            max_frames=args.max_frames,
            stride=args.stride,
            max_detections=args.max_detections,
            keep_classes=args.keep_classes,
        )


if __name__ == '__main__':
    main()


