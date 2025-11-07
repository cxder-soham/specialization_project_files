import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
from tqdm import tqdm


def configure_logging(verbosity: int) -> None:
    level = logging.DEBUG if verbosity > 0 else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s %(levelname)s: %(message)s',
        stream=sys.stdout,
    )


def load_train_ids(train_json_path: str) -> List[str]:
    if not os.path.exists(train_json_path):
        raise FileNotFoundError(f"Train JSON not found: {train_json_path}")
    with open(train_json_path, 'r') as f:
        data = json.load(f)
    # Keys are video ids without extension (e.g., Abuse001_x264)
    return list(data.keys())


def build_video_index(videos_root: str) -> Dict[str, str]:
    """
    Index videos by their stem name (without extension) to absolute paths.
    Ex: Abuse001_x264.mp4 -> key: Abuse001_x264
    """
    if not os.path.isdir(videos_root):
        raise NotADirectoryError(f"Videos root not found: {videos_root}")
    index: Dict[str, str] = {}
    for root, _dirs, files in os.walk(videos_root):
        for fname in files:
            if not fname.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                continue
            stem = os.path.splitext(fname)[0]
            abs_path = os.path.join(root, fname)
            # Prefer first occurrence; if duplicates exist, log warning
            if stem in index and index[stem] != abs_path:
                logging.warning("Duplicate video stem '%s' found at '%s' (existing: '%s')", stem, abs_path, index[stem])
            index.setdefault(stem, abs_path)
    if not index:
        logging.warning("No videos indexed under %s", videos_root)
    return index


def extract_frames_from_video(video_path: str, out_dir: str, sample_every_n: int, resize_to: Tuple[int, int] | None) -> int:
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logging.error("Failed to open video: %s", video_path)
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_idx = 0
    saved_count = 0
    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc=f"Frames {Path(video_path).name}", leave=False)
    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if frame_idx % sample_every_n == 0:
                if resize_to is not None:
                    width, height = resize_to
                    if width > 0 and height > 0:
                        frame_bgr = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)
                frame_name = f"frame_{frame_idx:06d}.jpg"
                cv2.imwrite(os.path.join(out_dir, frame_name), frame_bgr)
                saved_count += 1
            frame_idx += 1
            if total_frames > 0:
                pbar.update(1)
    finally:
        pbar.close()
        cap.release()
    return saved_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from UCFCrime videos listed in train JSON.")
    parser.add_argument('--train_json', type=str, default='/home/student/Desktop/Dataset/UCFCrime_Train.json', help='Path to UCFCrime_Train.json')
    parser.add_argument('--videos_root', type=str, default='/home/student/Desktop/Dataset/UCF_Crimes/UCF_Crimes/Videos', help='Root directory containing class subfolders with videos')
    parser.add_argument('--output_frames', type=str, default='/home/student/Desktop/frames', help='Output root to save frames')
    parser.add_argument('--sample_every_n', type=int, default=5, help='Save 1 frame every N frames')
    parser.add_argument('--resize_width', type=int, default=0, help='Resize width (0 to keep original)')
    parser.add_argument('--resize_height', type=int, default=0, help='Resize height (0 to keep original)')
    parser.add_argument('-v', '--verbose', action='count', default=0, help='Increase verbosity')
    args = parser.parse_args()

    configure_logging(args.verbose)

    resize_to = None
    if args.resize_width > 0 and args.resize_height > 0:
        resize_to = (args.resize_width, args.resize_height)

    train_ids = set(load_train_ids(args.train_json))
    video_index = build_video_index(args.videos_root)

    missing = [vid for vid in train_ids if vid not in video_index]
    if missing:
        # Only warn; continue for those available
        logging.warning("%d training video ids missing on disk. First 5: %s", len(missing), missing[:5])

    Path(args.output_frames).mkdir(parents=True, exist_ok=True)

    processed = 0
    total_saved = 0
    for vid in tqdm(sorted(train_ids), desc='Extracting frames (train set)'):
        if vid not in video_index:
            continue
        video_path = video_index[vid]
        # Preserve class folder structure under output
        class_name = Path(video_path).parent.name
        out_dir = os.path.join(args.output_frames, class_name, vid)
        saved = extract_frames_from_video(video_path, out_dir, args.sample_every_n, resize_to)
        total_saved += saved
        processed += 1

    logging.info("Completed. Processed %d videos. Saved %d frames to %s", processed, total_saved, args.output_frames)


if __name__ == '__main__':
    main()


