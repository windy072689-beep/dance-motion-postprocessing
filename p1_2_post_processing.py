#골반보정
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_keypoints"
OUT_DIR = ROOT / "data" / "processed"
HIP_TILT_STRENGTH = 2.0

def load_track(path):
    with np.load(path, allow_pickle=False) as archive:
        table = pd.DataFrame(archive["data"], columns=[
            "frame", "landmark", "x", "y", "z", "visibility"
        ]).sort_values(["frame", "landmark"])
    ids = table["frame"].unique()
    expected = np.tile(np.arange(33), len(ids))
    if not len(ids) or not np.array_equal(table.landmark.to_numpy(), expected) or not (table.groupby("frame").size() == 33).all():
        raise ValueError(f"{path}: 프레임당 33개 관절이 필요합니다.")
    seq = table[["x", "y", "z"]].to_numpy(dtype=float).reshape(-1, 33, 3)
    if not np.isfinite(seq).all():
        raise ValueError(f"{path}: 좌표에 NaN 또는 무한대가 있습니다.")
    return ids, seq


def load_raw_keypoints(npz_path):
    return load_track(npz_path)[1]


def create_height_corrected_target(raw_seq):
    seq = raw_seq.copy()
    ground = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] = np.maximum(seq[:, :, 1] - ground[:, None], 0)
    return seq


def video_angles(video):
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Cannot open {video}")
    angles = []
    try:
        with mp.solutions.pose.Pose(model_complexity=1, smooth_landmarks=False) as pose:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                result = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                angle = np.nan
                if result.pose_landmarks:
                    a, b = result.pose_landmarks.landmark[23:25]
                    h, w = image.shape[:2]
                    dx, dy = (a.x-b.x)*w, (b.y-a.y)*h
                    if min(a.visibility,b.visibility) >= 0.5 and abs(dx) >= 4:
                        angle = (np.degrees(np.arctan2(dy,dx))+90)%180-90
                angles.append(angle)
    finally:
        cap.release()
    if not np.isfinite(angles).any():
        raise ValueError("No reliable hip detections in the video")
    return np.array(angles)


def refine_hips(raw_seq, frame_ids, angles):
    result = raw_seq.copy()
    hips = raw_seq[:, [23, 24], :2]
    delta = hips[:, 0] - hips[:, 1]
    current = np.degrees(np.arctan2(delta[:,1],delta[:,0]))
    ids = frame_ids.astype(int)
    if ids.min() < 0 or ids.max() >= len(angles):
        raise ValueError("NPZ frame numbers do not match video length")
    desired = angles[ids]
    radians = np.radians(desired)
    # Scale the slope so steep angles remain within the original direction.
    desired = np.degrees(np.arctan2(HIP_TILT_STRENGTH * np.sin(radians), np.cos(radians)))
    rotation = np.where(np.isfinite(desired), (desired-current+90)%180-90, 0)
    print(f"Video-guided poses: {np.isfinite(desired).sum()}/{len(ids)}")
    active = rotation != 0
    theta = np.radians(rotation[active])
    half = delta[active] / 2
    turned = np.column_stack((half[:, 0]*np.cos(theta) - half[:, 1]*np.sin(theta),
                              half[:, 0]*np.sin(theta) + half[:, 1]*np.cos(theta)))
    center = hips[active].mean(axis=1)
    result[active, 23, :2] = center + turned
    result[active, 24, :2] = center - turned
    return result


def export_unity_csv(motion, output_path):
    frames, joints, _ = motion.shape
    table = pd.DataFrame(motion.reshape(-1, 3), columns=["x", "y", "z"])
    table.insert(0, "landmark", np.tile(np.arange(joints), frames))
    table.insert(0, "frame", np.repeat(np.arange(frames), joints))
    table["visibility"] = 1.0  # 수업 CSV 형식과 동일
    table.to_csv(output_path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-view", action="store_true")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ids, raw = load_track(RAW_DIR / "dance_jh.npz")
    angles = video_angles(ROOT / "data" / "raw_videos" / "dance_jh.mp4")
    result = refine_hips(create_height_corrected_target(raw), ids, angles)
    np.save(OUT_DIR / "dance_jh_hips_full.npy", result)
    export_unity_csv(result, OUT_DIR / "dance_jh_hips_full.csv")
    print("Saved:", OUT_DIR / "dance_jh_hips_full.npy")
    if not args.no_view:
        sys.path.insert(0, str(ROOT))
        from utils.viser_test import PoseViser
        PoseViser(fps=24).play_sequence(result)


if __name__ == "__main__":
    main()