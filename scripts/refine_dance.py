"""Dance-specific, frame-number-aware corrections for dance_jh."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


# Targets are measured as screen angles: x grows right and screen y grows down.
# They are editable here. Frame values refer to source MP4 frame numbers.
ANGLE_TARGETS = {
    "pelvis": {"targets": {103: 20.0}, "window": (83, 123)},
    "shoulder": {"targets": {454: 12.0, 457: 0.0}, "window": (439, 472)},
}

# Manually reviewed against the source video. Both feet stay planted in these
# intervals while the upper body moves; adjacent dance steps are not constrained.
CONTACT_INTERVALS = [
    {"start": 338, "end": 346, "feet": ("left", "right"), "fade": 2},
    {"start": 450, "end": 462, "feet": ("left", "right"), "fade": 3},
]

# v2 is intentionally conservative: no 2D video angle is imposed by default.
# Set the pelvis option to a small signed world-y difference only after visual
# calibration. The correction is local to hips 23/24 and keeps their midpoint.
PELVIS_LOCAL_CORRECTION_V2 = False
PELVIS_RIGHT_MINUS_LEFT_Y_M_V2 = 0.0
SHOULDER_CORRECTION_V2 = False
CONTACT_INTERVALS_V2 = [
    # Contact was reviewed in the source MP4 at these frame ranges. It confirms
    # visible floor contact, not a fixed world-space foot position, so X/Z is
    # deliberately left unconstrained.
    {"start": 338, "end": 346, "feet": ("left", "right"),
     # Visual review confirmed floor contact, but not a stationary horizontal
     # foot plant. Correct height only; preserve each foot's measured X/Z path.
     "vertical_feet": ("left", "right"), "lock_xz_feet": (), "fade": 2, "transition": 8},
    {"start": 450, "end": 462, "feet": ("left", "right"),
     "vertical_feet": ("left", "right"), "lock_xz_feet": (), "fade": 3, "transition": 8},
]

FEET = {
    "left": {"hip": 23, "knee": 25, "ankle": 27, "heel": 29, "toe": 31},
    "right": {"hip": 24, "knee": 26, "ankle": 28, "heel": 30, "toe": 32},
}


def _wrap_line_angle(degrees: float) -> float:
    """Normalize an unoriented line angle to [-90, 90)."""
    return (degrees + 90.0) % 180.0 - 90.0


def measure_screen_angle(pose: np.ndarray, a: int, b: int) -> float:
    """Front-view angle of a joint line, with endpoints ordered left-to-right."""
    if pose[a, 0] <= pose[b, 0]:
        left, right = pose[a], pose[b]
    else:
        left, right = pose[b], pose[a]
    return _wrap_line_angle(math.degrees(math.atan2(-(right[1] - left[1]), right[0] - left[0])))


def _smoothstep(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def _smooth_key_offsets(frames: np.ndarray, baseline: np.ndarray, a: int, b: int,
                        targets: dict[int, float], window: tuple[int, int]) -> np.ndarray:
    keys = sorted(targets)
    frame_to_i = {int(frame): i for i, frame in enumerate(frames)}
    if any(key not in frame_to_i for key in keys):
        missing = [key for key in keys if key not in frame_to_i]
        raise ValueError(f"Angle keyframe(s) absent from NPZ: {missing}")
    offsets = {
        key: _wrap_line_angle(targets[key] - measure_screen_angle(baseline[frame_to_i[key]], a, b))
        for key in keys
    }
    start, end = window
    result = np.zeros(len(frames), dtype=np.float64)
    for i, frame in enumerate(frames.astype(int)):
        if frame < start or frame > end:
            continue
        if frame <= keys[0]:
            t = (frame - start) / max(1, keys[0] - start)
            result[i] = offsets[keys[0]] * _smoothstep(t)
        elif frame >= keys[-1]:
            t = (end - frame) / max(1, end - keys[-1])
            result[i] = offsets[keys[-1]] * _smoothstep(t)
        else:
            for left_key, right_key in zip(keys[:-1], keys[1:]):
                if left_key <= frame <= right_key:
                    t = _smoothstep((frame - left_key) / max(1, right_key - left_key))
                    result[i] = offsets[left_key] * (1.0 - t) + offsets[right_key] * t
                    break
    return result


def _rotate_pose_about_support(pose: np.ndarray, screen_degrees: float) -> np.ndarray:
    """Rotate the full pose in the front plane, pinning its lowest plantar point."""
    if abs(screen_degrees) < 1e-12:
        return pose.copy()
    plantar = [29, 30, 31, 32]
    anchor_joint = plantar[int(np.argmin(pose[plantar, 1]))]
    anchor = pose[anchor_joint, :2].copy()
    # Screen angle is opposite the mathematical x-right/y-up angle.
    theta = math.radians(-screen_degrees)
    c, s = math.cos(theta), math.sin(theta)
    out = pose.copy()
    rel = out[:, :2] - anchor
    out[:, 0] = anchor[0] + c * rel[:, 0] - s * rel[:, 1]
    out[:, 1] = anchor[1] + s * rel[:, 0] + c * rel[:, 1]
    return out


def _contact_weight(frame: int, start: int, end: int, fade: int) -> float:
    # A v2 interval denotes the manually confirmed full-contact core. Blend in
    # and out over extra frames so foot constraints do not switch on/off sharply.
    if isinstance(start, dict):
        interval = start
        if "transition" in interval:
            start, end, fade = interval["start"], interval["end"], interval["transition"]
            blend_start, blend_end = start-fade, end+fade
            if frame < blend_start or frame > blend_end:
                return 0.0
            if frame < start:
                return _smoothstep((frame-blend_start)/max(1,fade))
            if frame > end:
                return _smoothstep((blend_end-frame)/max(1,fade))
            return 1.0
        start, end, fade = interval["start"], interval["end"], interval["fade"]
    if frame < start or frame > end:
        return 0.0
    if fade <= 0:
        return 1.0
    return min(_smoothstep((frame - start) / fade),
               _smoothstep((end - frame) / fade), 1.0)


def _root_translation_for_contacts(pose: np.ndarray, centers: dict[str, np.ndarray],
                                   interval: dict, frame: int) -> np.ndarray:
    """Small whole-body translation that makes all planted ankles reachable."""
    if _contact_weight(frame, interval, interval["end"], interval["fade"]) <= 0:
        return np.zeros(3)
    constraints = []
    vertical_feet = set(interval.get("vertical_feet", interval["feet"]))
    lock_xz_feet = set(interval.get("lock_xz_feet", interval["feet"]))
    for side in interval["feet"]:
        ids = FEET[side]
        heel, toe = ids["heel"], ids["toe"]
        center = (pose[heel] + pose[toe]) / 2.0
        shift = np.array([
            centers[side][0] - center[0] if side in lock_xz_feet else 0.0,
            -min(pose[heel, 1], pose[toe, 1]) if side in vertical_feet else 0.0,
            centers[side][1] - center[2] if side in lock_xz_feet else 0.0,
        ])
        ankle_target = pose[ids["ankle"]] + shift
        thigh = float(np.linalg.norm(pose[ids["knee"]] - pose[ids["hip"]]))
        shin = float(np.linalg.norm(pose[ids["ankle"]] - pose[ids["knee"]]))
        constraints.append((pose[ids["hip"]], ankle_target,
                            abs(thigh - shin) + 1e-7, thigh + shin - 1e-7))
    translation = np.zeros(3)
    # Alternating projection onto each hip-to-ankle reach shell.
    for _ in range(64):
        largest_error = 0.0
        for hip, ankle, min_reach, max_reach in constraints:
            vec = ankle - (hip + translation)
            distance = float(np.linalg.norm(vec))
            if distance < 1e-12:
                continue
            if distance > max_reach:
                error = distance - max_reach
                translation += vec / distance * error
            elif distance < min_reach:
                error = min_reach - distance
                translation -= vec / distance * error
            else:
                error = 0.0
            largest_error = max(largest_error, error)
        if largest_error < 1e-6:
            break
    return translation


def _solve_knee(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray,
                thigh: float, shin: float):
    """Two-bone IK preserving thigh/shin lengths, choosing the original bend plane."""
    axis_vec = ankle - hip
    distance = float(np.linalg.norm(axis_vec))
    if distance < 1e-10:
        axis_vec = knee - hip
        distance = float(np.linalg.norm(axis_vec))
    if distance < 1e-10:
        return knee.copy(), ankle.copy(), False
    axis = axis_vec / distance
    low = abs(thigh - shin) + 1e-8
    high = max(low, thigh + shin - 1e-8)
    feasible_distance = min(high, max(low, distance))
    adjusted_ankle = ankle.copy()
    reachable = abs(feasible_distance - distance) < 1e-7
    if not reachable:
        adjusted_ankle = hip + axis * feasible_distance
        distance = feasible_distance
        axis = (adjusted_ankle - hip) / distance
    along = (thigh * thigh - shin * shin + distance * distance) / (2.0 * distance)
    height = math.sqrt(max(0.0, thigh * thigh - along * along))
    perp = (knee - hip) - np.dot(knee - hip, axis) * axis
    norm = float(np.linalg.norm(perp))
    if norm < 1e-10:
        ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < .9 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(axis, ref)
        norm = float(np.linalg.norm(perp))
    perp /= max(norm, 1e-12)
    return hip + axis * along + perp * height, adjusted_ankle, reachable


def _apply_contact(frame_pose: np.ndarray, target_centers: dict[str, np.ndarray],
                   interval: dict, frame: int) -> tuple[np.ndarray, int]:
    out = frame_pose.copy()
    weight = _contact_weight(frame, interval, interval["end"], interval["fade"])
    if weight <= 0:
        return out, 0
    unreachable = 0
    for side in interval["feet"]:
        ids = FEET[side]
        heel, toe = ids["heel"], ids["toe"]
        center = (out[heel] + out[toe]) / 2.0
        bottom_y = min(out[heel, 1], out[toe, 1])
        desired = target_centers[side]
        lock_xz = side in set(interval.get("lock_xz_feet", interval["feet"]))
        lock_y = side in set(interval.get("vertical_feet", interval["feet"]))
        shift = np.array([
            desired[0] - center[0] if lock_xz else 0.0,
            -bottom_y if lock_y else 0.0,
            desired[1] - center[2] if lock_xz else 0.0,
        ]) * weight
        ankle, knee, hip = ids["ankle"], ids["knee"], ids["hip"]
        thigh_length = float(np.linalg.norm(out[knee] - out[hip]))
        shin_length = float(np.linalg.norm(out[ankle] - out[knee]))
        # Do not stretch the leg to satisfy an impossible foot target. Find the
        # strongest fraction of the desired shift that the original two bone
        # lengths can reach; report any clipped requests to the caller.
        original_ankle = out[ankle].copy()
        low, high = 0.0, 1.0
        max_reach = thigh_length + shin_length - 1e-7
        min_reach = abs(thigh_length - shin_length) + 1e-7
        requested = original_ankle + shift
        distance = float(np.linalg.norm(requested - out[hip]))
        if distance > max_reach or distance < min_reach:
            for _ in range(32):
                mid = (low + high) / 2.0
                candidate = original_ankle + shift * mid
                d = float(np.linalg.norm(candidate - out[hip]))
                if min_reach <= d <= max_reach:
                    low = mid
                else:
                    high = mid
            shift *= low
            unreachable += 1
        out[ankle] += shift
        out[heel] += shift
        out[toe] += shift
        solved_knee, solved_ankle, _ = _solve_knee(
            out[hip], out[knee], out[ankle], thigh_length, shin_length
        )
        correction = solved_ankle - out[ankle]
        out[ankle] = solved_ankle
        out[heel] += correction
        out[toe] += correction
        out[knee] = solved_knee
    return out, unreachable


def refine_dance_sequence(target_seq: np.ndarray, frame_numbers: Iterable[int]):
    """Return added corrections plus reports; never mutates the class target array."""
    frames = np.asarray(list(frame_numbers), dtype=int)
    if target_seq.ndim != 3 or target_seq.shape[1:] != (33, 3):
        raise ValueError(f"Expected (T,33,3), got {target_seq.shape}")
    if len(frames) != len(target_seq) or len(np.unique(frames)) != len(frames):
        raise ValueError("Frame-number list must be unique and match target sequence length")
    hip_offsets = _smooth_key_offsets(frames, target_seq, 23, 24,
                                      ANGLE_TARGETS["pelvis"]["targets"],
                                      ANGLE_TARGETS["pelvis"]["window"])
    shoulder_offsets = _smooth_key_offsets(frames, target_seq, 11, 12,
                                           ANGLE_TARGETS["shoulder"]["targets"],
                                           ANGLE_TARGETS["shoulder"]["window"])
    rotation = hip_offsets + shoulder_offsets
    rotated = np.stack([_rotate_pose_about_support(pose, float(angle))
                        for pose, angle in zip(target_seq, rotation)])

    frame_to_i = {int(frame): i for i, frame in enumerate(frames)}
    contact_targets = []
    for interval in CONTACT_INTERVALS:
        indexes = [frame_to_i[f] for f in range(interval["start"], interval["end"] + 1)
                   if f in frame_to_i]
        if not indexes:
            raise ValueError(f"Contact interval has no NPZ poses: {interval}")
        centers = {}
        for side in interval["feet"]:
            heel, toe = FEET[side]["heel"], FEET[side]["toe"]
            centers[side] = np.median((target_seq[indexes, heel] + target_seq[indexes, toe]) / 2.0, axis=0)[[0, 2]]
        contact_targets.append(centers)

    refined = rotated.copy()
    unreachable_count = 0
    root_shifts = np.zeros((len(frames), 3), dtype=np.float64)
    for i, frame in enumerate(frames):
        for interval, centers in zip(CONTACT_INTERVALS, contact_targets):
            weight = _contact_weight(int(frame), interval["start"], interval["end"], interval["fade"])
            root_shift = _root_translation_for_contacts(refined[i], centers, interval, int(frame))
            refined[i] += root_shift * weight
            root_shifts[i] += root_shift * weight
            refined[i], unreachable = _apply_contact(refined[i], centers, interval, int(frame))
            unreachable_count += unreachable
    report = {
        "hip_offsets": hip_offsets,
        "shoulder_offsets": shoulder_offsets,
        "rotation_offsets": rotation,
        "unreachable_ik_adjustments": unreachable_count,
        "max_root_translation": float(np.max(np.linalg.norm(root_shifts, axis=1))),
        "contact_targets": contact_targets,
    }
    allowed = (np.abs(rotation) > 1e-12)
    for interval in CONTACT_INTERVALS:
        allowed |= np.asarray([
            _contact_weight(int(frame), interval["start"], interval["end"], interval["fade"]) > 0
            for frame in frames
        ])
    untouched = ~allowed
    report["untouched_frame_count"] = int(np.count_nonzero(untouched))
    report["max_untouched_change"] = (
        float(np.max(np.abs(refined[untouched] - target_seq[untouched]))) if untouched.any() else 0.0
    )
    return refined, report


def contact_metrics(sequence: np.ndarray, frames: Iterable[int], interval: dict, side: str):
    frame_list = np.asarray(list(frames), dtype=int)
    indexes = np.where((frame_list >= interval["start"]) & (frame_list <= interval["end"]))[0]
    ids = FEET[side]
    heel, toe = ids["heel"], ids["toe"]
    plantar_bottom = np.minimum(sequence[indexes, heel, 1], sequence[indexes, toe, 1])
    center = (sequence[indexes, heel] + sequence[indexes, toe]) / 2.0
    travel = float(np.linalg.norm(np.diff(center[:, [0, 2]], axis=0), axis=1).sum()) if len(indexes) > 1 else 0.0
    core = indexes[[
        _contact_weight(int(frame_list[i]), interval, interval["end"], interval["fade"]) >= 0.999
        for i in indexes
    ]]
    core_bottom = np.minimum(sequence[core, heel, 1], sequence[core, toe, 1]) if len(core) else np.array([])
    core_center = (sequence[core, heel] + sequence[core, toe]) / 2.0 if len(core) else np.empty((0, 3))
    core_travel = float(np.linalg.norm(np.diff(core_center[:, [0, 2]], axis=0), axis=1).sum()) if len(core) > 1 else 0.0
    return {"mean_floor_error": float(np.mean(np.abs(plantar_bottom))),
            "max_floor_error": float(np.max(np.abs(plantar_bottom))),
            "core_mean_floor_error": float(np.mean(np.abs(core_bottom))) if len(core) else float("nan"),
            "core_max_floor_error": float(np.max(np.abs(core_bottom))) if len(core) else float("nan"),
            "core_cumulative_xz": core_travel,
            "cumulative_xz": travel}


def bone_length_changes(before: np.ndarray, after: np.ndarray):
    edges = [(23,25,"left thigh"),(25,27,"left shin"),(27,29,"left ankle-heel"),
             (29,31,"left heel-toe"),(24,26,"right thigh"),(26,28,"right shin"),
             (28,30,"right ankle-heel"),(30,32,"right heel-toe"),
             (11,23,"left torso"),(12,24,"right torso"),(11,12,"shoulder width"),
             (23,24,"hip width")]
    result = []
    for a, b, name in edges:
        l0 = np.linalg.norm(before[:, a] - before[:, b], axis=1)
        l1 = np.linalg.norm(after[:, a] - after[:, b], axis=1)
        result.append((name, float(np.max(np.abs(l1-l0))), float(np.percentile(np.abs(l1-l0),95))))
    return result


def _apply_local_pelvis_height_delta(pose: np.ndarray, delta_y_m: float):
    """Move only hips 23/24 symmetrically; pin torso's head/shoulders in place."""
    out = pose.copy()
    hip_ids = [23, 24]
    left = hip_ids[int(np.argmin(out[hip_ids, 0]))]
    right = hip_ids[1] if left == hip_ids[0] else hip_ids[0]
    leg_data = []
    for side in ("left", "right"):
        ids = FEET[side]
        leg_data.append((ids, float(np.linalg.norm(out[ids["knee"]]-out[ids["hip"]])),
                         float(np.linalg.norm(out[ids["ankle"]]-out[ids["knee"]]))))
    # delta is the added world-y difference right minus left. Midpoint is fixed.
    out[left, 1] -= delta_y_m / 2.0
    out[right, 1] += delta_y_m / 2.0
    unreachable = 0
    for ids, thigh, shin in leg_data:
        knee, ankle, reachable = _solve_knee(
            out[ids["hip"]], out[ids["knee"]], out[ids["ankle"]], thigh, shin
        )
        if not reachable:
            unreachable += 1
        out[ids["knee"]] = knee
    return out, unreachable


def _rotate_upper_body_local(pose: np.ndarray, screen_degrees: float):
    """Rotate shoulders, arms and head only; pelvis and feet are not globally rotated."""
    out = pose.copy()
    if abs(screen_degrees) < 1e-12:
        return out
    center = np.mean(out[[11, 12], :2], axis=0)
    theta = math.radians(-screen_degrees)
    c, s = math.cos(theta), math.sin(theta)
    upper = out[:23, :2] - center
    out[:23, 0] = center[0] + c * upper[:, 0] - s * upper[:, 1]
    out[:23, 1] = center[1] + s * upper[:, 0] + c * upper[:, 1]
    return out


def refine_dance_v2_sequence(
    target_seq: np.ndarray,
    frame_numbers: Iterable[int],
    *,
    pelvis_enabled: bool = PELVIS_LOCAL_CORRECTION_V2,
    pelvis_right_minus_left_y_m: float = PELVIS_RIGHT_MINUS_LEFT_Y_M_V2,
    shoulder_enabled: bool = SHOULDER_CORRECTION_V2,
    contacts_enabled: bool = True,
):
    """Conservative v2: local pelvis control, optional independent shoulder control,
    and only explicitly reviewed foot-contact intervals.
    """
    frames = np.asarray(list(frame_numbers), dtype=int)
    if target_seq.ndim != 3 or target_seq.shape[1:] != (33, 3):
        raise ValueError(f"Expected (T,33,3), got {target_seq.shape}")
    if len(frames) != len(target_seq) or len(np.unique(frames)) != len(frames):
        raise ValueError("Frame IDs must be unique and match the sequence")
    frame_to_i = {int(frame): i for i, frame in enumerate(frames)}
    if pelvis_enabled and abs(pelvis_right_minus_left_y_m) > 0.02:
        raise ValueError("Keep local pelvis height difference within +/-0.02 m")

    out = target_seq.copy()
    pelvis_weights = np.zeros(len(frames), dtype=np.float64)
    pelvis_interval = (83, 103, 123)
    if pelvis_enabled and abs(pelvis_right_minus_left_y_m) > 0:
        start, key, end = pelvis_interval
        for i, frame in enumerate(frames.astype(int)):
            if start <= frame <= key:
                pelvis_weights[i] = _smoothstep((frame-start)/max(1,key-start))
            elif key < frame <= end:
                pelvis_weights[i] = _smoothstep((end-frame)/max(1,end-key))
            if pelvis_weights[i] > 0:
                out[i], _ = _apply_local_pelvis_height_delta(
                    out[i], pelvis_right_minus_left_y_m * pelvis_weights[i]
                )

    shoulder_offsets = np.zeros(len(frames), dtype=np.float64)
    if shoulder_enabled:
        shoulder_offsets = _smooth_key_offsets(
            frames, target_seq, 11, 12, ANGLE_TARGETS["shoulder"]["targets"],
            ANGLE_TARGETS["shoulder"]["window"]
        )
        for i, offset in enumerate(shoulder_offsets):
            out[i] = _rotate_upper_body_local(out[i], float(offset))

    contact_targets = []
    if contacts_enabled:
        for interval in CONTACT_INTERVALS_V2:
            indexes = [frame_to_i[f] for f in range(interval["start"], interval["end"]+1)
                       if f in frame_to_i]
            if not indexes:
                raise ValueError(f"Contact interval has no NPZ poses: {interval}")
            centers = {}
            for side in interval["feet"]:
                heel, toe = FEET[side]["heel"], FEET[side]["toe"]
                centers[side] = np.median(
                    (target_seq[indexes, heel] + target_seq[indexes, toe]) / 2.0,
                    axis=0
                )[[0, 2]]
            contact_targets.append(centers)

    root_shifts = np.zeros((len(frames), 3), dtype=np.float64)
    clipped = 0
    if contacts_enabled:
        for i, frame in enumerate(frames):
            for interval, centers in zip(CONTACT_INTERVALS_V2, contact_targets):
                # Floor contact is applied at the foot with leg-length-aware IK.
                # A whole-body root shift would reintroduce the lean/drag issue.
                # Preserve the root-shift diagnostic as zero for v2.
                out[i], count = _apply_contact(out[i], centers, interval, int(frame))
                clipped += count

    report = {
        "pelvis_weights": pelvis_weights,
        "shoulder_offsets": shoulder_offsets,
        "max_root_translation": float(np.max(np.linalg.norm(root_shifts, axis=1))),
        "clipped_contact_requests": clipped,
        "pelvis_enabled": pelvis_enabled,
        "shoulder_enabled": shoulder_enabled,
        "contacts_enabled": contacts_enabled,
    }
    return out, report
