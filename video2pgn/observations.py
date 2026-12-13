from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from .detector import PieceDetector
from .progress import progress_bar


@dataclass
class Observation:
    time: float
    pieces: str | None
    confidence: list[float]
    highlights: list[int]
    opponent: str | None = None
    evaluation_bar: bool = False

    def matrix(self) -> list[list[str]] | None:
        if self.pieces is None:
            return None
        return [list(self.pieces[i:i + 8]) for i in range(0, 64, 8)]


def _signature(crop: np.ndarray) -> np.ndarray:
    small = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _highlights(crop: np.ndarray) -> list[int]:
    # Use patches near the corners so pieces and arrows through the center
    # have limited influence. Compare each square to others of the same parity.
    small = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
    squares = small.reshape(8, 16, 8, 16, 3).transpose(0, 2, 1, 3, 4)
    patches = np.stack([squares[:, :, y, x] for y, x in ((3, 3), (3, 12), (12, 3), (12, 12))])
    colors = np.median(patches, axis=0).reshape(64, 3)
    parity = np.indices((8, 8)).sum(axis=0).ravel() % 2
    delta = colors.copy()
    for group in (0, 1):
        delta[parity == group] -= np.median(colors[parity == group], axis=0)
    strength = np.linalg.norm(delta, axis=1)
    first, second, third = np.argsort(strength)[-3:][::-1]
    if strength[second] < 23 or strength[third] > 0.8 * strength[second]:
        return []
    if np.dot(delta[first], delta[second]) < 0.65 * strength[first] * strength[second]:
        return []
    return [int(first), int(second)]


def _interface(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[str | None, bool]:
    x, y, w, h = bbox
    band = max(4, round(h * 0.061))
    # Fingerprint the label alongside the avatar. A matching label is
    # corroboration only, since layouts and the side shown at the top can change.
    label = frame[max(0, y - band):y, x:x + round(w * 0.26)]
    opponent = None
    if label.shape[0] >= band * 0.75 and label.size:
        label = cv2.resize(cv2.cvtColor(label, cv2.COLOR_BGR2GRAY), (36, 8))
        bits = label > 130
        if 0.025 < float(bits.mean()) < 0.65:
            opponent = np.packbits(bits).tobytes().hex()
    bar = frame[y + h // 20:y + h * 19 // 20, max(0, x - max(2, w // 45)):max(0, x - 2)]
    evaluation = False
    if bar.size:
        neutral = np.ptp(bar, axis=2) < 20
        white = neutral & (bar.mean(axis=2) > 190)
        black = neutral & (bar.mean(axis=2) < 65)
        # Require a vertical strip, rejecting arbitrary text and backgrounds.
        evaluation = bool(((white | black).mean(axis=0) > 0.94).sum() >= 2
                          and (white.mean(axis=0) > 0.14).sum() >= 2)
    return opponent, evaluation


def scan_video(
    video: Path, detector: PieceDetector, observations: list[Observation], *,
    bbox: tuple[int, int, int, int] | None, fps: float, start: float, end: float | None,
    board_conf: float, motion_threshold: float,
) -> int:
    """Read once, probing motion between baseline samples without running YOLO on each probe."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video}")
    calls = 0
    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        first = round(start * native_fps)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stop = round(end * native_fps) if end is not None else frame_count
        if frame_count and end is not None:
            stop = min(stop, frame_count)
        total = max(0, stop - first) if frame_count or end is not None else None
        if first:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        frame_index = first
        last_sample = -float("inf")
        last_detect = -float("inf")
        last_bbox_check = -float("inf")
        active_until = -1.0
        latest: Observation | None = None
        last_probe = last_detection = None
        current_bbox = bbox
        probe_interval = max(1, int(native_fps / max(15.0, fps)))
        with progress_bar(total, "Extraindo PGN") as progress:
            while total is None or frame_index < stop:
                if not cap.grab():
                    break
                index = frame_index
                frame_index += 1
                progress()
                if (index - first) % probe_interval:
                    continue
                ts = index / native_fps
                if current_bbox is None and ts - last_bbox_check < 1 / fps:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if bbox is None and (current_bbox is None or ts - last_bbox_check >= 8):
                    found = detector.detect_board_bbox(frame, board_conf=board_conf)
                    calls += 1
                    last_bbox_check = ts
                    geometry_changed = found is not None and (
                        current_bbox is None
                        or max(abs(a - b) for a, b in zip(found, current_bbox)) > 12
                    )
                    if geometry_changed:
                        current_bbox = found
                        last_probe = last_detection = None
                if current_bbox is None:
                    observations.append(Observation(ts, None, [], []))
                    continue
                x, y, w, h = current_bbox
                crop = frame[y:y + h, x:x + w]
                if crop.size == 0:
                    observations.append(Observation(ts, None, [], []))
                    current_bbox = bbox
                    continue
                signature = _signature(crop)
                motion = float(np.abs(signature - last_probe).mean()) if last_probe is not None else 0
                last_probe = signature
                if motion >= motion_threshold:
                    active_until = ts + 0.65
                sample_rate = fps
                if ts <= active_until:
                    sample_rate = max(fps, 15 if motion >= 3 * motion_threshold else 10 if motion else 6)
                if ts - last_sample + 1e-6 < 1 / sample_rate:
                    continue
                last_sample = ts
                if (last_detection is None or ts - last_detect >= 4
                    or float(np.abs(signature - last_detection).mean()) >= motion_threshold):
                    confidence: list[list[float]] = []
                    matrix, count = detector.detect_matrix(crop, square_confidences=confidence)
                    calls += 1
                    last_detection = signature
                    last_detect = ts
                    valid = count >= 2 and any("K" in row for row in matrix) and any("k" in row for row in matrix)
                    if count < 3 and bbox is None:
                        current_bbox = None
                        last_probe = last_detection = None
                    opponent, evaluation = _interface(frame, (x, y, w, h))
                    latest = Observation(
                        ts, "".join("".join(row) for row in matrix) if valid else None,
                        [round(score, 3) for row in confidence for score in row],
                        _highlights(crop), opponent, evaluation,
                    )
                if latest is not None:
                    observations.append(Observation(
                        ts, latest.pieces, latest.confidence, latest.highlights,
                        latest.opponent, latest.evaluation_bar,
                    ))
    finally:
        cap.release()
    return calls
