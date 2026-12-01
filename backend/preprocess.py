"""Turns a recording into the fixed-size array the LSTM reads.

Used for BOTH training (videos, via extract_landmarks.py) and prediction
(webcam recordings sent by the front end), so the model always sees data
prepared the same way.

A recording is a dict in the format written by the front end and by
extract_landmarks.py:
    {
      "imageWidth": 640, "imageHeight": 480,
      "frames": [ {"t": 0, "left": [[x, y, z] x 21] or None, "right": ...}, ... ]
    }

Steps: trim hand-less frames at the ends, optionally fill short gaps in each hand,
resample to 60 frames, then normalise each hand.

Output: numpy array of shape (SEQUENCE_LENGTH, FEATURES_PER_FRAME) = (60, 126):
one row per frame, holding left hand (21 points x 3) then right hand (21 x 3).
A hand that isn't visible is all zeros.
"""

import numpy as np

SEQUENCE_LENGTH = 60
NUM_POINTS = 21
FEATURES_PER_FRAME = 2 * NUM_POINTS * 3

# A hand missing for at most this long, with the same hand visible before and
# after, is filled in. In two-handed signs where the hands touch or overlap,
# MediaPipe often loses one hand for a moment; without this, MOTHER looked
# one-handed in 38% of its training frames.
# OFF by default (0): over 5 seeds it lowered accuracy on known signs
# (best of 10: 72% with 500 ms vs 79% without; see MODEL.md). Kept so it can
# be tested again with more data: python train.py --max-gap-ms 500
MAX_GAP_MS = 0

# MediaPipe hand landmark numbers (https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
WRIST = 0
MIDDLE_FINGER_BASE = 9


def normalise_hand(points, aspect):
    """Makes one hand independent of where it is in the image and how far it is from the camera.

    1. Aspect ratio: x is a fraction of the image width and y of the height, so on a
       non-square image the hand is stretched. Multiplying x (and z, which MediaPipe
       gives on the same scale as x) by width/height puts everything in the same unit.
    2. Position: subtract the wrist, so the wrist is always at (0, 0, 0).
    3. Distance: divide by the wrist-to-middle-finger-base length, so a hand close
       to the camera and one far away give the same numbers.
    """
    if points is None:
        return np.zeros((NUM_POINTS, 3), dtype=np.float32)

    p = np.array(points, dtype=np.float32)
    if p.shape != (NUM_POINTS, 3):
        raise ValueError(f"Each hand needs {NUM_POINTS} points of [x, y, z], got shape {p.shape}.")

    p[:, 0] *= aspect
    p[:, 2] *= aspect
    p -= p[WRIST]
    hand_size = np.linalg.norm(p[MIDDLE_FINGER_BASE, :2])
    if hand_size > 1e-6:
        p /= hand_size
    return p


def has_hand(frame):
    return frame.get("left") is not None or frame.get("right") is not None


def trim(frames):
    """Drops frames without any hand at the start and end (hands down before/after the sign)."""
    with_hands = [i for i, f in enumerate(frames) if has_hand(f)]
    if not with_hands:
        return []
    return frames[with_hands[0] : with_hands[-1] + 1]


def frame_time(frame, index):
    t = frame.get("t")
    return index * 1000 / 30 if t is None else t


def fill_gaps(frames, max_gap_ms=MAX_GAP_MS):
    """Fills short gaps where one hand disappears and comes back.

    For each hand separately: if it is visible at frame i, missing until frame j,
    and visible again at j, and the gap lasts at most max_gap_ms, the missing
    frames get positions on the straight line between frame i and frame j
    (linear interpolation by time). Longer gaps stay empty: the hand really
    was out of view. Returns new frames; the input is not changed.
    """
    frames = [dict(f) for f in frames]
    times = [frame_time(f, i) for i, f in enumerate(frames)]
    for side in ("left", "right"):
        visible = [i for i, f in enumerate(frames) if f.get(side) is not None]
        for i, j in zip(visible, visible[1:]):
            if j - i < 2 or times[j] - times[i] > max_gap_ms:
                continue  # no gap, or too long
            before, after = np.array(frames[i][side]), np.array(frames[j][side])
            for k in range(i + 1, j):
                w = (times[k] - times[i]) / (times[j] - times[i])  # 0 at i, 1 at j
                frames[k][side] = ((1 - w) * before + w * after).tolist()
    return frames


def resample(frames, length=SEQUENCE_LENGTH):
    """Picks `length` frames evenly spread over the recording's duration.

    Uses each frame's timestamp "t" (ms), so a 25-frame clip and a 248-frame clip
    both become `length` frames covering the whole sign. Short clips repeat frames,
    long ones skip frames. Frames without "t" are assumed to be 30 fps.
    """
    times = np.array([frame_time(f, i) for i, f in enumerate(frames)], dtype=np.float64)
    targets = np.linspace(times[0], times[-1], length)
    # For each target time, the index of the closest real frame.
    nearest = np.abs(times[:, None] - targets[None, :]).argmin(axis=0)
    return [frames[i] for i in nearest]


def preprocess(recording, max_gap_ms=MAX_GAP_MS):
    """Recording dict -> array of shape (SEQUENCE_LENGTH, FEATURES_PER_FRAME).

    Raises ValueError with a readable message if the recording can't be used.
    """
    width = recording.get("imageWidth")
    height = recording.get("imageHeight")
    if not width or not height:
        raise ValueError("The recording needs imageWidth and imageHeight.")
    aspect = width / height

    frames = trim(recording.get("frames") or [])
    if not frames:
        raise ValueError("No hand was found in any frame.")
    if max_gap_ms:  # 0 switches gap filling off (train.py --max-gap-ms 0, for comparison)
        frames = fill_gaps(frames, max_gap_ms)

    rows = []
    for frame in resample(frames):
        left = normalise_hand(frame.get("left"), aspect)
        right = normalise_hand(frame.get("right"), aspect)
        rows.append(np.concatenate([left.ravel(), right.ravel()]))
    return np.stack(rows)
