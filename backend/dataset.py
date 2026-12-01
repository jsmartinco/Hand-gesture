"""Loads the extracted landmark files as training data.

Two folders:
  data/landmarks/  the stage signs (10 signs x 12 videos), one class per sign
  data/other/      one video each of 200 other signs (other_signs.txt), all in
                   one extra class, OTHER: "none of the signs the model knows".
                   It teaches the model to say "not recognised" instead of
                   forcing every movement into one of the 10 signs.

The training script imports load_dataset() from here. Every recording goes
through preprocess.py, the same step the API uses for webcam recordings.

Rule: a video is used only if MediaPipe found a hand in at least
MIN_HAND_FRAMES frames (30 frames = 1 second at 30 fps). Videos below that
lost the hand for most of the sign, so they would teach the model mostly zeros.
They are skipped and listed, never deleted.

Quick check (from the backend folder, virtual environment active):
    python dataset.py
"""

import json
from pathlib import Path

import numpy as np

from preprocess import MAX_GAP_MS, preprocess

HERE = Path(__file__).parent
DEFAULT_LANDMARKS = HERE / "data" / "landmarks"
DEFAULT_OTHER = HERE / "data" / "other"

MIN_HAND_FRAMES = 30
OTHER = "OTHER"  # the extra class; always the last label


def hand_frame_count(recording):
    return sum(1 for f in recording["frames"] if f.get("left") or f.get("right"))


def read_folder(folder, min_hand_frames):
    """Yields (recording, usable) for every JSON file in folder."""
    for path in sorted(Path(folder).glob("*.json")):
        recording = json.loads(path.read_text(encoding="utf-8"))
        yield recording, hand_frame_count(recording) >= min_hand_frames


def load_dataset(folder=DEFAULT_LANDMARKS, other_folder=DEFAULT_OTHER, min_hand_frames=MIN_HAND_FRAMES,
                 max_gap_ms=MAX_GAP_MS):
    """Returns (X, y, labels, ids, groups, skipped).

    X       float32 array (videos, 60, 126), the preprocessed recordings
    y       int array (videos,), index into labels
    labels  the stage signs sorted, then "OTHER" last (if data/other has files)
    ids     video id of each row
    groups  the video's real sign (for OTHER videos, e.g. "AIRPORT"), used to
            keep all videos of one sign in the same split
    skipped list of (video id, sign, hand frames) left out by the rule
    """
    features, classes, ids, groups, skipped = [], [], [], [], []

    sources = [(folder, False)]
    if other_folder and Path(other_folder).exists():  # other_folder=None: no OTHER class
        sources.append((other_folder, True))

    for source, is_other in sources:
        for recording, usable in read_folder(source, min_hand_frames):
            if not usable:
                skipped.append((recording["videoId"], recording["label"], hand_frame_count(recording)))
                continue
            features.append(preprocess(recording, max_gap_ms))
            classes.append(OTHER if is_other else recording["label"])
            ids.append(recording["videoId"])
            groups.append(recording["label"])

    labels = sorted(set(classes) - {OTHER})
    if OTHER in classes:
        labels.append(OTHER)
    y = np.array([labels.index(c) for c in classes])
    X = np.stack(features).astype(np.float32)
    return X, y, labels, ids, np.array(groups), skipped


if __name__ == "__main__":
    X, y, labels, ids, groups, skipped = load_dataset()
    print(f"X {X.shape}, {len(labels)} classes")
    for i, sign in enumerate(labels):
        extra = f" ({len(set(groups[y == i]))} different signs)" if sign == OTHER else ""
        print(f"  {sign:<12} {np.sum(y == i):>3} videos{extra}")
    print(f"\nSkipped (fewer than {MIN_HAND_FRAMES} frames with a hand): {len(skipped)}")
    for video_id, sign, hands in skipped:
        print(f"  {video_id}  {sign:<12} {hands} frames with a hand")
