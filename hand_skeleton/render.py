"""Aligned colored skeleton rendering; absent joints remain absent."""

import cv2
import numpy as np

FINGERS = {
    "thumb": ((1, 2, 3, 4), (0, 165, 255)),
    "index": ((5, 6, 7, 8), (0, 220, 0)),
    "middle": ((9, 10, 11, 12), (255, 190, 0)),
    "ring": ((13, 14, 15, 16), (255, 0, 180)),
    "pinky": ((17, 18, 19, 20), (180, 80, 255)),
}
PALM = ((0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17))


def mapped_joints(hand, geometry):
    """Apply the exact source-keyboard -> saved-segment resize/pad transform.

    Hidden, nonfinite and off-image joints stay absent. Do not clamp missing
    fingers onto the border or interpolate unsupported detections.
    """
    points = np.asarray(hand["landmarks"], dtype=float)
    if points.shape != (21, 3):
        raise ValueError("Each cached hand must have 21 three-dimensional landmarks")
    visible = np.asarray(hand.get("visible", [False] * 21), dtype=bool)
    if visible.shape != (21,):
        raise ValueError("Each cached hand must have 21 visibility flags")
    valid = visible & np.isfinite(points[:, :2]).all(axis=1)
    valid &= ((points[:, :2] >= 0) & (points[:, :2] < 1)).all(axis=1)
    xy = np.zeros((21, 2), dtype=np.int32)
    source_size = np.array([geometry["source_width"], geometry["keyboard_source_height"]])
    resized_size = np.array([geometry["width"], geometry["height"]])
    # cv2.resize maps pixel centers with a half-pixel offset.
    xy[valid] = np.rint((points[valid, :2] * source_size + .5) * resized_size / source_size - .5
                       + [geometry["x"], geometry["y"]]).astype(np.int32)
    return xy, valid


def draw_skeleton(base, hands, geometry):
    output = base.copy()
    for hand in hands:
        xy, valid = mapped_joints(hand, geometry)
        for a, b in PALM:
            if valid[a] and valid[b]:
                cv2.line(output, tuple(xy[a]), tuple(xy[b]), (220, 220, 220), 2, cv2.LINE_AA)
        for chain, color in FINGERS.values():
            for a, b in zip(chain[:-1], chain[1:]):
                if valid[a] and valid[b]:
                    cv2.line(output, tuple(xy[a]), tuple(xy[b]), color, 2, cv2.LINE_AA)
            for index in chain:
                if valid[index]:
                    cv2.circle(output, tuple(xy[index]), 3 if index == chain[-1] else 2, color, -1, cv2.LINE_AA)
        if valid[0]:
            cv2.circle(output, tuple(xy[0]), 3, (240, 240, 240), -1, cv2.LINE_AA)
    return output
