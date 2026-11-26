import cv2
import numpy as np
import pytest

from hand_skeleton.refinement import choose_path, flow_transport, partial_hand_box, recover_blur


def pose():
    return np.array([[35 + (i % 5) * 13, 35 + (i // 5) * 15] for i in range(21)], dtype=float)


def test_sequence_selection_rejects_single_frame_finger_flip():
    base = pose()
    sequence = []
    for frame in range(5):
        correct = base + [frame * 3, 0]
        flipped = correct.copy()
        flipped[[4, 8, 12, 16, 20], 0] += 90
        sequence.append([dict(xy=correct, score=.2), dict(xy=flipped, score=8 if frame != 2 else 0)])
    selected = choose_path(sequence)
    for frame, item in enumerate(selected):
        np.testing.assert_array_equal(item['xy'], base + [frame * 3, 0])


def test_bidirectional_flow_transports_pose_with_image_motion():
    rng = np.random.default_rng(3)
    source = rng.integers(0, 256, (150, 150), dtype=np.uint8)
    source = cv2.GaussianBlur(source, (5, 5), 1)
    target = cv2.warpAffine(source, np.float32([[1, 0, 4], [0, 1, 2]]), (150, 150))
    moved, support = flow_transport(source, target, pose())
    assert support >= 15
    np.testing.assert_allclose(moved, pose() + [4, 2], atol=.4)


@pytest.mark.parametrize('confidence', [.2, .93])
def test_blur_recovery_uses_anchors_and_records_low_confidence(confidence):
    rng = np.random.default_rng(5)
    source = rng.integers(0, 256, (150, 150), dtype=np.uint8)
    source = cv2.GaussianBlur(source, (5, 5), 1)
    images = [cv2.warpAffine(source, np.float32([[1, 0, 2*i], [0, 1, i]]), (150, 150)) for i in range(7)]
    selected = [dict(xy=pose()+[2*i,i], presence=.99, skin_tip_distance=0) for i in range(7)]
    selected[3] = dict(xy=pose()+30, presence=confidence, skin_tip_distance=0)
    corrected, evidence = recover_blur(selected, images, anchor_confidence=.96)
    np.testing.assert_allclose(corrected[3], pose()+[6,3], atol=.6)
    assert evidence[3]['method'] == 'bidirectional_anchor_flow'
    assert evidence[3]['anchors'] == [2,4]
    selected[0]['presence'] = .1
    _, evidence = recover_blur(selected, images)
    assert evidence[0]['low_confidence']


def test_coarse_motion_guidance_handles_fast_translation():
    rng = np.random.default_rng(6)
    source = cv2.GaussianBlur(rng.integers(0, 256, (180, 180), dtype=np.uint8), (5, 5), 1)
    shift = np.array([32., 3.])
    target = cv2.warpAffine(source, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (180, 180))
    moved, support = flow_transport(source, target, pose(), guidance=shift)
    assert support >= 10
    np.testing.assert_allclose(moved, pose()+shift, atol=.4)


def test_partial_hand_roi_excludes_floor_and_retains_padding_for_missing_wrist():
    image = np.zeros((328, 1920, 3), np.uint8)
    image[65:230, 650:800] = (100, 140, 190)
    image[50:235, 1200:1360] = (100, 140, 190)
    image[260:] = (100, 140, 190)
    left = partial_hand_box(image, 'Left')
    right = partial_hand_box(image, 'Right')
    assert left == (625, 825, 50, 418)
    assert right == (1175, 1385, 35, 418)
