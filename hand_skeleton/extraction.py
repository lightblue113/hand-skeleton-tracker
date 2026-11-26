"""Raw RGB frames to fresh multicrop poses; no historical detection cache needed."""

from collections import Counter
from functools import lru_cache
import os

import cv2
import numpy as np

from .pose import RTMPoseHand
from .refinement import (PARENTS, add_orientation, choose_path, infer, local_box,
    orientation_from_seeds, partial_hand_box, recover_blur, score_candidate, serialized,
    silhouette_sequence, skin_distance)
from .torch_detector import IMAGE_API, TorchHandDetector, _models


@lru_cache(maxsize=2)
def models(directory, threads):
    os.environ['HAND_CPU_THREADS'] = str(threads)
    detector = TorchHandDetector(f'{directory}/hand_landmarker.task', .45, .35, .5, running_mode='IMAGE')
    _, hand = _models(f'{directory}/hand_landmarker.task')
    return detector, hand, RTMPoseHand(f'{directory}/rtmpose_hand5.zip', threads=threads)


def initial_seeds(images, detector, pose):
    """Screen-order assignment matches the existing overhead piano pipeline."""
    height, width = images[0].shape[:2]
    seeds = {side: [] for side in ('Left', 'Right')}; previous = {}
    for image in images:
        result = detector.detect(IMAGE_API.Image(IMAGE_API.ImageFormat.SRGB, cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        points = [np.asarray([[joint.x*width, joint.y*height] for joint in hand]) for hand in result.hand_landmarks]
        points = sorted(points, key=lambda value: np.median(value[:, 0]))
        assigned = {}
        if len(points) >= 2:assigned = dict(Left=points[0], Right=points[-1])
        elif points:
            center = np.median(points[0], axis=0)
            if previous:side = min(previous, key=lambda name: np.linalg.norm(center-previous[name]))
            else:side = 'Left' if center[0] < width/2 else 'Right'
            assigned[side] = points[0]
        for side in seeds:
            if side not in assigned:
                box = partial_hand_box(image, side)
                if box is not None:
                    approximate = np.full((21, 2), [(box[0]+box[1])/2, (box[2]+min(box[3], height))/2])
                    candidates = pose.candidates(image, side, approximate, roi_box=box)
                    if candidates[0]['presence'] >= .5:assigned[side] = candidates[0]['xy']
            value = assigned.get(side)
            seeds[side].append(value)
            if value is not None:previous[side] = np.median(value, axis=0)
    missing = {side: [value is None for value in values] for side, values in seeds.items()}
    for side, values in seeds.items():
        available = [index for index, value in enumerate(values) if value is not None]
        for index, value in enumerate(values):
            if value is None and available:
                nearest = min(available, key=lambda other: abs(other-index))
                if abs(nearest-index) <= 8:values[index] = values[nearest].copy()
    return seeds, missing


def extract(images, directory, *, threads=2, progress=None):
    cv2.setNumThreads(1)
    detector, hand_model, pose_model = models(str(directory), threads)
    seeds, missing = initial_seeds(images, detector, pose_model)
    height, width = images[0].shape[:2]; scale = width/1920
    signs = {side: orientation_from_seeds(values) for side, values in seeds.items()}
    all_candidates = {side: [None]*len(images) for side in seeds}
    for index, image in enumerate(images):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB); distance = skin_distance(image)
        for side in seeds:
            seed = seeds[side][index]
            if seed is None:continue
            box = local_box(image, seed); choices = []
            for roi in ((None, box) if box is not None else (None,)):
                for crop_scale in (1.25, 1.55, 1.9):
                    for mirror in (False, True):
                        item = infer(hand_model, rgb, seed, crop_scale, mirror=mirror, roi_box=roi)
                        score_candidate(item, distance, seed, scale)
                        item.update(model='MediaPipe task hand model via PyTorch',
                                    roi_source='fresh_palm_seed' if roi is None else 'local_skin_component')
                        add_orientation(item, signs[side], scale)
                        item.pop('crop'); item.pop('local'); choices.append(item)
            best = min(choices, key=lambda item: item['score'])
            if best['presence'] < .96 or best['score'] > 8 or best['skin_tip_distance'] > 5 or missing[side][index]:
                for item in pose_model.candidates(image, side, seed, roi_box=box, orientation_sign=signs[side]):
                    item['score'] -= item.pop('palm_orientation_penalty', 0)
                    score_candidate(item, distance, seed, scale); add_orientation(item, signs[side], scale); choices.append(item)
            all_candidates[side][index] = sorted(choices, key=lambda item: item['score'])[:6]
        if progress and (index % 16 == 0 or index == len(images)-1):progress(index+1, len(images))
    grays = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    final = {side: [None]*len(images) for side in seeds}; evidence = {side: [None]*len(images) for side in seeds}
    chosen = {side: [None]*len(images) for side in seeds}
    for side, candidates in all_candidates.items():
        first = 0
        while first < len(images):
            if not candidates[first]:first += 1; continue
            end = first+1
            while end < len(images) and candidates[end]:end += 1
            path = choose_path(candidates[first:end]); centers = silhouette_sequence(images[first:end], path)
            if end-first >= 5:
                normalized = [dict(item, xy=item['xy']/scale) for item in path]
                normalized_images = [cv2.resize(image, (1920, max(1, round(height/scale)))) for image in grays[first:end]]
                corrected, proof = recover_blur(normalized, normalized_images, centers=centers/scale, anchor_confidence=.96)
                corrected *= scale
            else:
                corrected = np.stack([item['xy'] for item in path])
                proof = [dict(method='direct_per_frame_multicrop', low_confidence=True, presence=item['presence']) for item in path]
            for offset, (item, xy, note) in enumerate(zip(path, corrected, proof)):
                if 'anchors' in note:note['anchors'] = [first+anchor for anchor in note['anchors']]
                index = first+offset; final[side][index] = xy; evidence[side][index] = note; chosen[side][index] = item
            first = end
    frames = []; issues = []; usage = Counter()
    for index in range(len(images)):
        hands = []
        for side in seeds:
            xy = final[side][index]
            if xy is None:
                issues.append(dict(frame=index, side=side, reasons=['hand_not_detected'])); continue
            item = chosen[side][index]; note = dict(evidence[side][index], direct_detector=item['model'],
                seed_missing=missing[side][index], score=item['score'], skin_tip_distance=item['skin_tip_distance'])
            hand = serialized(dict(item, xy=xy), width, height, side)
            reasons = []
            if note.get('low_confidence'):reasons.append('low_confidence')
            if sum(hand['visible']) < 18:reasons.append('fewer_than_18_visible_joints')
            palm = np.median([np.linalg.norm(xy[j]-xy[0]) for j in (5, 9, 13, 17)])
            if max(np.linalg.norm(xy[child]-xy[parent])/max(palm, 1) for child, parent in PARENTS.items() if parent != 0) > 1:
                reasons.append('long_finger_bone')
            if signs[side] and signs[side]*(xy[5, 0]-xy[17, 0]) < -10*scale:reasons.append('palm_orientation_inconsistent')
            if missing[side][index]:reasons.append('missing_initial_hand_seed')
            hand.update(track_key=side, predicted=note['method'] != 'direct_per_frame_multicrop',
                        extraction_evidence=note, abnormal_reasons=reasons)
            if reasons:issues.append(dict(frame=index, side=side, reasons=reasons))
            usage[item['model']] += 1; hands.append(hand)
        if len(hands) == 2 and np.median(final['Left'][index][:, 0]) >= np.median(final['Right'][index][:, 0])-40*scale:
            issues.append(dict(frame=index, side='both', reasons=['hands_cross_or_overlap']))
        frames.append(dict(frame=index, hands=hands))
    return dict(frame_summary=frames, issues=issues, direct_detector_usage=dict(usage),
        hand_side_assignment='screen order with nearest previous center for one-hand frames',
        initial_seeds='fresh per-frame palm detection, skin-component/RTMPose fallback; no old landmark cache',
        second_detector_model_sha256=pose_model.model_sha256)
