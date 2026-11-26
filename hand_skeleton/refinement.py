"""Per-frame crop scoring, sequence selection, and bounded image-based recovery."""

import math
import cv2
import numpy as np

PARENTS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 0, 6: 5, 7: 6, 8: 7,
           9: 0, 10: 9, 11: 10, 12: 11, 13: 0, 14: 13, 15: 14, 16: 15,
           17: 0, 18: 17, 19: 18, 20: 19}


def hand_roi(seed, scale=1.4, angle_offset=0):
    """Fit a square oriented ROI in source pixels without clipping at the wrist."""
    vector = seed[9] - seed[0]
    angle = math.pi / 2 + math.atan2(vector[1], vector[0]) + angle_offset
    angle = float(np.clip(angle, -.8, .8))
    basis = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    projected = seed @ basis.T
    lo, hi = np.quantile(projected, [.02, .98], axis=0)
    center = ((lo + hi) / 2) @ basis
    extent = float(max(hi - lo) * scale)
    return center, extent, basis


def infer(hand_model, rgb, seed, scale=1.4, angle_offset=0, mirror=False, roi_box=None):
    if roi_box is None:
        center, extent, basis = hand_roi(seed, scale, angle_offset)
    else:
        x0, x1, y0, y1 = roi_box
        center = np.array([(x0+x1)/2, (y0+y1)/2])
        extent = max(x1-x0, y1-y0) * scale
        basis = np.array([[math.cos(angle_offset), math.sin(angle_offset)],
                          [-math.sin(angle_offset), math.cos(angle_offset)]])
    xaxis, yaxis = basis
    source = np.float32([center - extent / 2 * (xaxis + yaxis),
                         center + extent / 2 * (xaxis - yaxis),
                         center + extent / 2 * (-xaxis + yaxis)])
    transform = cv2.getAffineTransform(source, np.float32([[0, 0], [224, 0], [0, 224]]))
    crop = cv2.warpAffine(rgb, transform, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if mirror:
        crop = crop[:, ::-1].copy()
    landmarks, presence, handedness, world = hand_model(crop[None].astype(np.float32) / 255.)
    local = landmarks.reshape(21, 3).astype(float)
    if mirror:
        local[:, 0] = 223 - local[:, 0]
    inverse = cv2.invertAffineTransform(transform)
    xy = local[:, :2] @ inverse[:, :2].T + inverse[:, 2]
    return dict(xy=xy, presence=float(presence[0, 0]), handedness_probability=float(handedness[0, 0]),
                scale=scale, angle_offset=angle_offset, mirror=mirror, extent=extent,
                local=local, crop=crop)


def skin_distance(bgr):
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    skin = ((ycc[:, :, 1] >= 132) & (ycc[:, :, 1] <= 195)
            & (ycc[:, :, 2] >= 65) & (ycc[:, :, 2] <= 145)
            & (hsv[:, :, 0] <= 30) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 45)).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return cv2.distanceTransform(1 - skin, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def skin_region_mask(bgr):
    """Stricter skin segmentation for ROI discovery; reject warm ivory keys."""
    ycc=cv2.cvtColor(bgr,cv2.COLOR_BGR2YCrCb)
    hsv=cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)
    mask=((ycc[:,:,1]>=140)&(ycc[:,:,1]<=195)&(ycc[:,:,2]>=70)&(ycc[:,:,2]<=135)
          &(hsv[:,:,1]>=80)&(hsv[:,:,2]>=55)).astype(np.uint8)
    return cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))


def bone_lengths(xy):
    return np.array([np.linalg.norm(xy[child] - xy[parent]) for child, parent in PARENTS.items()])


def candidate_score(candidate, distance, seed):
    xy = candidate["xy"]
    h, w = distance.shape
    indices = np.rint(xy).astype(int)
    inside = ((indices >= [0, 0]) & (indices < [w, h])).all(axis=1)
    indices = np.clip(indices, [0, 0], [w - 1, h - 1])
    errors = distance[indices[:, 1], indices[:, 0]]
    # Distance from actual finger skin is evidence; the old skeleton is only
    # used to locate the hand, never copied as the final pose.
    tip_error = float(np.mean(errors[[4, 8, 12, 16, 20]]))
    body_error = float(np.mean(errors[inside])) if inside.any() else 100
    lengths = bone_lengths(xy)
    palm = np.median([np.linalg.norm(xy[index] - xy[0]) for index in (5, 9, 13, 17)])
    short = max(0, 35 - palm) * .5
    finger_lengths = np.array([np.linalg.norm(xy[child] - xy[parent]) for child, parent in PARENTS.items() if parent != 0])
    long = float(np.maximum(0, finger_lengths / max(palm, 1) - .8).sum()) * 30
    center_error = np.linalg.norm(np.median(xy, axis=0) - np.median(seed, axis=0)) / 10
    score = body_error * .45 + tip_error * .65 + short + long + center_error + max(0, .95 - candidate["presence"]) * 120
    candidate.update(score=float(score), skin_tip_distance=tip_error, skin_joint_distance=body_error,
                     visible_joints=int(inside.sum()), palm_size=float(palm))
    return score


def serialized(candidate, width, height, side):
    xy = candidate["xy"]
    visible = ((xy >= [0, 0]) & (xy < [width, height])).all(axis=1)
    return dict(handedness=side, landmarks=np.column_stack((xy / [width, height], np.zeros(21))).tolist(),
                visible=visible.tolist(), predicted=False, abnormal_reasons=[])


def choose_path(candidates):
    """Select a temporally consistent detection sequence without freezing motion."""
    costs = np.array([item['score'] for item in candidates[0]])
    back = []
    for previous, current in zip(candidates, candidates[1:]):
        a = np.stack([item['xy'] for item in previous])
        b = np.stack([item['xy'] for item in current])
        difference = b[:, None] - a[None]
        # Remove translation when measuring articulation consistency; fast
        # hand movement is allowed, abrupt implausible finger flips cost more.
        shift = np.median(difference[:, :, [0,5,9,13,17]], axis=2, keepdims=True)
        pose = np.linalg.norm(difference-shift, axis=-1).mean(axis=2)
        movement = np.linalg.norm(shift[:, :, 0], axis=-1)
        transition = .05 * np.minimum(pose, 100) + .012 * np.maximum(movement-20, 0)
        values = transition + costs[None]
        indices = values.argmin(axis=1)
        costs = values[np.arange(len(current)), indices] + [item['score'] for item in current]
        back.append(indices)
    index = int(costs.argmin())
    selected = [index]
    for links in reversed(back):
        index = int(links[index])
        selected.append(index)
    return [items[index] for items,index in zip(candidates,reversed(selected))]


def flow_transport(source, target, xy, guidance=None):
    """Move a pose with reliable forward/backward skin features, preserving shape."""
    initial = xy.astype(np.float32).reshape(-1,1,2)
    h,w = source.shape
    valid = ((xy >= [0,0]) & (xy < [w,h])).all(axis=1)
    indices = np.flatnonzero(valid)
    fallback=xy.copy() if guidance is None else xy+guidance
    if len(indices)<5:
        return fallback, 0
    start = initial[indices]
    levels=max(0,min(3,int(math.log2(min(h,w)/64))))
    guess=None if guidance is None else (start+np.asarray(guidance,np.float32)).astype(np.float32)
    flags=0 if guidance is None else cv2.OPTFLOW_USE_INITIAL_FLOW
    next_,status,error=cv2.calcOpticalFlowPyrLK(source,target,start,guess,winSize=(31,31),maxLevel=levels,flags=flags)
    if next_ is None:
        return fallback, 0
    back,back_status,_=cv2.calcOpticalFlowPyrLK(target,source,next_,start.copy(),winSize=(31,31),maxLevel=levels,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    if back is None:
        return fallback, 0
    good=(status[:,0]>0)&(back_status[:,0]>0)&(np.linalg.norm(back[:,0]-start[:,0],axis=1)<2.5)&(error[:,0]<35)
    if guidance is not None:
        good&=np.linalg.norm((next_[:,0]-start[:,0])-guidance,axis=1)<18
    if good.sum()<5:
        return fallback, int(good.sum())
    affine,inliers=cv2.estimateAffinePartial2D(start[good,0],next_[good,0],method=cv2.RANSAC,ransacReprojThreshold=4)
    if affine is None or inliers.sum()<5:
        return fallback, int(good.sum())
    scale=np.linalg.norm(affine[:,0])
    if not .8<scale<1.2:
        return fallback, int(good.sum())
    moved=xy@affine[:,:2].T+affine[:,2]
    # Reliable individual features refine the rigid motion, rather than
    # deleting textureless joints as the rejected contact-refinement pass did.
    residual=next_[good,0]-moved[indices[good]]
    bounded=np.linalg.norm(residual,axis=1)<12
    moved[indices[good][bounded]]+=residual[bounded]*.5
    return moved,int(good.sum())


def partial_hand_box(bgr, side):
    """Independent ROI for these separated piano hands, including missing wrists.

    Remove the wood below the keys before finding the largest skin component
    in each keyboard half. The ROI extends below the source image; padding is
    explicit and never stretches the visible fingers to fill a small crop.
    """
    height,width=bgr.shape[:2]
    mask=skin_region_mask(bgr)
    mask[int(height*.65):]=0
    mask[:4]=0
    if side=='Left':
        mask[:,width//2:]=0
    else:
        mask[:,:width//2]=0
    count,labels,statistics,_=cv2.connectedComponentsWithStats(mask)
    if count<2:
        return None
    component=1+int(statistics[1:,cv2.CC_STAT_AREA].argmax())
    if statistics[component,cv2.CC_STAT_AREA]<400:
        return None
    x,y,w,h=statistics[component,:4]
    return int(x-25),int(x+w+25),max(0,int(y-15)),height+90


def recover_blur(selected, grays, max_gap=8, centers=None, anchor_confidence=.88):
    """Use short bidirectional evidence from sharp neighboring frames."""
    xy=np.stack([item['xy'] for item in selected])
    reliable=np.array([item['presence']>=anchor_confidence and item['skin_tip_distance']<10 for item in selected])
    provenance=[dict(method='direct_per_frame_multicrop',presence=item['presence']) for item in selected]
    for index in np.flatnonzero(~reliable):
        before=np.flatnonzero(reliable[:index])
        after=np.flatnonzero(reliable[index+1:])+index+1
        left=int(before[-1]) if len(before) else None
        right=int(after[0]) if len(after) else None
        if left is None or right is None or right-left>max_gap+1:
            provenance[index].update(low_confidence=True)
            continue
        forward=xy[left].copy();backward=xy[right].copy();support=[]
        for frame in range(left,index):
            guidance=None if centers is None else centers[frame+1]-centers[frame]
            forward,count=flow_transport(grays[frame],grays[frame+1],forward,guidance);support.append(count)
        for frame in range(right,index,-1):
            guidance=None if centers is None else centers[frame-1]-centers[frame]
            backward,count=flow_transport(grays[frame],grays[frame-1],backward,guidance);support.append(count)
        fraction=(index-left)/(right-left)
        blended=forward*(1-fraction)+backward*fraction
        discrepancy=float(np.linalg.norm(forward-backward,axis=1).mean())
        residual=forward-backward
        offset=np.median(residual[[0,5,9,13,17]],axis=0)
        articulation_disagreement=float(np.linalg.norm(residual-offset,axis=1).mean())
        if discrepancy>90 or articulation_disagreement>35:
            provenance[index].update(low_confidence=True,anchor_disagreement=discrepancy,
                                    articulation_disagreement=articulation_disagreement)
            continue
        xy[index]=blended
        provenance[index]=dict(method='bidirectional_anchor_flow' if centers is None else 'silhouette_guided_bidirectional_anchor_flow',anchors=[left,right],
            presence=selected[index]['presence'],mean_anchor_disagreement=discrepancy,flow_support=support)
        provenance[index]['articulation_disagreement']=articulation_disagreement
    # Symmetric three-frame filtering limits jitter without a temporal delay.
    from scipy.signal import savgol_filter
    filtered=savgol_filter(xy,5,2,axis=0,mode='interp')
    movement=np.linalg.norm(filtered-xy,axis=2)
    factor=np.minimum(1,4/np.maximum(movement,1e-6))[:,:,None]
    return xy+(filtered-xy)*factor,provenance


def finite_seed(hand, width, height):
    if hand is None:
        return None
    points = np.asarray(hand.get("landmarks"), float)
    if points.shape != (21, 3) or not np.isfinite(points[:, :2]).all():
        return None
    xy = points[:, :2] * [width, height]
    if np.linalg.norm(np.ptp(xy, axis=0)) < 30 * width / 1920:
        return None
    return xy


def local_box(image, seed, *, below_fraction=.65):
    """Find the hand near the cached ROI, allowing hands on either keyboard half."""
    height, width = image.shape[:2]
    scale = width / 1920
    center = np.median(seed, axis=0)
    mask = skin_region_mask(image)
    mask[int(height*below_fraction):] = 0
    mask[:max(2, int(4*scale))] = 0
    radius = int(max(180*scale, min(np.ptp(seed[:, 0])*1.25, 330*scale)))
    left, right = max(0, int(center[0])-radius), min(width, int(center[0])+radius)
    mask[:, :left] = 0; mask[:, right:] = 0
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    choices = []
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        if area >= 250*scale**2:
            distance = abs(centers[index, 0]-center[0]) / max(80*scale, 1)
            choices.append((area / (1+distance), index))
    if not choices:
        return None
    index = max(choices)[1]
    x, y, w, h = stats[index, :4]
    return int(x-25*scale), int(x+w+25*scale), max(0, int(y-15*scale)), int(height+90*scale)


def silhouette_sequence(images, selected):
    centers = []
    for image, item in zip(images, selected):
        seed = item["xy"]
        box = local_box(image, seed)
        centers.append(np.median(seed, axis=0) if box is None else [(box[0]+box[1])/2, (box[2]+min(box[3], image.shape[0]))/2])
    return np.asarray(centers)


def orientation_from_seeds(seeds):
    values = [seed[5, 0] - seed[17, 0] for seed in seeds if seed is not None]
    if not values or abs(np.median(values)) < 10:
        return 0
    return 1 if np.median(values) > 0 else -1


def add_orientation(candidate, sign, pixel_scale):
    if not sign:
        return
    xy = candidate["xy"]
    difference = sign*(xy[5, 0]-xy[17, 0])
    candidate["palm_orientation_penalty"] = max(0, 15*pixel_scale-difference)*.6/max(pixel_scale, 1e-6)
    candidate["score"] += candidate["palm_orientation_penalty"]


def score_candidate(candidate, distance, seed, pixel_scale):
    """Evaluate with common 1920-pixel units when source resolutions differ."""
    if pixel_scale == 1:
        candidate_score(candidate, distance, seed)
        return
    resized = cv2.resize(distance, (1920, max(1, round(distance.shape[0]/pixel_scale)))) / pixel_scale
    original = candidate["xy"]
    candidate["xy"] = original/pixel_scale
    candidate_score(candidate, resized, seed/pixel_scale)
    candidate["xy"] = original
