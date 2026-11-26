"""Palm-normalized reversal screening with forward/backward optical-flow evidence."""

import cv2
import numpy as np

POLICY = dict(version=1, fps=30, reversal_lags_frames=[1,2,3],
    minimum_reversal_cosine=-.5, minimum_x_excursion_hand_lengths=.10,
    minimum_xy_excursion_hand_lengths=.12, minimum_x_excursion_pixels=3., minimum_xy_excursion_pixels=3.,
    coherent_joints=4, rejection_rapid_reversal_frames=4, severe_excursion_hand_lengths=.30,
    rejection_severe_reversal_frames=2, review_rapid_reversal_frames=2,
    minimum_visible_joint_triplet_fraction=.55, flow_window_pixels=21,
    flow_levels=3, maximum_forward_backward_error_pixels=1.5,
    image_mismatch_pixels=5., image_mismatch_hand_lengths=.15,
    minimum_flow_confirmed_joints=4, minimum_flow_mismatch_fraction=.5,
    minimum_confirmed_reversal_frames=2)


def coordinates(cache):
    geometry = cache['source_geometry']
    count = len(cache['frame_summary'])
    points = np.full((count,2,21,2), np.nan)
    visible = np.zeros((count,2,21), bool)
    for frame, record in enumerate(cache['frame_summary']):
        for side, name in enumerate(('Left','Right')):
            hands = [hand for hand in record['hands'] if hand['handedness']==name]
            if len(hands)!=1:
                continue
            hand = hands[0]
            raw = np.asarray(hand['landmarks'], float)[:,:2]
            points[frame,side] = (raw*np.array([geometry['width'],geometry['height']])
                                  + [geometry['x'],geometry['y']])
            visible[frame,side] = np.asarray(hand['visible'],bool) & np.isfinite(raw).all(1)
            visible[frame,side] &= ((raw>=0)&(raw<1)).all(1)
    return points, visible


def measure(points, visible, policy=POLICY):
    """Count short-period reversals; monotonic translation is never a reversal."""
    points = np.asarray(points,float)
    visible = np.asarray(visible,bool) & np.isfinite(points).all(-1)
    if points.ndim!=3 or points.shape[1:]!=(21,2) or visible.shape!=points.shape[:2]:
        raise ValueError('Expected [frames,21,2] points and [frames,21] visibility')
    if len(points)<9:
        raise ValueError('At least nine frames are required')
    palms = np.linalg.norm(points[:,[5,9,13,17]]-points[:,0:1],axis=-1)
    finite = palms[np.isfinite(palms)&(palms>1)]
    if not len(finite):
        return dict(status='insufficient_coverage',palm_pixels=None,coverage=0.,events=[],rapid_frames=[],severe_frames=[])
    palm = float(np.median(finite))
    x_threshold = max(policy['minimum_x_excursion_pixels'],policy['minimum_x_excursion_hand_lengths']*palm)
    xy_threshold = max(policy['minimum_xy_excursion_pixels'],policy['minimum_xy_excursion_hand_lengths']*palm)
    events=[];rapid=set();severe=set()
    for lag in policy['reversal_lags_frames']:
        previous, middle, following = points[:-2*lag],points[lag:-lag],points[2*lag:]
        valid=visible[:-2*lag]&visible[lag:-lag]&visible[2*lag:]
        before=middle-previous;after=following-middle
        first=np.linalg.norm(before,axis=-1);second=np.linalg.norm(after,axis=-1)
        x_reverse=(before[:,:,0]*after[:,:,0]<0)&(np.minimum(abs(before[:,:,0]),abs(after[:,:,0]))>=x_threshold)
        xy_reverse=(np.sum(before*after,axis=-1)<=policy['minimum_reversal_cosine']*first*second)&(np.minimum(first,second)>=xy_threshold)
        reversals=(x_reverse|xy_reverse)&valid
        amplitude=np.minimum(first,second)/palm
        severe_joint=reversals&(amplitude>=policy['severe_excursion_hand_lengths'])
        for index in np.flatnonzero(reversals.sum(1)>=policy['coherent_joints']):
            frame=int(index+lag)
            joints=np.flatnonzero(reversals[index]).tolist()
            # Adjacent-frame reversals measure 15 Hz variation; longer lags
            # locate 5–7.5 Hz bursts and are retained as review evidence.
            event=dict(frame=frame,lag_frames=lag,joints=joints,joint_count=len(joints),
                horizontal_joints=np.flatnonzero(x_reverse[index]&valid[index]).tolist(),
                maximum_excursion_hand_lengths=float(amplitude[index,reversals[index]].max()),
                severe_joints=np.flatnonzero(severe_joint[index]).tolist())
            events.append(event)
            if lag==1:
                rapid.add(frame)
                if int(severe_joint[index].sum())>=policy['coherent_joints']:severe.add(frame)
    triplet=visible[:-2]&visible[1:-1]&visible[2:]
    coverage=float(triplet.mean())
    if coverage<policy['minimum_visible_joint_triplet_fraction']:
        status='insufficient_coverage'
    elif len(rapid)>=policy['rejection_rapid_reversal_frames'] or len(severe)>=policy['rejection_severe_reversal_frames']:
        status='high_oscillation'
    elif len(rapid)>=policy['review_rapid_reversal_frames'] or severe or any(event['lag_frames']>1 for event in events):
        status='borderline_motion'
    else:status='stable_motion'
    speed=np.linalg.norm(np.diff(points,axis=0),axis=-1)/palm
    valid_speed=visible[1:]&visible[:-1]
    return dict(status=status,palm_pixels=palm,coverage=coverage,rapid_frames=sorted(rapid),
        severe_frames=sorted(severe),events=events,x_threshold_pixels=x_threshold,xy_threshold_pixels=xy_threshold,
        p95_joint_speed_hand_lengths=float(np.percentile(speed[valid_speed],95)) if valid_speed.any() else None)


def flow_evidence(frames, points, visible, hands, policy=POLICY):
    """Compare only event-neighbor displacements with forward/backward-checked LK."""
    grays=[cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY) for frame in frames]
    checks=[]
    for side,hand in enumerate(hands):
        palm=hand['palm_pixels']
        if palm is None:continue
        candidates=[event for event in hand['events'] if event['lag_frames']==1]
        for event in candidates:
            center=event['frame'];joints=event['joints']
            mismatch=[];valid_count=0;errors=[]
            for start,end in [(center-1,center),(center,center+1)]:
                usable=[j for j in joints if visible[start,side,j] and visible[end,side,j]]
                if not usable:continue
                initial=points[start,side,usable].astype(np.float32).reshape(-1,1,2)
                tracked,ok,_=cv2.calcOpticalFlowPyrLK(grays[start],grays[end],initial,None,
                    winSize=(policy['flow_window_pixels'],)*2,maxLevel=policy['flow_levels'])
                if tracked is None:continue
                returned,back_ok,_=cv2.calcOpticalFlowPyrLK(grays[end],grays[start],tracked,None,
                    winSize=(policy['flow_window_pixels'],)*2,maxLevel=policy['flow_levels'])
                if returned is None:continue
                valid=ok.ravel().astype(bool)&back_ok.ravel().astype(bool)
                valid &= np.linalg.norm(returned[:,0]-initial[:,0],axis=1)<=policy['maximum_forward_backward_error_pixels']
                valid &= np.isfinite(tracked[:,0]).all(1)
                delta=points[end,side,usable]-tracked[:,0]
                error=np.linalg.norm(delta,axis=1)
                threshold=max(policy['image_mismatch_pixels'],policy['image_mismatch_hand_lengths']*palm)
                valid_count+=int(valid.sum());errors.extend(error[valid].tolist())
                mismatch.extend((error[valid]>threshold).tolist())
            fraction=float(np.mean(mismatch)) if mismatch else None
            confirmed=valid_count>=policy['minimum_flow_confirmed_joints'] and fraction>=policy['minimum_flow_mismatch_fraction']
            checks.append(dict(side=('Left','Right')[side],frame=center,tracked_joint_edges=valid_count,
                mismatch_fraction=fraction,median_mismatch_pixels=float(np.median(errors)) if errors else None,
                detector_motion_disagrees_with_image=bool(confirmed)))
    return checks


def assess(cache, frames, *, policy=None, excluded=False):
    policy = dict(POLICY, **(policy or {}))
    points, visible = coordinates(cache)
    if len(frames) != len(points):raise ValueError('Image and skeleton frame counts differ')
    hands = [measure(points[:, side], visible[:, side], policy) for side in range(2)]
    checks = flow_evidence(frames, points, visible, hands, policy) if any(hand['events'] for hand in hands) else []
    high = any(hand['status'] == 'high_oscillation' for hand in hands)
    insufficient = any(hand['status'] == 'insufficient_coverage' for hand in hands)
    borderline = any(hand['status'] == 'borderline_motion' for hand in hands)
    confirmed = [check for check in checks if check['detector_motion_disagrees_with_image']]
    confirmed_high = high and len(confirmed) >= policy['minimum_confirmed_reversal_frames']
    if excluded or confirmed_high:decision = 'exclude_jitter'
    elif high or insufficient or borderline:decision = 'review_motion'
    else:decision = 'passes_motion_filter'
    reasons = []
    for condition, reason in [(excluded, 'explicitly_excluded_sample'), (high, 'repeated_rapid_joint_reversals'),
        (insufficient, 'insufficient_visible_joint_triplets'), (borderline, 'borderline_or_longer_period_reversal'),
        (bool(confirmed), 'landmark_motion_disagrees_with_image_flow'),
        (high and not confirmed_high, 'high_reversal_motion_needs_image_verification')]:
        if condition:reasons.append(reason)
    return dict(decision=decision, eligible=decision != 'exclude_jitter', reasons=reasons,
        frame_indices=sorted({event['frame'] for hand in hands for event in hand['events']}),
        rapid_reversal_hand_frames=sum(len(hand['rapid_frames']) for hand in hands),
        severe_reversal_hand_frames=sum(len(hand['severe_frames']) for hand in hands),
        flow_confirmed_hand_frames=len(confirmed), flow_checks=checks, left=hands[0], right=hands[1],
        policy=policy, human_verified=False)
