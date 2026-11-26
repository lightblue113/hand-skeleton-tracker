import numpy as np
import pytest

from hand_skeleton.motion import measure, coordinates, flow_evidence


def hand_sequence(frames=81):
    template=np.zeros((21,2),float)
    template[:,0]=np.linspace(10,60,21);template[:,1]=np.linspace(70,10,21)
    return np.broadcast_to(template,(frames,21,2)).copy(),np.ones((frames,21),bool)


def test_constant_velocity_and_smooth_fast_translation_pass():
    xy,visible=hand_sequence()
    xy[:,:,0]+=np.arange(len(xy))[:,None]*18
    result=measure(xy,visible)
    assert result['status']=='stable_motion' and result['rapid_frames']==[]
    xy,visible=hand_sequence();xy[:,:,0]+=60*np.sin(np.arange(len(xy))[:,None]*2*np.pi/60)
    assert measure(xy,visible)['status']=='stable_motion'


def test_alternating_pose_jitter_is_rejected_and_scale_invariant():
    xy,visible=hand_sequence();xy[:,:,0]+=(np.arange(len(xy))%2)[:,None]*35
    result=measure(xy,visible)
    assert result['status']=='high_oscillation' and len(result['rapid_frames'])==79
    scaled=measure(xy*2,visible)
    assert scaled['rapid_frames']==result['rapid_frames'] and scaled['severe_frames']==result['severe_frames']
    assert scaled['palm_pixels']==pytest.approx(result['palm_pixels']*2)


def test_short_spike_is_reviewed_and_invisible_joints_cannot_create_events():
    xy,visible=hand_sequence();xy[30,:,0]+=25
    result=measure(xy,visible)
    assert result['status']=='borderline_motion' and result['rapid_frames']==[30]
    visible[29:32]=False
    result=measure(xy,visible)
    assert result['rapid_frames']==[] and result['status']=='stable_motion'
    visible[:60]=False
    assert measure(xy,visible)['status']=='insufficient_coverage'


def test_low_amplitude_noise_and_single_finger_do_not_reject_a_hand():
    xy,visible=hand_sequence();xy[:,:,0]+=(np.arange(len(xy))%2)[:,None]*1
    assert measure(xy,visible)['status']=='stable_motion'
    xy,visible=hand_sequence();xy[:,8,0]+=(np.arange(len(xy))%2)*30
    assert measure(xy,visible)['status']=='stable_motion'


def test_coordinate_mapping_keeps_original_x_and_visibility():
    hand=dict(handedness='Left',landmarks=[[.25,.5,0.]]*21,visible=[True]*21)
    cache=dict(source_geometry=dict(width=832,height=120,x=0,y=180),frame_summary=[dict(hands=[hand])])
    points,visible=coordinates(cache)
    np.testing.assert_array_equal(points[0,0,0],[208,240])
    assert visible[0,0].all() and not visible[0,1].any()


def test_image_flow_separates_landmark_jitter_from_matching_image_motion():
    import cv2
    cv2.setNumThreads(1)
    rng=np.random.default_rng(4)
    base=rng.integers(0,256,(100,140,3),dtype=np.uint8)
    points=np.zeros((9,2,21,2),float)
    points[:,:,:,0]=np.linspace(40,80,21)
    points[:,:,:,1]=np.linspace(35,60,21)
    visible=np.ones((9,2,21),bool)
    hands=[dict(palm_pixels=20.,events=[dict(frame=4,lag_frames=1,joints=list(range(8)))]),
           dict(palm_pixels=20.,events=[])]
    jitter=points.copy();jitter[::2,0,:,0]+=12
    evidence=flow_evidence([base]*9,jitter,visible,hands)
    assert evidence[0]['detector_motion_disagrees_with_image']
    assert evidence[0]['tracked_joint_edges']>=4
    moving=points.copy();frames=[]
    for index in range(9):
        displacement=2 if index%2==0 else 0
        frames.append(cv2.warpAffine(base,np.float32([[1,0,displacement],[0,1,0]]),(140,100)))
        moving[index,0,:,0]+=displacement
    matched=flow_evidence(frames,moving,visible,hands)
    assert not matched[0]['detector_motion_disagrees_with_image']
    assert matched[0]['median_mismatch_pixels']<1
