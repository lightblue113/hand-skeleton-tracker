import json
from pathlib import Path

import numpy as np
import pytest

from hand_skeleton.motion import assess
from hand_skeleton.models import sha256
from hand_skeleton.pipeline import extract_videos, filter_collection, plan, process
from hand_skeleton.video import encode


def make_video(path, count=9):
    frames=[]
    for index in range(count):
        image=np.zeros((48,64,3),np.uint8);image[12:35,12+index:30+index]=[90,140,200];frames.append(image)
    encode(path,frames)


def test_planning_separates_duplicate_names_and_excludes_output_directory(tmp_path):
    input_path=tmp_path/'inputs';output=input_path/'outputs'
    for name in ['one/same.mp4','two/same.mp4','outputs/generated.mp4']:make_video(input_path/name)
    config=dict(clip_frames=9,stride=9,roi=None)
    jobs=plan(input_path,output,config)
    assert len(jobs)==2 and len({job['segment'] for job in jobs})==2
    assert {job['source_name'] for job in jobs}=={'one/same.mp4','two/same.mp4'}
    with pytest.raises(ValueError,match='differ'):plan(input_path,input_path,config)


@pytest.mark.parametrize('width,height,roi,expected',[(None,None,None,(64,48)),
    (None,None,[9,7,33,29],(33,29)),(80,64,None,(80,64))])
def test_extract_render_filter_and_resume_preserve_source_and_policy(tmp_path,monkeypatch,width,height,roi,expected):
    source=tmp_path/'00011092.mp4';make_video(source);original_hash=sha256(source)
    calls=[]
    def extraction(images,models,**kwargs):
        calls.append(True);frames=[]
        for index in range(len(images)):
            hands=[]
            for side,offset in [('Left',0),('Right',.4)]:
                points=[[.12+offset+(joint%5)*.025,.25+(joint//5)*.05,0] for joint in range(21)]
                hands.append(dict(handedness=side,landmarks=points,visible=[True]*21,predicted=False,
                    extraction_evidence=dict(method='direct_per_frame_multicrop'),abnormal_reasons=[]))
            frames.append(dict(frame=index,hands=hands))
        return dict(frame_summary=frames,issues=[],direct_detector_usage={'test':len(images)*2},
            second_detector_model_sha256='test',hand_side_assignment='screen order',initial_seeds='fresh')
    monkeypatch.setattr('hand_skeleton.extraction.extract',extraction)
    output=tmp_path/'results'
    config=dict(models=str(tmp_path/'models'),clip_frames=9,stride=9,width=width,height=height,roi=roi,threads=1)
    job=plan(source,output,config)[0];row=process(job)
    assert process(job)==row and len(calls)==1
    (output/'manifest.jsonl').write_text(json.dumps(row)+'\n')
    result=filter_collection(output)
    assert result['groups']=={'exclude_jitter':1} and result['usable']==0
    assert not (output/'usable.jsonl').read_text()
    assert 'Skeleton only' in (output/'index.html').read_text()
    assert sha256(source)==original_hash
    assert row['output_size']==dict(width=expected[0],height=expected[1])
    assert row['roi']==roi
    for name in ['target.mp4','skeleton_only.mp4','skeleton_with_hand.mp4']:
        assert (row['formats'][name]['width'],row['formats'][name]['height'])==expected
    for name in ['target.mp4','skeleton_only.mp4','skeleton_with_hand.mp4','comparison.mp4','landmarks.json','motion.json']:
        assert (output/'samples'/row['segment']/name).is_file()
    altered=dict(job,config=dict(config,width=96,height=64))
    with pytest.raises(ValueError,match='another configuration'):process(altered)


def test_motion_decisions_keep_review_and_pass_but_exclude_explicit_negative():
    template=np.array([[.1+(index%5)*.01,.2+(index//5)*.04,0] for index in range(21)])
    hand=dict(handedness='Left',landmarks=template.tolist(),visible=[True]*21)
    cache=dict(source_geometry=dict(width=832,height=120,x=0,y=180),frame_summary=[dict(hands=[hand]) for _ in range(9)])
    frames=[np.zeros((480,832,3),np.uint8)]*9
    result=assess(cache,frames)
    assert result['decision']=='review_motion' and result['eligible']
    cache['frame_summary']=[dict(hands=[hand,dict(hand,handedness='Right')]) for _ in range(9)]
    result=assess(cache,frames)
    assert result['decision']=='passes_motion_filter' and result['eligible']
    result=assess(cache,frames,excluded=True)
    assert result['decision']=='exclude_jitter' and not result['eligible']


def test_changed_configuration_does_not_overwrite_saved_settings(tmp_path,monkeypatch):
    source=tmp_path/'source.mp4';make_video(source)
    output=tmp_path/'outputs';output.mkdir()
    previous={'unrelated':'configuration'}
    settings=output/'settings.json';settings.write_text(json.dumps(previous))
    monkeypatch.setattr('hand_skeleton.pipeline.verify_models',lambda path: tmp_path/'models')
    with pytest.raises(ValueError,match='another configuration'):
        extract_videos(source,output,models=tmp_path/'models',clip_frames=9,width=64,height=48)
    assert json.loads(settings.read_text())==previous


def test_pipeline_rejects_only_one_requested_resize_dimension(tmp_path,monkeypatch):
    with pytest.raises(ValueError,match='both'):
        extract_videos(tmp_path/'source.mp4',tmp_path/'outputs',models=tmp_path/'models',width=320)
