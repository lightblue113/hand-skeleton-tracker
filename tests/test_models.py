from pathlib import Path

import pytest

from hand_skeleton import models


def test_model_cache_is_external_and_environment_override_works(tmp_path,monkeypatch):
    monkeypatch.delenv('HAND_SKELETON_MODEL_DIR',raising=False)
    monkeypatch.setenv('MODEL_CACHE',str(tmp_path/'cache'))
    assert models.model_directory()==tmp_path/'cache/hand_pose/skeleton_pipeline'
    monkeypatch.setenv('HAND_SKELETON_MODEL_DIR',str(tmp_path/'custom'))
    assert models.model_directory()==tmp_path/'custom'


def test_existing_weights_are_verified_and_reused_without_network(tmp_path,monkeypatch):
    source=tmp_path/'existing.bin';source.write_bytes(b'weights')
    monkeypatch.setattr(models,'ASSETS',{'hand_landmarker.task':dict(url='unused',sha256=models.sha256(source))})
    destination=tmp_path/'cache'
    assert models.setup_models(destination,hand_source=source)==destination
    assert (destination/'hand_landmarker.task').is_symlink()
    assert models.verify_models(destination)==destination
    source.write_bytes(b'changed')
    with pytest.raises(ValueError,match='checksum'):models.verify_models(destination)
