"""Resolve and verify public model assets without writing weights into the repo."""

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

ASSETS = {
    "hand_landmarker.task": {
        "url": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "sha256": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    },
    "rtmpose_hand5.zip": {
        "url": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip",
        "sha256": "45c9e1aa21b8fe33859973c49bce4647645d312e7a226e398a42f9137d44a56d",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):digest.update(chunk)
    return digest.hexdigest()


def model_directory(value=None):
    if value:return Path(value).expanduser().resolve()
    if os.environ.get('HAND_SKELETON_MODEL_DIR'):
        return Path(os.environ['HAND_SKELETON_MODEL_DIR']).expanduser().resolve()
    if os.environ.get('MODEL_CACHE'):
        return Path(os.environ['MODEL_CACHE']).expanduser()/'hand_pose'/'skeleton_pipeline'
    return Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'hand-skeleton-pipeline'/'models'


def verify_models(directory):
    directory = model_directory(directory)
    for name, spec in ASSETS.items():
        path = directory/name
        if not path.is_file():raise FileNotFoundError(f'{path} is missing. Run: python -m hand_skeleton models')
        if sha256(path) != spec['sha256']:raise ValueError(f'Model checksum mismatch: {path}')
    return directory


def setup_models(directory=None, hand_source=None, pose_source=None):
    directory = model_directory(directory); directory.mkdir(parents=True, exist_ok=True)
    sources = {'hand_landmarker.task': hand_source, 'rtmpose_hand5.zip': pose_source}
    for name, spec in ASSETS.items():
        destination = directory/name
        if destination.is_file():
            if sha256(destination) != spec['sha256']:raise ValueError(f'Model checksum mismatch: {destination}')
            print(f'OK {destination}', flush=True); continue
        source = sources[name]
        if source:
            source = Path(source).expanduser().resolve()
            if sha256(source) != spec['sha256']:raise ValueError(f'Model checksum mismatch: {source}')
            destination.symlink_to(source)
        else:
            handle, temporary = tempfile.mkstemp(prefix='hand-model-', suffix='.download')
            os.close(handle)
            try:
                print(f'Downloading {name}', flush=True)
                with urllib.request.urlopen(spec['url'], timeout=120) as response, open(temporary, 'wb') as output:
                    shutil.copyfileobj(response, output, length=1024*1024)
                if sha256(temporary) != spec['sha256']:raise ValueError(f'Download checksum mismatch: {name}')
                shutil.move(temporary, destination)
            finally:Path(temporary).unlink(missing_ok=True)
        print(f'OK {destination}', flush=True)
    return verify_models(directory)

