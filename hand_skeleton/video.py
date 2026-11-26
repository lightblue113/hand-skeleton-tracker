"""Portable, bounded video decoding and aligned rendering."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw


def ffmpeg():
    explicit = os.environ.get('FFMPEG_BINARY') or os.environ.get('IMAGEIO_FFMPEG_EXE')
    if explicit:return explicit
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:pass
    installed = shutil.which('ffmpeg')
    if installed:
        encoders = subprocess.run([installed, '-hide_banner', '-encoders'], capture_output=True, text=True, check=True)
        if 'libx264' in encoders.stdout:return installed
    raise RuntimeError('Install imageio-ffmpeg or an FFmpeg build with libx264, or set FFMPEG_BINARY.')


def probe(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():raise ValueError(f'Cannot open video: {path}')
        info = dict(width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    fps=float(cap.get(cv2.CAP_PROP_FPS)), frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if min(info.values()) <= 0:raise ValueError(f'Invalid video metadata: {path}: {info}')
        info['duration'] = info['frames']/info['fps']
        return info
    finally:cap.release()


def read_window(path, start, count, *, roi=None, fps=30):
    info = probe(path)
    x, y, width, height = roi or (0, 0, info['width'], info['height'])
    if min(x, y) < 0 or min(width, height) <= 0 or x+width > info['width'] or y+height > info['height']:
        raise ValueError(f'ROI lies outside video: {roi}')
    command = [ffmpeg(), '-hide_banner', '-loglevel', 'error', '-threads', '1', '-ss', f'{start/fps:.9f}',
        '-i', str(path), '-vf', f'fps={fps},crop={width}:{height}:{x}:{y}:exact=1', '-frames:v', str(count),
        '-an', '-threads', '1', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    result = subprocess.run(command, capture_output=True, check=True)
    pixels = width*height*3
    if len(result.stdout) % pixels:raise ValueError('Decoder returned a partial frame')
    frames = np.frombuffer(result.stdout, np.uint8).reshape(-1, height, width, 3)
    if len(frames) < count:raise ValueError(f'Expected {count} frames, decoded {len(frames)} from {path}')
    return [frame.copy() for frame in frames[:count]]


def canvas_geometry(source_width, source_height, width=None, height=None):
    if (width is None) != (height is None):raise ValueError('Specify both width and height, or neither')
    if width is None:width, height = source_width, source_height
    if min(source_width, source_height, width, height) <= 0:raise ValueError('Canvas sizes must be positive')
    scale = min(width/source_width, height/source_height)
    resized_width = min(width, max(1, round(source_width*scale)))
    resized_height = min(height, max(1, round(source_height*scale)))
    return dict(x=(width-resized_width)//2, y=(height-resized_height)//2, width=resized_width, height=resized_height,
        source_width=source_width, keyboard_source_height=source_height, canvas_width=width, canvas_height=height)


def letterbox(frame, geometry):
    if (geometry['x'], geometry['y'], geometry['canvas_width'], geometry['canvas_height']) == (0, 0, frame.shape[1], frame.shape[0]):
        return frame.copy()
    result = np.zeros((geometry['canvas_height'], geometry['canvas_width'], 3), np.uint8)
    resized = cv2.resize(frame, (geometry['width'], geometry['height']), interpolation=cv2.INTER_LINEAR)
    x, y = geometry['x'], geometry['y']
    result[y:y+geometry['height'], x:x+geometry['width']] = resized
    return result


def common_crop(panels, height):
    occupied = np.zeros(height, bool)
    for frames in panels:
        for frame in frames:occupied |= (frame > 16).any(axis=(1, 2))
    rows = np.flatnonzero(occupied)
    if not len(rows):return 0, height
    return max(0, int(rows[0])-8)//2*2, min(height, (int(rows[-1])+10)//2*2)


def vertical(frames, labels, top, bottom):
    width = frames[0].shape[1]; header = 22
    canvas = Image.new('RGB', (width, (bottom-top+header)*len(frames)), 'black'); draw = ImageDraw.Draw(canvas)
    for index, (frame, label) in enumerate(zip(frames, labels)):
        first = index*(bottom-top+header)
        draw.text((8, first+4), label, fill='white')
        canvas.paste(Image.fromarray(cv2.cvtColor(frame[top:bottom], cv2.COLOR_BGR2RGB)), (0, first+header))
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def encode(path, frames, fps=30, *, skeleton=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    # YUV444 supports odd input/ROI sizes without adding or removing pixels.
    pixel_format = 'yuv444p' if width % 2 or height % 2 else 'yuv420p'
    # Skeleton I-frames avoid ghost pixels from temporal compression.
    options = ['-g', '1'] if skeleton else []
    handle, staging = tempfile.mkstemp(prefix='skeleton-video-', suffix='.mp4'); os.close(handle)
    process = subprocess.Popen([ffmpeg(), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-s', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-crf', '16',
        '-preset', 'fast', '-threads', '2', *options, '-pix_fmt', pixel_format, '-movflags', '+faststart', staging],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            if frame.shape != (height, width, 3) or frame.dtype != np.uint8:raise ValueError('Inconsistent rendered frame')
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        error = process.stderr.read().decode(); code = process.wait()
        if code:raise RuntimeError(f'Video encoding failed: {error}')
        actual = probe(staging)
        if (actual['width'], actual['height'], actual['frames']) != (width, height, len(frames)):
            raise AssertionError('Encoded video geometry changed')
        if abs(actual['fps']-fps) > 1e-6:raise AssertionError('Encoded video timing changed')
        shutil.move(staging, path)
    finally:
        if process.poll() is None:process.kill(); process.wait()
        Path(staging).unlink(missing_ok=True)
    return actual


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix='skeleton-json-', suffix='.json')
    try:
        with os.fdopen(handle, 'w') as stream:json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
        shutil.move(temporary, path)
    finally:Path(temporary).unlink(missing_ok=True)
