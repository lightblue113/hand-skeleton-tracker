from pathlib import Path

import numpy as np
import pytest

from hand_skeleton.video import canvas_geometry, encode, letterbox, probe, read_window, vertical


def test_explicit_letterbox_preserves_aspect_ratio_and_columns():
    geometry = canvas_geometry(1920, 328, 832, 480)
    assert (geometry['x'], geometry['y'], geometry['width'], geometry['height']) == (0, 169, 832, 142)
    source = np.zeros((328, 1920, 3), np.uint8); source[:, 960:1000] = 250
    output = letterbox(source, geometry)
    assert output.shape == (480, 832, 3) and not output[:169].any()
    assert output[200, 416:432].max() == 250


@pytest.mark.parametrize('width,height',[(1920,328),(640,480),(65,49),(33,29)])
def test_default_canvas_preserves_input_or_roi_size_and_all_pixels(width,height):
    geometry=canvas_geometry(width,height)
    assert (geometry['x'],geometry['y'],geometry['width'],geometry['height'])==(0,0,width,height)
    source=np.random.default_rng(7).integers(0,256,(height,width,3),dtype=np.uint8)
    np.testing.assert_array_equal(letterbox(source,geometry),source)


def test_explicit_resize_requires_both_dimensions():
    with pytest.raises(ValueError,match='both'):canvas_geometry(640,480,width=320)


def test_decoder_resamples_15fps_input_and_keeps_rgb_positions(tmp_path):
    frames = []
    for index in range(6):
        image = np.zeros((48,64,3),np.uint8); image[14:32,20:32] = 50+index*20; frames.append(image)
    path = tmp_path/'input.mp4'; encode(path, frames, fps=15)
    decoded = read_window(path, 0, 12)
    assert len(decoded) == 12 and decoded[0].shape == (48,64,3)
    assert decoded[1][20,24].mean() < decoded[-1][20,24].mean()
    cropped = read_window(path, 0, 6, roi=[16,8,32,32])
    assert len(cropped) == 6 and cropped[0].shape == (32,32,3)
    odd_cropped=read_window(path,0,6,roi=[9,7,33,29])
    assert len(odd_cropped)==6 and odd_cropped[0].shape==(29,33,3)
    with pytest.raises(ValueError, match='ROI'):read_window(path,0,3,roi=[60,0,32,32])


def test_odd_dimensions_are_encoded_without_padding_or_cropping(tmp_path):
    frames=[np.full((49,65,3),120,np.uint8)]*3
    path=tmp_path/'odd.mp4';encode(path,frames)
    assert (probe(path)['width'],probe(path)['height'])==(65,49)
    assert all(frame.shape==(49,65,3) for frame in read_window(path,0,3))


def test_vertical_comparison_uses_one_crop_and_timing(tmp_path):
    source = np.zeros((48,64,3),np.uint8); source[16:28,20:26] = [20,220,40]
    result = vertical([source,source,source],['input','overlay','skeleton'],8,36)
    assert result.shape == (150,64,3)
    for index in range(3):np.testing.assert_array_equal(result[index*50+22:index*50+50],source[8:36])
    output = tmp_path/'comparison.mp4'; encode(output,[result]*3)
    assert probe(output)['frames'] == 3 and probe(output)['fps'] == 30
