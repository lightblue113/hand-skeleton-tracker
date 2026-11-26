"""Run the bundled float TFLite hand models with PyTorch CPU kernels.

This backend never imports MediaPipe's native library. It supports only the
operators used by models/hand_landmarker.task and rejects other models/ops.
The preprocessing and decoding follow MediaPipe's palm/hand graph settings:
https://github.com/google-ai-edge/mediapipe/tree/v0.10.18/mediapipe/modules
The FlatBuffer field layout follows TensorFlow's TFLite schema:
https://github.com/tensorflow/tensorflow/blob/v2.16.1/tensorflow/lite/schema/schema.fbs
"""

from __future__ import annotations

import math
import os
import struct
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np
from flatbuffers import number_types as nt
from flatbuffers.table import Table

# Ascend's PyTorch plugin is unnecessary for this CPU backend.
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import torch
import torch.nn.functional as F


def _scalar(table, field, flags=nt.Int32Flags, default=0):
    offset = table.Offset(4 + 2 * field)
    return table.Get(flags, table.Pos + offset) if offset else default


def _table(table, field):
    offset = table.Offset(4 + 2 * field)
    return Table(table.Bytes, table.Indirect(table.Pos + offset)) if offset else None


def _tables(table, field):
    offset = table.Offset(4 + 2 * field)
    if not offset:
        return []
    return [Table(table.Bytes, table.Indirect(table.Vector(offset) + 4 * i))
            for i in range(table.VectorLen(offset))]


def _vector(table, field, flags=nt.Int32Flags):
    offset = table.Offset(4 + 2 * field)
    return table.GetVectorAsNumpy(flags, offset) if offset else np.empty(0)


def _activation(value, kind):
    if kind == 0:
        return value
    if kind == 1:
        return value.relu()
    if kind == 2:
        return value.clamp(-1, 1)
    if kind == 3:
        return value.clamp(0, 6)
    raise ValueError(f"Unsupported TFLite activation {kind}")


def _same_padding(value, kernel, stride, dilation=(1, 1), fill=0.0):
    h, w = value.shape[-2:]
    kh, kw = kernel
    sh, sw = stride
    dh, dw = dilation
    ph = max(0, (math.ceil(h / sh) - 1) * sh + (kh - 1) * dh + 1 - h)
    pw = max(0, (math.ceil(w / sw) - 1) * sw + (kw - 1) * dw + 1 - w)
    return F.pad(value, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=fill)


class FloatTFLiteModel:
    """Evaluate the small, fixed float graphs contained in the task archive."""

    SUPPORTED = {0, 2, 3, 4, 6, 9, 14, 17, 22, 23, 34, 40, 54}

    def __init__(self, data):
        if data[4:8] != b"TFL3":
            raise ValueError("Expected a TFLite model")
        model = Table(data, struct.unpack_from("<I", data)[0])
        codes = [_scalar(c, 3, default=_scalar(c, 0, nt.Int8Flags))
                 for c in _tables(model, 1)]
        graphs = _tables(model, 2)
        if len(graphs) != 1:
            raise ValueError("Only single-subgraph hand models are supported")
        graph = graphs[0]
        tensors = _tables(graph, 0)
        buffers = _tables(model, 4)
        self.shapes = [tuple(int(v) for v in _vector(t, 0)) for t in tensors]
        self.inputs = tuple(int(v) for v in _vector(graph, 1))
        self.outputs = tuple(int(v) for v in _vector(graph, 2))
        self.constants = {}
        types = {0: np.float32, 1: np.float16, 2: np.int32}
        for i, tensor in enumerate(tensors):
            kind = _scalar(tensor, 1, nt.Int8Flags)
            if kind not in types:
                raise ValueError(f"Unsupported TFLite tensor type {kind}")
            raw = _vector(buffers[_scalar(tensor, 2, nt.Uint32Flags)], 0, nt.Uint8Flags)
            if len(raw):
                array = np.frombuffer(raw, dtype=types[kind]).reshape(self.shapes[i]).copy()
                self.constants[i] = torch.from_numpy(array)
        self.operations = []
        for op in _tables(graph, 3):
            code = codes[_scalar(op, 0, nt.Uint32Flags)]
            if code not in self.SUPPORTED:
                raise ValueError(f"Unsupported TFLite hand-model operator {code}")
            inputs = tuple(int(v) for v in _vector(op, 1))
            outputs = tuple(int(v) for v in _vector(op, 2))
            options = _table(op, 4)
            if code == 6:
                if inputs[0] not in self.constants:
                    raise ValueError("Only constant float16 dequantization is supported")
                self.constants[outputs[0]] = self.constants[inputs[0]].float()
                continue
            self.operations.append((code, inputs, outputs, options))
        self.weights = {}
        for code, inputs, _, _ in self.operations:
            if code == 3:
                self.weights[inputs[1]] = self.constants[inputs[1]].permute(0, 3, 1, 2).contiguous()
            elif code == 4:
                self.weights[inputs[1]] = self.constants[inputs[1]].permute(3, 0, 1, 2).contiguous()

    @torch.inference_mode()
    def __call__(self, image):
        values = dict(self.constants)
        values[self.inputs[0]] = torch.from_numpy(np.ascontiguousarray(image)).float()
        for code, inputs, outputs, options in self.operations:
            args = [values[i] for i in inputs if i >= 0]
            if code in (3, 4):
                depthwise = code == 4
                stride = (_scalar(options, 2), _scalar(options, 1))
                dilation = (_scalar(options, 6 if depthwise else 5, default=1),
                            _scalar(options, 5 if depthwise else 4, default=1))
                value = args[0].permute(0, 3, 1, 2)
                weight = self.weights[inputs[1]]
                if _scalar(options, 0, nt.Int8Flags) == 0:
                    value = _same_padding(value, weight.shape[-2:], stride, dilation)
                value = F.conv2d(value, weight, args[2] if len(args) > 2 else None,
                                 stride=stride, dilation=dilation,
                                 groups=value.shape[1] if depthwise else 1)
                value = _activation(value, _scalar(options, 4 if depthwise else 3, nt.Int8Flags))
                value = value.permute(0, 2, 3, 1)
            elif code == 0:
                value = _activation(args[0] + args[1], _scalar(options, 0, nt.Int8Flags))
            elif code == 54:
                value = torch.where(args[0] >= 0, args[0], args[0] * args[1])
            elif code == 14:
                value = args[0].sigmoid()
            elif code == 9:
                value = F.linear(args[0].reshape(-1, args[1].shape[1]), args[1],
                                 args[2] if len(args) > 2 else None)
                value = _activation(value, _scalar(options, 0, nt.Int8Flags))
            elif code == 40:
                value = args[0].mean(tuple(int(x) for x in args[1]),
                                     keepdim=bool(_scalar(options, 0, nt.BoolFlags)))
            elif code == 22:
                value = args[0].contiguous().reshape(self.shapes[outputs[0]])
            elif code == 2:
                value = torch.cat(args, dim=_scalar(options, 0))
                value = _activation(value, _scalar(options, 1, nt.Int8Flags))
            elif code == 34:
                padding = [int(v) for pair in reversed(args[1].tolist()) for v in pair]
                value = F.pad(args[0], padding)
            elif code == 17:
                value = args[0].permute(0, 3, 1, 2)
                stride = (_scalar(options, 2), _scalar(options, 1))
                kernel = (_scalar(options, 4), _scalar(options, 3))
                if _scalar(options, 0, nt.Int8Flags) == 0:
                    value = _same_padding(value, kernel, stride, fill=-math.inf)
                value = F.max_pool2d(value, kernel, stride)
                value = _activation(value, _scalar(options, 5, nt.Int8Flags)).permute(0, 2, 3, 1)
            elif code == 23:
                value = args[0].permute(0, 3, 1, 2)
                oh, ow = (int(v) for v in args[1])
                ih, iw = value.shape[-2:]
                align = bool(_scalar(options, 0, nt.BoolFlags))
                half = bool(_scalar(options, 1, nt.BoolFlags))
                def positions(n, old):
                    if align:
                        return torch.linspace(0, old - 1, n)
                    if half:
                        return (torch.arange(n).float() + 0.5) * old / n - 0.5
                    return torch.arange(n).float() * old / n
                ys, xs = torch.meshgrid(positions(oh, ih), positions(ow, iw), indexing="ij")
                grid = torch.stack((2 * xs / max(iw - 1, 1) - 1,
                                    2 * ys / max(ih - 1, 1) - 1), dim=-1)[None]
                value = F.grid_sample(value, grid, padding_mode="border", align_corners=True)
                value = value.permute(0, 2, 3, 1)
            if tuple(value.shape) != self.shapes[outputs[0]]:
                raise RuntimeError(f"TFLite operator {code}: {tuple(value.shape)} != {self.shapes[outputs[0]]}")
            values[outputs[0]] = value
        return [values[i].numpy() for i in self.outputs]


@lru_cache(maxsize=2)
def _models(path):
    torch.set_num_threads(max(1, int(os.environ.get("HAND_CPU_THREADS", "1"))))
    with zipfile.ZipFile(path) as archive:
        return (FloatTFLiteModel(archive.read("hand_detector.tflite")),
                FloatTFLiteModel(archive.read("hand_landmarks_detector.tflite")))


def _anchors():
    # Four SSD layers, with the three stride-16 layers sharing a grid.
    return np.array([((x + .5) / size, (y + .5) / size)
                     for size, count in ((24, 2), (12, 6))
                     for y in range(size) for x in range(size) for _ in range(count)], dtype=np.float32)


def _weighted_nms(boxes, scores, threshold=.3):
    order = np.argsort(-scores)
    selected = []
    while len(order):
        current = boxes[order]
        minimum = np.maximum(current[:, :2], current[0, :2])
        maximum = np.minimum(current[:, 2:4], current[0, 2:4])
        intersection = np.maximum(maximum - minimum, 0).prod(axis=1)
        areas = np.maximum(current[:, 2:4] - current[:, :2], 0).prod(axis=1)
        overlap = intersection / np.maximum(areas + areas[0] - intersection, 1e-8)
        group = overlap > threshold
        group[0] = True
        weights = scores[order[group]]
        selected.append(((current[group] * weights[:, None]).sum(axis=0) / weights.sum(),
                         float(weights.mean())))
        order = order[~group]
    return selected


@dataclass
class Image:
    image_format: object
    data: np.ndarray


IMAGE_API = SimpleNamespace(Image=Image, ImageFormat=SimpleNamespace(SRGB="RGB"))


def _handedness(probability):
    # The Tasks graph maps the first binary score to Right, despite the
    # legacy Left/Right label order in the TFLite archive's metadata.
    return "Right" if probability >= .5 else "Left"


class TorchHandDetector:
    """MediaPipe-shaped adapter with palm detection on every frame.

    Existing crop recovery and temporal stabilization stay in the pipeline.
    Unlike MediaPipe VIDEO mode, this adapter has no internal ROI tracker.
    """

    def __init__(self, model_path, detection_confidence, presence_confidence,
                 tracking_confidence, running_mode="VIDEO"):
        if running_mode not in ("IMAGE", "VIDEO"):
            raise ValueError(f"Unsupported running mode {running_mode}")
        self.palm, self.hand = _models(os.path.realpath(model_path))
        self.anchors = _anchors()
        self.detection_confidence = detection_confidence
        self.presence_confidence = presence_confidence
        self.running_mode = running_mode
        self.timestamp = None

    def close(self):
        pass

    def detect_for_video(self, image, timestamp_ms):
        if self.running_mode != "VIDEO":
            raise ValueError("detect_for_video requires VIDEO mode")
        if self.timestamp is not None and timestamp_ms <= self.timestamp:
            raise ValueError("Video timestamps must increase")
        self.timestamp = timestamp_ms
        return self.detect(image)

    def detect(self, image):
        rgb = image.data
        h, w = rgb.shape[:2]
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Hand detector requires an RGB uint8 image")
        side = max(h, w)
        scale = 192.0 / side
        affine = np.array([[scale, 0, (192 - w * scale) / 2],
                           [0, scale, (192 - h * scale) / 2]], dtype=np.float32)
        resized = cv2.warpAffine(rgb, affine, (192, 192), flags=cv2.INTER_LINEAR)
        regression, logits = self.palm(resized[None].astype(np.float32) / 255.)
        scores = 1. / (1. + np.exp(-np.clip(logits[0, :, 0], -80, 80)))
        keep = scores >= self.detection_confidence
        raw = regression[0, keep]
        anchors = self.anchors[keep]
        centers = raw[:, :2] / 192 + anchors
        sizes = raw[:, 2:4] / 192
        keypoints = raw[:, 4:].reshape(-1, 7, 2) / 192 + anchors[:, None]
        boxes = np.concatenate((centers - sizes / 2, centers + sizes / 2,
                                keypoints.reshape(-1, 14)), axis=1)
        result = SimpleNamespace(hand_landmarks=[], handedness=[])
        for box, _ in _weighted_nms(boxes, scores[keep]):
            center = (box[:2] + box[2:4]) / 2 * side - np.array([(side - w) / 2, (side - h) / 2])
            size = (box[2:4] - box[:2]) * side
            points = box[4:].reshape(7, 2) * side
            direction = points[2] - points[0]
            rotation = math.pi / 2 + math.atan2(direction[1], direction[0])
            c, s = math.cos(rotation), math.sin(rotation)
            # Shift toward the fingers before expanding the palm rectangle.
            center += np.array([s, -c]) * size[1] * .5
            extent = float(max(size) * 2.6)
            if extent <= 1:
                continue
            xaxis, yaxis = np.array([c, s]), np.array([-s, c])
            source = np.float32([center - extent / 2 * (xaxis + yaxis),
                                 center + extent / 2 * (xaxis - yaxis),
                                 center + extent / 2 * (-xaxis + yaxis)])
            transform = cv2.getAffineTransform(source, np.float32([[0, 0], [224, 0], [0, 224]]))
            crop = cv2.warpAffine(rgb, transform, (224, 224), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            landmarks, presence, handedness, _ = self.hand(crop[None].astype(np.float32) / 255.)
            if float(presence[0, 0]) < self.presence_confidence:
                continue
            local = landmarks.reshape(21, 3)
            inverse = cv2.invertAffineTransform(transform)
            xy = local[:, :2] @ inverse[:, :2].T + inverse[:, 2]
            xyz = np.column_stack((xy[:, 0] / w, xy[:, 1] / h,
                                   local[:, 2] / 224 / .4 * extent / w))
            probability = float(handedness[0, 0])
            label = _handedness(probability)
            result.hand_landmarks.append([SimpleNamespace(x=float(x), y=float(y), z=float(z))
                                          for x, y, z in xyz])
            result.handedness.append([SimpleNamespace(category_name=label,
                                                     score=max(probability, 1 - probability))])
            if len(result.hand_landmarks) == 2:
                break
        return result
