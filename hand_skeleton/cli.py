"""Small command line interface for extraction and motion screening."""

import argparse
import os
from pathlib import Path


def main():
    os.environ.setdefault('TORCH_DEVICE_BACKEND_AUTOLOAD', '0')
    os.environ.setdefault('OPENCV_FFMPEG_THREADS', '1')
    parser = argparse.ArgumentParser(description='Hand-action videos → colored skeletons → motion filtering')
    commands = parser.add_subparsers(dest='command', required=True)
    models = commands.add_parser('models', help='Download and verify the two model assets')
    models.add_argument('--models', type=Path)
    models.add_argument('--hand-source', type=Path, help='Use an existing hand_landmarker.task without downloading')
    models.add_argument('--pose-source', type=Path, help='Use an existing RTMPose archive without downloading')
    for name in ['extract', 'run']:
        command = commands.add_parser(name, help='Extract videos'+(' and filter motion' if name=='run' else ''))
        command.add_argument('--input', type=Path, required=True, help='One video or a directory of videos')
        command.add_argument('--output', type=Path, required=True)
        command.add_argument('--models', type=Path)
        command.add_argument('--clip-frames', type=int, default=81)
        command.add_argument('--stride', type=int, help='Stride on the normalized 30-fps timeline; default: clip length')
        command.add_argument('--roi', type=int, nargs=4, metavar=('X','Y','W','H'),
                             help='Hand-region crop in original input pixels; output defaults to W x H')
        command.add_argument('--width', type=int, help='Optional output width; specify together with --height; default: input or ROI width')
        command.add_argument('--height', type=int, help='Optional output height; specify together with --width; default: input or ROI height')
        command.add_argument('--workers', type=int, default=1)
        command.add_argument('--threads', type=int, default=2)
        command.add_argument('--max-segments', type=int)
        if name=='run':command.add_argument('--policy', type=Path)
    screening = commands.add_parser('filter', help='Recompute filtering from saved landmarks and input frames')
    screening.add_argument('--output', type=Path, required=True)
    screening.add_argument('--policy', type=Path)
    args = parser.parse_args()
    from .models import model_directory, setup_models
    if args.command=='models':
        setup_models(args.models, args.hand_source, args.pose_source); return
    from .pipeline import extract_videos, filter_collection
    if args.command in ('extract','run'):
        extract_videos(args.input, args.output, models=model_directory(args.models), clip_frames=args.clip_frames,
            stride=args.stride, width=args.width, height=args.height, roi=args.roi,
            workers=args.workers, threads=args.threads, max_segments=args.max_segments)
    if args.command in ('filter','run'):filter_collection(args.output, args.policy)
