"""Video segmentation, extraction, review artifacts, and filtered manifests."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import html
import json
import multiprocessing
from pathlib import Path
import time
import traceback

import cv2
import numpy as np

from .models import sha256, verify_models
from .motion import POLICY, assess
from .render import draw_skeleton
from .video import canvas_geometry, common_crop, encode, letterbox, probe, read_window, vertical, write_json

VIDEO_SUFFIXES = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}
REQUIRED_OUTPUTS = ('target.mp4', 'skeleton_only.mp4', 'skeleton_with_hand.mp4',
                    'comparison.mp4', 'landmarks.json', 'extraction.json', 'sample.json')


def read_rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def write_rows(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows))


def plan(input_path, output, config, max_segments=None):
    input_path, output = Path(input_path).resolve(), Path(output).resolve()
    if not input_path.exists():raise FileNotFoundError(input_path)
    if input_path == output:raise ValueError('Input and output directories must differ')
    sources = [input_path] if input_path.is_file() else sorted(path for path in input_path.rglob('*')
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES and not path.is_relative_to(output))
    if not sources:raise ValueError('No input videos found')
    jobs = []; base = input_path.parent if input_path.is_file() else input_path
    for path in sources:
        info = probe(path); total = int(info['duration']*30+1e-5)
        roi = config.get('roi')
        if roi and (min(roi[:2]) < 0 or min(roi[2:]) <= 0 or roi[0]+roi[2] > info['width'] or roi[1]+roi[3] > info['height']):
            raise ValueError(f'Invalid ROI for {path}: {roi}')
        relative = str(path.relative_to(base)); source_key = hashlib.sha256(relative.encode()).hexdigest()[:8]
        source_hash = sha256(path)
        for start in range(0, total-config['clip_frames']+1, config['stride']):
            segment = f'{path.stem}_{source_key}_{start:08d}'
            jobs.append(dict(segment=segment, source=str(path), source_name=relative, source_sha256=source_hash,
                source_frames=total, start_frame=start, end_frame=start+config['clip_frames']-1,
                source_info=info, output=str(output), config=config))
            if max_segments is not None and len(jobs) >= max_segments:return jobs
    if not jobs:raise ValueError(f'No video contains {config["clip_frames"]} frames at 30 fps')
    return jobs


def process(job):
    from .extraction import extract
    started = time.monotonic(); config = job['config']; output = Path(job['output'])
    folder = output/'samples'/job['segment']; signature = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    if (folder/'sample.json').exists():
        previous = json.loads((folder/'sample.json').read_text())
        if previous['extraction_signature'] != signature:raise ValueError(f'Output belongs to another configuration: {folder}')
        if all((folder/name).is_file() for name in REQUIRED_OUTPUTS):return previous
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder/'status.json', dict(status='extracting', segment=job['segment']))
    first = max(0, job['start_frame']-8); end = min(job['source_frames'], job['end_frame']+9)
    images = read_window(job['source'], first, end-first, roi=config.get('roi'))
    def progress(done, total):
        write_json(folder/'status.json', dict(status='extracting', segment=job['segment'], frames_done=done, context_frames=total))
        print(f'{job["segment"]}: {done}/{total} frames', flush=True)
    extraction = extract(images, config['models'], threads=config['threads'], progress=progress)
    offset = job['start_frame']-first; count = config['clip_frames']
    images = images[offset:offset+count]
    geometry = canvas_geometry(images[0].shape[1], images[0].shape[0], config['width'], config['height'])
    selected = extraction['frame_summary'][offset:offset+count]
    for index, record in enumerate(selected):
        record['frame'] = job['start_frame']+index
        for hand in record['hands']:
            note = hand['extraction_evidence']
            if 'anchors' in note:note['anchors'] = [first+anchor for anchor in note['anchors']]
    cache = dict(version=1, source=job['source_name'], source_sha256=job['source_sha256'], fps=30,
        width=images[0].shape[1], height=images[0].shape[0], frames=count, start_frame=job['start_frame'],
        source_geometry=geometry, frame_summary=selected, roi=config.get('roi'),
        hand_side_assignment=extraction['hand_side_assignment'], initial_seeds=extraction['initial_seeds'])
    issues = [dict(issue, frame=issue['frame']-offset) for issue in extraction['issues'] if offset <= issue['frame'] < offset+count]
    targets = [letterbox(image, geometry) for image in images]
    skeletons = [draw_skeleton(np.zeros_like(frame), record['hands'], geometry) for frame, record in zip(targets, selected)]
    overlays = [draw_skeleton(frame, record['hands'], geometry) for frame, record in zip(targets, selected)]
    output_width, output_height = geometry['canvas_width'], geometry['canvas_height']
    top, bottom = common_crop([targets, skeletons, overlays], output_height)
    comparisons = [vertical([target, overlay, skeleton], ['Input video', 'Skeleton with hands', 'Skeleton only'], top, bottom)
                   for target, overlay, skeleton in zip(targets, overlays, skeletons)]
    write_json(folder/'status.json', dict(status='rendering', segment=job['segment']))
    formats = {}
    for name, frames in [('target.mp4', targets), ('skeleton_only.mp4', skeletons),
                         ('skeleton_with_hand.mp4', overlays), ('comparison.mp4', comparisons)]:
        formats[name] = encode(folder/name, frames, skeleton=name=='skeleton_only.mp4')
    # Check all skeleton frames for temporal codec residue away from drawn joints.
    decoded = read_window(folder/'skeleton_only.mp4', 0, count)
    for index, (original, encoded) in enumerate(zip(skeletons, decoded)):
        support = cv2.dilate(np.uint8(original.any(axis=2)), np.ones((17, 17), np.uint8)).astype(bool)
        if ((encoded.max(axis=2) > 24) & ~support).any():raise AssertionError(f'Unexpected non-skeleton content at frame {index}')
    cv2.imwrite(str(folder/'preview.jpg'), comparisons[count//2])
    write_json(folder/'landmarks.json', cache)
    write_json(folder/'extraction.json', dict(status='complete', issues=issues,
        automatic_quality_status='needs_review' if issues else 'no_automatic_flags',
        mean_visible_joints_per_frame=float(np.mean([sum(sum(hand['visible']) for hand in frame['hands']) for frame in selected])),
        direct_detector_usage=extraction['direct_detector_usage'], second_detector_model_sha256=extraction['second_detector_model_sha256'],
        skeleton_pixels_validated=True, seconds=time.monotonic()-started))
    row = dict(segment=job['segment'], source=job['source_name'], source_sha256=job['source_sha256'],
        start_frame=job['start_frame'], end_frame=job['end_frame'], frames=count, fps=30,
        target_video=f'samples/{job["segment"]}/target.mp4', skeleton_video=f'samples/{job["segment"]}/skeleton_only.mp4',
        overlay_video=f'samples/{job["segment"]}/skeleton_with_hand.mp4', comparison_video=f'samples/{job["segment"]}/comparison.mp4',
        landmark_file=f'samples/{job["segment"]}/landmarks.json', extraction_signature=signature,
        automatic_quality_status='needs_review' if issues else 'no_automatic_flags',
        output_size=dict(width=output_width, height=output_height), roi=config.get('roi'),
        crop=dict(x=0, y=top, width=output_width, height=bottom-top, shared_across_panels=True, fixed_across_frames=True),
        formats=formats)
    if sha256(job['source']) != job['source_sha256']:raise AssertionError('Source video changed during extraction')
    write_json(folder/'sample.json', row); write_json(folder/'status.json', dict(status='complete', segment=job['segment']))
    print(f'{job["segment"]}: complete ({time.monotonic()-started:.1f}s)', flush=True)
    return row


def extract_videos(input_path, output, *, models, clip_frames=81, stride=None, width=None, height=None,
                   roi=None, workers=1, threads=2, max_segments=None):
    if clip_frames < 9:raise ValueError('Use at least 9 frames per clip')
    if min(workers, threads) < 1 or (stride is not None and stride < 1):raise ValueError('Workers, threads and stride must be positive')
    if (width is None) != (height is None):raise ValueError('Specify both width and height, or neither')
    if width is not None and min(width, height) < 16:raise ValueError('Output dimensions must be at least 16')
    if max_segments is not None and max_segments < 1:raise ValueError('max_segments must be positive')
    directory = verify_models(models); output = Path(output).resolve()
    config = dict(models=str(directory), clip_frames=clip_frames, stride=stride or clip_frames,
                  width=width, height=height, roi=roi, threads=threads)
    if (output/'settings.json').exists() and json.loads((output/'settings.json').read_text()) != config:
        raise ValueError(f'Output belongs to another configuration; use a new output directory: {output}')
    jobs = plan(input_path, output, config, max_segments=max_segments)
    output.mkdir(parents=True, exist_ok=True); write_json(output/'settings.json', config)
    rows = []; errors = []
    def collect(job, operation):
        try:rows.append(operation())
        except Exception as error:
            record = dict(segment=job['segment'], error=str(error), traceback=traceback.format_exc())
            errors.append(record); write_json(output/'samples'/job['segment']/'status.json', dict(record, status='failed'))
            print(f'{job["segment"]}: FAILED: {error}', flush=True)
        rows.sort(key=lambda row: row['segment']); write_rows(output/'manifest.jsonl', rows)
        write_json(output/'extraction_summary.json', dict(status='running', planned=len(jobs), completed=len(rows), errors=errors))
    if workers == 1:
        for job in jobs:collect(job, lambda job=job: process(job))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as executor:
            futures = {executor.submit(process, job): job for job in jobs}
            for future in as_completed(futures):collect(futures[future], future.result)
    write_json(output/'extraction_summary.json', dict(status='failed' if errors else 'complete',
        planned=len(jobs), completed=len(rows), errors=errors, train_test_split=None))
    if errors:raise RuntimeError(f'{len(errors)} extraction jobs failed; see {output}/extraction_summary.json')
    return rows


def filter_collection(output, policy_path=None):
    output = Path(output).resolve(); policy = dict(POLICY); excluded = {'00011092'}
    if policy_path:
        values = json.loads(Path(policy_path).read_text()); excluded = set(values.pop('exclude_source_ids', ['00011092']))
        unknown = set(values)-set(policy)
        if unknown:raise ValueError(f'Unknown motion-policy keys: {sorted(unknown)}')
        policy.update(values)
    if policy['fps'] != 30:raise ValueError('Motion policy expects the normalized 30-fps videos')
    rows = read_rows(output/'manifest.jsonl')
    if not rows:raise ValueError(f'No extracted samples in {output}')
    filtered = []
    for row in rows:
        cache = json.loads((output/row['landmark_file']).read_text())
        frames = read_window(output/row['target_video'], 0, row['frames'])
        negative = row['segment'] in excluded or Path(row['source']).stem in excluded
        result = assess(cache, frames, policy=policy, excluded=negative)
        evidence = output/'samples'/row['segment']/'motion.json'; write_json(evidence, result)
        filtered.append(dict(row, motion_filter_decision=result['decision'], eligible=result['eligible'],
            motion_evidence=str(evidence.relative_to(output)), rapid_reversal_hand_frames=result['rapid_reversal_hand_frames'],
            flow_confirmed_hand_frames=result['flow_confirmed_hand_frames']))
    for group in ['review_motion', 'passes_motion_filter', 'exclude_jitter']:
        write_rows(output/f'{group}.jsonl', [row for row in filtered if row['motion_filter_decision'] == group])
    write_rows(output/'usable.jsonl', [row for row in filtered if row['eligible']])
    write_rows(output/'filtered.jsonl', filtered)
    fields = ['segment', 'source', 'motion_filter_decision', 'eligible', 'rapid_reversal_hand_frames', 'flow_confirmed_hand_frames']
    with (output/'scores.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore'); writer.writeheader(); writer.writerows(filtered)
    counts = Counter(row['motion_filter_decision'] for row in filtered)
    summary = dict(status='complete', samples=len(rows), groups=dict(counts), usable=sum(row['eligible'] for row in filtered),
        accepted_groups=['review_motion', 'passes_motion_filter'], excluded_group='exclude_jitter',
        excluded_source_ids=sorted(excluded), policy=policy, source_clips_preserved=True, train_test_split=None)
    write_json(output/'summary.json', summary); gallery(output, filtered, summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def gallery(output, rows, summary):
    cards = []
    for row in rows:
        group = row['motion_filter_decision']; prefix = f'samples/{row["segment"]}'
        cards.append(f'<article data-group="{group}"><h2>{html.escape(row["segment"])}</h2><p>{group}</p>'
            f'<video controls loop preload="none" poster="{html.escape(prefix)}/preview.jpg" src="{html.escape(row["comparison_video"])}"></video>'
            f'<p><a href="{html.escape(row["skeleton_video"])}">Skeleton only</a> · '
            f'<a href="{html.escape(row["overlay_video"])}">With hands</a> · <a href="{html.escape(row["motion_evidence"])}">Motion evidence</a></p></article>')
    (output/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Hand skeleton review</title><style>body{font:16px system-ui;max-width:900px;margin:24px auto;padding:0 16px;background:#141414;color:#eee}'
        'video{width:100%}a{color:#8fcaff}article{margin:32px 0}</style><h1>Hand skeleton review</h1>'
        f'<p>{summary["samples"]} clips; {summary["usable"]} usable. Input / overlay / skeleton stack vertically.</p>'
        '<label>Group <select id="group"><option value="all">All</option><option>review_motion</option><option>passes_motion_filter</option><option>exclude_jitter</option></select></label>'
        + ''.join(cards) + '<script>document.getElementById("group").onchange=e=>document.querySelectorAll("article").forEach(a=>a.hidden=e.target.value!=="all"&&a.dataset.group!==e.target.value)</script></html>')
