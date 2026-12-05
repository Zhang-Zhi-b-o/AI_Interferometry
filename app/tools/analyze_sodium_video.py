"""Replay files through the exact live modulation/sequence code; no hardware I/O.

python -m app.tools.analyze_sodium_video VIDEO --roi X Y WIDTH HEIGHT --out DIRECTORY
"""
import argparse
import csv
import json
from pathlib import Path

import cv2

from app.engine.vision.sodium_visibility import BlurSequence, SodiumVisibility


def analyze(path, roi, out, *, threshold=SodiumVisibility.default_threshold, stable_seconds=.8, step=3, orientation='vertical'):
    if step < 1:
        raise ValueError('step must be positive')
    detector = SodiumVisibility(threshold, orientation)
    sequence = BlurSequence(stable_seconds)
    cap = cv2.VideoCapture(str(path))
    fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or fps <= 0 or count < 1:
        raise ValueError(f'Cannot open video: {path}')
    out.mkdir(parents=True, exist_ok=True)
    events, rows, ready_at = [], [], None
    try:
        for index in range(count):
            if index % step:
                if not cap.grab():
                    raise RuntimeError(f'Decode failed: frame {index}')
                continue
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f'Decode failed: frame {index}')
            # PTS is used for file replay; no wall clock or fake fresh frames.
            at = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if rows and at <= rows[-1]['seconds']:
                raise ValueError('Non-monotonic video timestamps')
            result = detector.detect(frame, roi=roi, at=at)
            event = sequence.observe(result['observed'] if result['valid'] else 'unknown', at)
            if ready_at is None and result['carrier_period_px'] is not None:
                ready_at = at
            rows.append(dict(frame=index, seconds=at, valid=result['valid'],
                             observed=result['observed'], modulation=result['modulation'],
                             used_bands=result['used_bands']))
            if event:
                events.append(dict(number=event, seconds=at, frame=index, modulation=result['modulation']))
        summary = dict(source=str(path.resolve()), algorithm=detector.algorithm, roi_xywh=roi,
                       threshold=threshold, stable_seconds=stable_seconds, orientation=orientation,
                       fps=fps, step_frames=step, samples=len(rows), reference_ready_s=ready_at,
                       valid_samples=sum(r['valid'] for r in rows), events=events,
                       limitations='Causal low-modulation events; not unique valley minima or physical accuracy. No motor or reading I/O.')
        with (out/(path.stem+'_curve.csv')).open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (out/(path.stem+'_events.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        return summary
    finally:
        cap.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--roi', type=int, nargs=4, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=SodiumVisibility.default_threshold)
    parser.add_argument('--stable-seconds', type=float, default=.8)
    parser.add_argument('--orientation', choices=['vertical', 'horizontal'], default='vertical')
    parser.add_argument('--step', type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(analyze(args.video, args.roi, args.out, threshold=args.threshold,
                             stable_seconds=args.stable_seconds, step=args.step,
                             orientation=args.orientation), ensure_ascii=False, indent=2))
