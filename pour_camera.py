#!/usr/bin/env python3
"""Capture the three pouring cameras. Never imports or connects to robot arms."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import cams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--show', action='store_true', help='show snapshots; any key closes')
    args = parser.parse_args()
    available = [name for name, path in cams.PATHS.items() if Path(path).exists()]
    if not available:
        parser.exit(2, 'No camera devices are visible to this process. Run this command in the Jetson host terminal.\n')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    out = Path(__file__).parent / 'logs' / 'pour' / ('cameras_' + stamp)
    out.mkdir(parents=True)
    cameras = cams.Cams.start(available)
    record = {'motion': False, 'images': {}, 'missing': sorted(set(cams.PATHS) - set(available))}
    try:
        for name in available:
            image = cameras.fresh_full(name, settle_frames=3)
            path = out / (name + '.jpg')
            if not cv2.imwrite(str(path), image):
                raise RuntimeError(f'Cannot save {path}')
            record['images'][name] = dict(path=str(path), width=image.shape[1], height=image.shape[0],
                captured_unix=cameras.cams[name].t)
            print(path, flush=True)
            if args.show:
                cv2.imshow(name, image)
        if args.show:
            cv2.waitKey(0)
    finally:
        (out / 'capture.json').write_text(json.dumps(record, indent=2) + '\n')
        cameras.stop()
        if args.show:
            cv2.destroyAllWindows()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
