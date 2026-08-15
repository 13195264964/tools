import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description='Class distribution stats -> class weights')
    parser.add_argument('--label-dir', default='data/train/labels')
    parser.add_argument('--out', default='data/analysis/class_weights.json')
    parser.add_argument('--num-classes', type=int, default=9)
    parser.add_argument('--ignore-class', type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()

    label_dir = Path(args.label_dir)
    files = sorted(label_dir.glob('*.png'))
    if not files:
        raise SystemExit(f'no label files found in {label_dir}')

    pixel_counts = Counter()
    for p in files:
        label = np.array(Image.open(p))
        unique, counts = np.unique(label, return_counts=True)
        for cls, cnt in zip(unique, counts):
            pixel_counts[int(cls)] += cnt

    total = sum(pixel_counts.values())
    class_weights = {}
    for cls in range(args.num_classes):
        cnt = pixel_counts.get(cls, 1)
        class_weights[str(cls)] = round(total / (args.num_classes * cnt), 4)
    class_weights[str(args.ignore_class)] = 0.0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump(class_weights, f, indent=2)

    print(f'total pixels: {total}')
    for cls in range(args.num_classes):
        print(f'  class {cls}: {pixel_counts.get(cls, 0):>12} px, weight {class_weights[str(cls)]}')
    print(f'saved -> {out}')


if __name__ == '__main__':
    main()
