import argparse
import random
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description='Split val set from train set')
    parser.add_argument('--train-dir', default='data/train')
    parser.add_argument('--val-dir', default='data/val')
    parser.add_argument('--val-ratio', type=float, default=0.05)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    src_img = Path(args.train_dir) / 'images'
    src_lbl = Path(args.train_dir) / 'labels'
    dst_img = Path(args.val_dir) / 'images'
    dst_lbl = Path(args.val_dir) / 'labels'
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    imgs = sorted(src_img.glob('*.png'))
    val_imgs = random.sample(imgs, int(len(imgs) * args.val_ratio))

    for p in val_imgs:
        shutil.move(str(p), str(dst_img / p.name))
        lbl = src_lbl / p.name
        shutil.move(str(lbl), str(dst_lbl / p.name))

    print(f'moved {len(val_imgs)}/{len(imgs)} pairs to {args.val_dir}')


if __name__ == '__main__':
    main()
