import argparse
import zipfile
from pathlib import Path

import numpy as np
from mmseg.apis import inference_model, init_model
from PIL import Image
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description='Batch inference and zip for submission')
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--test-dir', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    return parser.parse_args()


def main():
    args = parse_args()
    model = init_model(args.config, args.checkpoint, device=args.device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in tqdm(sorted(Path(args.test_dir).glob('*.png')), desc='Inference'):
        result = inference_model(model, str(img_path))
        pred = result.pred_sem_seg.data.cpu().numpy().squeeze().astype(np.uint8)
        Image.fromarray(pred).save(out_dir / img_path.name)

    zip_path = out_dir.parent / f'{out_dir.name}.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_STORED) as zf:
        for p in sorted(out_dir.glob('*.png')):
            zf.write(p, p.name)
    print(f'Done -> {zip_path}')


if __name__ == '__main__':
    main()
