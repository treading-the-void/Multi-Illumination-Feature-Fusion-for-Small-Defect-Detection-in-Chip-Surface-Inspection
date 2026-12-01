#!/usr/bin/env python3
"""Detect defects from four registered RGB illumination images in L0-L3 order."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF
from src.core import YAMLConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--views', nargs=4, required=True, metavar=('L0','L1','L2','L3'))
    parser.add_argument('--checkpoint', required=True, help='Trusted model checkpoint')
    parser.add_argument('--config', default='configs/dfine/custom/proposed.yml')
    parser.add_argument('--threshold', type=float, default=0.55, help='Visualization/output filter only, not COCO AP')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', help='Optional JSON result; must not already exist')
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error('--threshold must be in [0, 1]')
    if args.output and Path(args.output).exists():
        raise FileExistsError(args.output)
    device = torch.device(args.device)
    cfg = YAMLConfig(args.config)
    model = cfg.model.to(device).eval()
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state = ckpt['ema']['module'] if isinstance(ckpt.get('ema'), dict) and 'module' in ckpt['ema'] else ckpt.get('model', ckpt)
    model.load_state_dict(state, strict=True)
    post = cfg.postprocessor.to(device)
    tensors, sizes = [], []
    for filename in args.views:
        with Image.open(filename) as image:
            image = image.convert('RGB')
            sizes.append(image.size)
            tensors.append(TF.pil_to_tensor(image).float().div_(255))
    if len(set(sizes)) != 1:
        raise ValueError(f'All four images must have equal sizes; got {sizes}')
    size = cfg.yaml_cfg.get('eval_spatial_size', [640, 640])
    packed = TF.resize(torch.cat(tensors), size, antialias=True).unsqueeze(0).to(device)
    original_sizes = torch.tensor([sizes[0]], dtype=torch.float32, device=device)
    with torch.inference_mode():
        prediction = post(model(packed), original_sizes)[0]
    boxes, scores, labels = (prediction[k].cpu().tolist() for k in ('boxes','scores','labels'))
    result = {'image_size_wh': list(sizes[0]), 'score_threshold': args.threshold,
              'boxes_xyxy': [{'box': box, 'score': score, 'category_id': label}
                             for box, score, label in zip(boxes, scores, labels) if score >= args.threshold]}
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text+'\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
