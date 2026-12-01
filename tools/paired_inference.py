"""Batch inference for chip-level evaluation on ordered, paired views."""
import json
from pathlib import Path
import sys

import torch
from PIL import Image
from torchvision.transforms import functional as TF

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.core import YAMLConfig


@torch.inference_mode()
def infer(config_path, checkpoint_path, annotation, size, batch_size, device):
    data = json.loads(Path(annotation).read_text(encoding='utf-8'))
    images = sorted(data['images'], key=lambda x: x['id'])
    cfg = YAMLConfig(config_path)
    view_roots = [Path(x) for x in cfg.yaml_cfg['val_dataloader']['dataset']['view_img_folders']]
    if len(view_roots) != 4:
        raise ValueError('Expected exactly four view roots in L0–L3 order')
    model = cfg.model.to(device).eval()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state = checkpoint['ema']['module'] if isinstance(checkpoint.get('ema'), dict) and 'module' in checkpoint['ema'] else checkpoint.get('model', checkpoint)
    model.load_state_dict(state, strict=True)
    postprocessor = cfg.postprocessor.to(device)
    predictions = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start+batch_size]
        packed, sizes = [], []
        for info in batch:
            names = info['view_file_names']
            if len(names) != 4:
                raise ValueError(f"Expected four images for chip {info['id']}")
            tensors, image_sizes = [], []
            for root, name in zip(view_roots, names):
                with Image.open(root / name) as image:
                    image = image.convert('RGB')
                    image_sizes.append(image.size)
                    tensors.append(TF.pil_to_tensor(image).float().div_(255.0))
            if len(set(image_sizes)) != 1:
                raise ValueError(f"Mismatched view sizes for chip {info['id']}")
            sizes.append(image_sizes[0])
            packed.append(TF.resize(torch.cat(tensors), list(size), antialias=True))
        inputs = torch.stack(packed).to(device)
        orig_sizes = torch.tensor(sizes, dtype=torch.float32, device=device)
        if device.type == 'cuda':
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(inputs)
        else:
            outputs = model(inputs)
        for info, result in zip(batch, postprocessor(outputs, orig_sizes)):
            for box, score, label in zip(result['boxes'].cpu().tolist(), result['scores'].cpu().tolist(), result['labels'].cpu().tolist()):
                x1,y1,x2,y2 = box
                predictions.append({'image_id': int(info['id']), 'category_id': int(label),
                                    'bbox': [x1,y1,x2-x1,y2-y1], 'score': float(score)})
        print(f'  inferred {min(start+batch_size,len(images))}/{len(images)}', flush=True)
    return predictions
