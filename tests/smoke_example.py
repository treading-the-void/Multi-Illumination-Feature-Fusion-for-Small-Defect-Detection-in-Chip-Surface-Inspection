#!/usr/bin/env python3
"""Verify that the published checkpoint and chip-369 images work together."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
views = [str(root/'examples'/'chip_0369'/f'L{i}.bmp') for i in range(4)]
weight = root/'weights'/'proposed_best.pth'
with tempfile.TemporaryDirectory(prefix='chip_example_') as folder:
    result = Path(folder)/'predictions.json'
    preview = Path(folder)/'preview.jpg'
    subprocess.run([sys.executable,'infer.py','--checkpoint',str(weight),'--views',*views,'--output',str(result)],cwd=root,check=True)
    data = json.loads(result.read_text(encoding='utf-8'))
    assert len(data['image_size_wh']) == 2 and isinstance(data['boxes_xyxy'],list)
    subprocess.run([sys.executable,'tools/visualize_four_views.py','--views',*views,'--predictions',str(result),'--output',str(preview)],cwd=root,check=True)
    assert preview.stat().st_size > 0
print('OK: checkpoint, four-view prediction and visualization')
