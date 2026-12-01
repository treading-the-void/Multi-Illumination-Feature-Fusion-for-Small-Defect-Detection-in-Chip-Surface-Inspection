"""
Copyright (c) 2024 The D-FINE Authors. All Rights Reserved.
"""

import copy
from typing import Tuple

from calflops import calculate_flops


def stats(
    cfg,
    input_shape: Tuple = (1, 3, 640, 640),
) -> Tuple[int, dict]:
    # Standard detectors take RGB.  Multi-view backbones expose their packed
    # input width explicitly so profiling exercises the same path as training.
    input_channels = getattr(cfg.model.backbone, "input_channels", 3)
    spatial_size = cfg.yaml_cfg.get("eval_spatial_size")
    if isinstance(spatial_size, (list, tuple)) and len(spatial_size) == 2:
        height, width = map(int, spatial_size)
    else:
        base_size = int(cfg.train_dataloader.collate_fn.base_size)
        height = width = base_size
    input_shape = (1, input_channels, height, width)

    model_for_info = copy.deepcopy(cfg.model).deploy()

    flops, macs, _ = calculate_flops(
        model=model_for_info,
        input_shape=input_shape,
        output_as_string=True,
        output_precision=4,
        print_detailed=False,
    )
    params = sum(p.numel() for p in model_for_info.parameters())
    del model_for_info

    return params, {"Model FLOPs:%s   MACs:%s   Params:%s" % (flops, macs, params)}
