"""Sample visualization helpers."""

import PIL
import numpy as np
import torch
import torch.utils.data
import torchvision
from typing import List, Dict

torchvision.disable_beta_transforms_warning()

__all__ = ["show_sample", "save_samples"]


def save_samples(
    samples: torch.Tensor,
    targets: List[Dict],
    output_dir: str,
    split: str,
    normalized: bool,
    box_fmt: str,
):
    """Save preview images; for packed multi-view input preview view0 only."""
    from torchvision.transforms.functional import to_pil_image
    from torchvision.ops import box_convert
    from pathlib import Path
    from PIL import ImageDraw, ImageFont
    import os

    os.makedirs(Path(output_dir) / Path(f"{split}_samples"), exist_ok=True)
    box_colors = [
        "red", "blue", "green", "orange", "purple", "cyan", "magenta",
        "yellow", "lime", "pink", "teal", "lavender", "brown", "beige",
        "maroon", "navy", "olive", "coral", "turquoise", "gold",
    ]
    font = ImageFont.load_default()
    font.size = 32

    for sample, target in zip(samples, targets):
        sample_visualization = sample.clone().cpu()
        # PIL supports at most four channels.  A 12-channel CHIP sample is
        # [view0 RGB, view1 RGB, view2 RGB, view3 RGB]; visualization must not
        # alter training, so only this detached preview selects view0.
        if sample_visualization.ndim == 3 and sample_visualization.shape[0] > 4:
            sample_visualization = sample_visualization[:3]
        target_boxes = target["boxes"].clone().cpu()
        target_labels = target["labels"].clone().cpu()
        target_image_id = target["image_id"].item()
        target_image_path_stem = Path(target["image_path"]).stem

        sample_visualization = to_pil_image(sample_visualization)
        width, height = sample_visualization.size
        if normalized:
            target_boxes[:, 0] *= width
            target_boxes[:, 2] *= width
            target_boxes[:, 1] *= height
            target_boxes[:, 3] *= height
        target_boxes = box_convert(target_boxes, in_fmt=box_fmt, out_fmt="xyxy")
        target_boxes[:, 0::2] = torch.clamp(target_boxes[:, 0::2], 0, width)
        target_boxes[:, 1::2] = torch.clamp(target_boxes[:, 1::2], 0, height)
        target_boxes = target_boxes.numpy().astype(np.int32)
        target_labels = target_labels.numpy().astype(np.int32)

        draw = ImageDraw.Draw(sample_visualization)
        for box, label in zip(target_boxes, target_labels):
            x1, y1, x2, y2 = box
            color = box_colors[int(label) % len(box_colors)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label_text = f"{label}"
            text_width, text_height = draw.textbbox((0, 0), label_text, font=font)[2:4]
            padding = 2
            draw.rectangle(
                [x1, y1 - text_height - padding * 2, x1 + text_width + padding * 2, y1],
                fill=color,
            )
            draw.text(
                (x1 + padding, y1 - text_height - padding),
                label_text,
                fill="white",
                font=font,
            )

        save_path = (
            Path(output_dir)
            / f"{split}_samples"
            / f"{target_image_id}_{target_image_path_stem}.webp"
        )
        sample_visualization.save(save_path)


def show_sample(sample):
    """Display one COCO dataset/dataloader sample."""
    import matplotlib.pyplot as plt
    from torchvision.transforms.v2 import functional as F
    from torchvision.utils import draw_bounding_boxes

    image, target = sample
    if isinstance(image, PIL.Image.Image):
        image = F.to_image_tensor(image)
    if image.ndim == 3 and image.shape[0] > 4:
        image = image[:3]
    image = F.convert_dtype(image, torch.uint8)
    annotated_image = draw_bounding_boxes(image, target["boxes"], colors="yellow", width=3)
    fig, ax = plt.subplots()
    ax.imshow(annotated_image.permute(1, 2, 0).numpy())
    ax.set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])
    fig.tight_layout()
    fig.show()
    plt.show()
