"""Synchronized multi-illumination COCO dataset for CHIP detection."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torchvision.transforms.v2.functional as F
from PIL import Image as PILImage

from ...core import register
from .._misc import Image as TVImage
from .._misc import convert_to_tv_tensor
from .coco_dataset import CocoDetection

__all__ = ["ChipMultiViewDetection", "ChipMultiViewGlobalLocalDetection"]


@register()
class ChipMultiViewDetection(CocoDetection):
    """Return selected registered RGB images as one packed tensor.

    The accompanying COCO json contains one record per chip and an ordered
    ``view_file_names`` list.  Packing the views before torchvision-v2
    transforms guarantees that every geometric transform uses exactly the
    same random parameters for all illuminations.
    """

    def __init__(
        self,
        img_folder,
        ann_file,
        transforms,
        view_img_folders,
        view_indices=None,
        return_masks=False,
        remap_mscoco_category=False,
    ):
        super().__init__(
            img_folder=img_folder,
            ann_file=ann_file,
            transforms=transforms,
            return_masks=return_masks,
            remap_mscoco_category=remap_mscoco_category,
        )
        if len(view_img_folders) != 4:
            raise ValueError(f"Expected four view folders, got {view_img_folders}")
        self.view_img_folders = [Path(path) for path in view_img_folders]
        if view_indices is None:
            view_indices = (0, 1, 2, 3)
        self.view_indices = tuple(int(index) for index in view_indices)
        if not self.view_indices or len(set(self.view_indices)) != len(self.view_indices):
            raise ValueError(f"view_indices must be non-empty and unique, got {view_indices}")
        if any(index < 0 or index >= 4 for index in self.view_indices):
            raise ValueError(f"view_indices must be in [0, 3], got {view_indices}")

    def _load_target(self, idx, reference_image):
        image_id = self.ids[idx]
        info = self.coco.loadImgs(image_id)[0]
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        annotations = self.coco.loadAnns(ann_ids)
        image_path = os.path.join(self.img_folder, info["file_name"])
        target = {
            "image_id": image_id,
            "image_path": image_path,
            "annotations": annotations,
        }
        _, target = self.prepare(reference_image, target)
        # Optional per-GT teacher distributions are stored in a derived COCO
        # file.  This recipe has only synchronized flip/resize transforms, so
        # this order stays aligned with the transformed target boxes.
        valid_annotations = [
            annotation for annotation in annotations
            if not annotation.get("iscrowd", 0)
            and annotation["bbox"][2] > 0
            and annotation["bbox"][3] > 0
        ]
        if valid_annotations and "gate_teacher" in valid_annotations[0]:
            target["gate_teacher"] = torch.tensor(
                [annotation["gate_teacher"] for annotation in valid_annotations],
                dtype=torch.float32,
            )
            target["gate_teacher_strength"] = torch.tensor(
                [annotation.get("gate_teacher_strength", 0.0) for annotation in valid_annotations],
                dtype=torch.float32,
            )
        target["idx"] = torch.tensor([idx])
        if "boxes" in target:
            target["boxes"] = convert_to_tv_tensor(
                target["boxes"], key="boxes", spatial_size=reference_image.size[::-1]
            )
        if "masks" in target:
            target["masks"] = convert_to_tv_tensor(target["masks"], key="masks")
        return target

    def _open_views(self, idx):
        image_id = self.ids[idx]
        info = self.coco.loadImgs(image_id)[0]
        names = info.get("view_file_names")
        if not isinstance(names, list) or len(names) != 4:
            raise RuntimeError(
                f"image id {image_id} has invalid view_file_names: {names}"
            )
        images = []
        for view_idx in self.view_indices:
            folder, name = self.view_img_folders[view_idx], names[view_idx]
            path = folder / name
            if not path.is_file():
                raise FileNotFoundError(f"view{view_idx} image missing: {path}")
            images.append(PILImage.open(path).convert("RGB"))
        sizes = {image.size for image in images}
        if len(sizes) != 1:
            raise RuntimeError(f"image id {image_id} view sizes differ: {sizes}")
        return images

    def __getitem__(self, idx):
        images = self._open_views(idx)
        target = self._load_target(idx, images[0])
        # Float conversion happens before augmentation.  Resize and horizontal
        # flip support arbitrary channel counts and act once on the packed image.
        packed = torch.cat([F.pil_to_tensor(image) for image in images], dim=0)
        packed = TVImage(packed.float().div_(255.0))
        if self._transforms is not None:
            packed, target, _ = self._transforms(packed, target, self)
        return packed, target

    def load_item(self, idx):
        """Single RGB placeholder plus merged target for COCO API conversion."""
        images = self._open_views(idx)
        target = self._load_target(idx, images[0])
        return images[0], target


@register()
class ChipMultiViewGlobalLocalDetection(ChipMultiViewDetection):
    """Mixed full-chip and synchronized overlapping-tile training dataset.

    Each chip contributes one full-image sample and ``samples_per_image - 1``
    randomly selected local samples per epoch. A local window is rejected when
    it would retain only a partial defect, preventing a clipped large defect
    from being learned as a complete object or as unlabeled background.
    """

    def __init__(
        self,
        *args,
        samples_per_image=2,
        tile_fraction=0.55,
        minimum_box_retained=0.80,
        negligible_intersection=0.03,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if samples_per_image < 1:
            raise ValueError("samples_per_image must be >= 1")
        if not 0.5 < tile_fraction < 1.0:
            raise ValueError("tile_fraction must be in (0.5, 1.0)")
        self.samples_per_image = int(samples_per_image)
        self.tile_fraction = float(tile_fraction)
        self.minimum_box_retained = float(minimum_box_retained)
        self.negligible_intersection = float(negligible_intersection)

    def __len__(self):
        return len(self.ids) * self.samples_per_image

    @staticmethod
    def _intersection_fraction(boxes, left, top, width, height):
        right, bottom = left + width, top + height
        intersection_width = (
            torch.minimum(boxes[:, 2], boxes.new_tensor(float(right)))
            - torch.maximum(boxes[:, 0], boxes.new_tensor(float(left)))
        ).clamp_min(0)
        intersection_height = (
            torch.minimum(boxes[:, 3], boxes.new_tensor(float(bottom)))
            - torch.maximum(boxes[:, 1], boxes.new_tensor(float(top)))
        ).clamp_min(0)
        intersection = intersection_width * intersection_height
        area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).clamp_min(1)
        return intersection / area

    def _tile_windows(self, image_width, image_height):
        tile_width = min(image_width, max(1, round(image_width * self.tile_fraction)))
        tile_height = min(image_height, max(1, round(image_height * self.tile_fraction)))
        return [
            (0, 0, tile_width, tile_height),
            (image_width - tile_width, 0, tile_width, tile_height),
            (0, image_height - tile_height, tile_width, tile_height),
            (image_width - tile_width, image_height - tile_height, tile_width, tile_height),
        ]

    def _choose_safe_tile(self, boxes, image_width, image_height):
        safe = []
        for window in self._tile_windows(image_width, image_height):
            retained = self._intersection_fraction(boxes, *window)
            partial = (retained > self.negligible_intersection) & (
                retained < self.minimum_box_retained
            )
            if not partial.any():
                safe.append(window)
        if not safe:
            return None
        return safe[int(torch.randint(len(safe), (1,)).item())]

    def _crop_target(self, target, window):
        left, top, width, height = window
        boxes = torch.as_tensor(target["boxes"]).clone()
        retained = self._intersection_fraction(boxes, *window)
        keep = retained >= self.minimum_box_retained
        boxes = boxes[keep]
        boxes[:, 0::2] = boxes[:, 0::2].sub(float(left)).clamp(0, width)
        boxes[:, 1::2] = boxes[:, 1::2].sub(float(top)).clamp(0, height)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes = boxes[valid]
        keep_indices = torch.where(keep)[0][valid]
        target["boxes"] = convert_to_tv_tensor(
            boxes, key="boxes", spatial_size=(height, width)
        )
        target["labels"] = target["labels"][keep_indices]
        target["area"] = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        target["iscrowd"] = target["iscrowd"][keep_indices]
        target["orig_size"] = torch.as_tensor([width, height])
        target["tile_origin"] = torch.as_tensor([left, top])
        return target

    def __getitem__(self, idx):
        base_idx = idx // self.samples_per_image
        sample_slot = idx % self.samples_per_image
        images = self._open_views(base_idx)
        target = self._load_target(base_idx, images[0])
        packed = torch.cat([F.pil_to_tensor(image) for image in images], dim=0)
        packed = TVImage(packed.float().div_(255.0))

        if sample_slot > 0:
            image_width, image_height = images[0].size
            window = self._choose_safe_tile(
                torch.as_tensor(target["boxes"]), image_width, image_height
            )
            if window is not None:
                left, top, width, height = window
                packed = TVImage(packed[:, top : top + height, left : left + width])
                target = self._crop_target(target, window)

        if self._transforms is not None:
            packed, target, _ = self._transforms(packed, target, self)
        return packed, target
