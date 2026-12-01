# Multi-Illumination Feature Fusion for Small Defect Detection in Chip Surface Inspection

Chip surfaces are reflective and have complex textures. Defects such as scratches, chipped corners, discoloration, and particles appear differently under different illumination conditions, making it difficult for a single lighting setup to highlight all defects. This work captures registered images of the same chip under four illumination conditions and uses their complementary information for defect detection.

We use D-FINE as the detection framework. A shared backbone extracts features from the four views; spatial gating learns illumination weights at different locations on the P3–P5 multiscale features; and bounded residual fusion incorporates cross-illumination information into the base fused features. The model produces one set of chip-level defect detections.

This repository provides inference and chip-level multilabel evaluation code for the final model, model weights, and an example set of four illumination images of one chip.

## Project structure

```text
project root/
├── README.md                         Project description and usage instructions
├── README_zh.md                      Chinese usage instructions
├── README_en.md                      This English documentation
├── LICENSE                           Upstream D-FINE Apache-2.0 license
├── requirements.txt                  Python dependencies
├── .gitattributes                    Git LFS tracking rule for model weights
├── .gitignore                        Rules for datasets, outputs, and caches
├── infer.py                          Four-illumination inference entry point
├── train.py                          D-FINE training and detection evaluation
│
├── configs/dfine/custom/
│   └── proposed.yml                  Standalone final-model configuration
│
├── src/
│   ├── core/                         Configuration loading and module registration
│   ├── data/
│   │   ├── dataset/                  Four-view and COCO datasets
│   │   │   └── chip_multiview_dataset.py
│   │   └── transforms/               Image and annotation transforms
│   ├── nn/backbone/
│   │   ├── hgnetv2.py                HGNetv2 backbone
│   │   └── multiview_hgnetv2.py      Shared four-view backbone and spatial gating
│   ├── zoo/dfine/
│   │   ├── dfine_multiview.py        Multi-view detector wrapper
│   │   ├── hybrid_encoder.py         Multi-scale feature encoder
│   │   ├── dfine_decoder.py          D-FINE detection decoder
│   │   ├── dfine_criterion.py        Detection losses
│   │   └── postprocessor.py          Detection postprocessing
│   ├── solver/                       Training and validation workflows
│   ├── optim/                        Optimizers and learning-rate components
│   └── misc/                         Distributed, logging, and box utilities
│
├── tools/
│   ├── eval_chip_multilabel.py        Chip-level multilabel evaluation
│   ├── paired_inference.py            Paired four-view batch inference
│   ├── prepare_chip_multiview.py      Four-view annotation merging
│   └── visualize_four_views.py        Four-illumination prediction visualization
│
├── examples/chip_0369/
│   ├── L0.bmp ~ L3.bmp               Four illumination images for chip 369
│   ├── predictions.json              Example boxes and category scores
│   └── prediction_preview.jpg        Four-view prediction preview
├── docs/example_multiview.json       Synthetic annotation-format example
├── tests/smoke_example.py            Example inference and visualization check
└── weights/
    ├── proposed_best.pth             Final spatially gated model weights
    └── README.md                     Weight provenance and hashes
```

## Environment setup

The verified environment is Linux, Python 3.10.16, PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128, and an NVIDIA GPU. Create an environment, install matching builds of PyTorch and torchvision, and then run:

```bash
pip install -r requirements.txt
```

Dependency installation in a clean environment has not yet been verified. Run the following commands from the project root. For CPU inference, replace `--device cuda` with `--device cpu`.

## Inference on example chip

The four inputs must be spatially aligned images of the same chip with matching dimensions, supplied in L0, L1, L2, L3 order:

```bash
python infer.py --checkpoint weights/proposed_best.pth \
  --views examples/chip_0369/L0.bmp examples/chip_0369/L1.bmp \
          examples/chip_0369/L2.bmp examples/chip_0369/L3.bmp \
  --device cuda --output output_369.json

python tools/visualize_four_views.py \
  --views examples/chip_0369/L0.bmp examples/chip_0369/L1.bmp \
          examples/chip_0369/L2.bmp examples/chip_0369/L3.bmp \
  --predictions output_369.json --output output_369.jpg
```

Inference outputs `xyxy` boxes in original-image pixel coordinates, prediction scores, and category IDs. The categories are: 0 scratch/abrasion, 1 chipped corner/notch, 2 discoloration, and 3 particle/foreign object.

## Chip-level multilabel classification evaluation

This evaluation requires a complete four-view validation dataset and merged chip-level COCO annotations. The default directory layout is:

```text
datasets/
├── chip_view0/images/val/
├── chip_view1/images/val/
├── chip_view2/images/val/
├── chip_view3/images/val/
└── chip_multiview/instances_val_multiview.json
```

Each COCO image record should include `id`, `file_name`, `view_file_names` (four filenames for L0–L3), `width`, `height`, and `chip_group_id`. Annotations contain one merged set of defect boxes per chip, using category IDs 0–3. `docs/example_multiview.json` is a fictional example of the format. If the dataset is stored elsewhere, update the validation paths in `configs/dfine/custom/proposed.yml`.

```bash
python tools/eval_chip_multilabel.py \
  --checkpoint weights/proposed_best.pth
```

The default classification confidence threshold is `0.55`. A chip is considered to have a defect of a given category when at least one predicted box of that category reaches the threshold. Results and prediction caches are written to `output/`.

## Model weights

The weights are approximately 125 MiB, exceeding GitHub's standard 100 MiB limit for a single file. A Git LFS rule is included in the repository.
