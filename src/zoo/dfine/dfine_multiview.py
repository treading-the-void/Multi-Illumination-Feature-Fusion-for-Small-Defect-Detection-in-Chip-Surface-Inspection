"""D-FINE wrapper with an explicit fusion-only validation stage."""

import torch
import torch.nn as nn

from ...core import register
from .dfine import DFINE

__all__ = ["DFINEMultiView"]


@register()
class DFINEMultiView(DFINE):
    def __init__(
        self,
        backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        train_fusion_only: bool = True,
        freeze_frozen_norm_stats: bool = False,
        train_iou_quality_only: bool = False,
        train_chip_presence_only: bool = False,
        train_qclr_only: bool = False,
        train_qclr_decoder: bool = False,
        train_token_mixer_only: bool = False,
        train_deformable_encoder_only: bool = False,
        train_boundary_refinement_only: bool = False,
        train_boundary_distribution_joint: bool = False,
        train_teacher_gate_only: bool = False,
        train_semantic_residual_gate_only: bool = False,
    ):
        super().__init__(backbone=backbone, encoder=encoder, decoder=decoder)
        self.train_fusion_only = train_fusion_only
        self.freeze_frozen_norm_stats = freeze_frozen_norm_stats
        self.train_iou_quality_only = bool(train_iou_quality_only)
        self.train_chip_presence_only = bool(train_chip_presence_only)
        self.train_qclr_only = bool(train_qclr_only)
        self.train_qclr_decoder = bool(train_qclr_decoder)
        self.train_token_mixer_only = bool(train_token_mixer_only)
        self.train_deformable_encoder_only = bool(train_deformable_encoder_only)
        self.train_boundary_refinement_only = bool(train_boundary_refinement_only)
        self.train_boundary_distribution_joint = bool(train_boundary_distribution_joint)
        self.train_teacher_gate_only = bool(train_teacher_gate_only)
        self.train_semantic_residual_gate_only = bool(train_semantic_residual_gate_only)
        active_special_modes = sum(
            [
                self.train_iou_quality_only,
                self.train_chip_presence_only,
                self.train_qclr_only,
                self.train_qclr_decoder,
                self.train_token_mixer_only,
                self.train_deformable_encoder_only,
                self.train_boundary_refinement_only,
                self.train_boundary_distribution_joint,
                self.train_teacher_gate_only,
                self.train_semantic_residual_gate_only,
            ]
        )
        if active_special_modes > 1:
            raise ValueError("only one specialized training mode may be enabled")
        if self.train_chip_presence_only:
            chip_head = getattr(self.decoder, "chip_presence_head", None)
            if chip_head is None:
                raise ValueError("train_chip_presence_only requires decoder.chip_presence_head")
            for parameter in self.parameters():
                parameter.requires_grad_(False)
            for parameter in chip_head.parameters():
                parameter.requires_grad_(True)
        elif self.train_iou_quality_only:
            quality_head = getattr(self.decoder, "iou_quality_head", None)
            if quality_head is None:
                raise ValueError("train_iou_quality_only requires decoder.iou_quality_head")
            for parameter in self.parameters():
                parameter.requires_grad_(False)
            for parameter in quality_head.parameters():
                parameter.requires_grad_(True)
        elif self.train_qclr_only:
            qclr = getattr(self.decoder, "qclr", None)
            if qclr is None:
                raise ValueError("train_qclr_only requires decoder.qclr")
            for parameter in self.parameters():
                parameter.requires_grad_(False)
            for parameter in qclr.parameters():
                parameter.requires_grad_(True)
        elif self.train_qclr_decoder:
            qclr = getattr(self.decoder, "qclr", None)
            if qclr is None:
                raise ValueError("train_qclr_decoder requires decoder.qclr")
            for parameter in self.parameters():
                parameter.requires_grad_(False)
            for parameter in self.decoder.parameters():
                # Decoder also registers integer lookup/state tensors in this
                # variant.  They can remain frozen; only floating/complex
                # tensors may participate in autograd.
                if parameter.is_floating_point() or parameter.is_complex():
                    parameter.requires_grad_(True)
        elif self.train_token_mixer_only:
            mixers = getattr(self.backbone, "cross_view_token_mixers", None)
            if mixers is None:
                raise ValueError(
                    "train_token_mixer_only requires backbone.cross_view_token_mixers"
                )
            for parameter in self.parameters():
                parameter.requires_grad_(False)
            for parameter in mixers.parameters():
                parameter.requires_grad_(True)
        elif self.train_deformable_encoder_only:
            encoders = getattr(self.backbone, "cross_view_deformable_encoders", None)
            if encoders is None:
                raise ValueError(
                    "train_deformable_encoder_only requires "
                    "backbone.cross_view_deformable_encoders"
                )
            for parameter in self.parameters():
                parameter.requires_grad_(False)
            for parameter in encoders.parameters():
                parameter.requires_grad_(True)
        elif self.train_boundary_refinement_only:
            refiner = getattr(self.decoder, "boundary_distribution_refinement", None)
            if refiner is None:
                raise ValueError(
                    "train_boundary_refinement_only requires "
                    "decoder.boundary_distribution_refinement"
                )
            for parameter in self.parameters():
                parameter.requires_grad_(False)
            for parameter in refiner.parameters():
                parameter.requires_grad_(True)
        elif self.train_boundary_distribution_joint:
            refiner = getattr(self.decoder, "boundary_distribution_refinement", None)
            fdr_decoder = getattr(self.decoder, "decoder", None)
            if refiner is None or fdr_decoder is None:
                raise ValueError(
                    "train_boundary_distribution_joint requires boundary refinement and FDR decoder"
                )
            for parameter in self.parameters():
                parameter.requires_grad_(False)
            for module in (
                refiner,
                self.decoder.dec_bbox_head,
                self.decoder.pre_bbox_head,
                fdr_decoder.lqe_layers,
            ):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        elif self.train_teacher_gate_only:
            gates = getattr(self.backbone, "spatial_view_gates", None)
            if gates is None:
                raise ValueError("train_teacher_gate_only requires spatial_view_gates")
            for parameter in self.parameters():
                parameter.requires_grad_(False)
            for gate in gates:
                for parameter in gate.parameters():
                    parameter.requires_grad_(True)
        elif self.train_semantic_residual_gate_only:
            gates = getattr(self.backbone, "spatial_view_gates", None)
            if gates is None:
                raise ValueError(
                    "train_semantic_residual_gate_only requires spatial_view_gates"
                )
            for parameter in self.parameters():
                parameter.requires_grad_(False)
            trainable = 0
            for gate in gates:
                for name, parameter in gate.named_parameters():
                    if name.startswith((
                        "semantic_projection.",
                        "disagreement_projection.",
                        "semantic_residual_gate_head.",
                    )):
                        parameter.requires_grad_(True)
                        trainable += parameter.numel()
            if not trainable:
                raise ValueError(
                    "semantic residual gate parameters were not created; set "
                    "spatial_gate_semantic_residual_gate=True"
                )
        elif train_fusion_only:
            for module in (self.encoder, self.decoder):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and (
            self.freeze_frozen_norm_stats
            or self.train_iou_quality_only
            or self.train_chip_presence_only
            or self.train_qclr_only
            or self.train_qclr_decoder
            or self.train_token_mixer_only
            or self.train_deformable_encoder_only
            or self.train_boundary_refinement_only
            or self.train_boundary_distribution_joint
            or self.train_teacher_gate_only
            or self.train_semantic_residual_gate_only
        ):
            # Keep only running-statistic norms frozen.  The decoder itself
            # remains in train mode so auxiliary and denoising outputs needed
            # by DFINECriterion are still produced.
            for root in (self.encoder, self.decoder):
                for module in root.modules():
                    if isinstance(module, nn.modules.batchnorm._BatchNorm):
                        module.eval()
        return self

    def forward(self, x: torch.Tensor, targets=None):
        fused_features = self.backbone(x)
        per_view_features = getattr(self.backbone, "_last_qclr_per_view_features", None)
        encoded_features = self.encoder(fused_features)
        outputs = self.decoder(encoded_features, targets, per_view_features=per_view_features)
        if self.training and self.train_teacher_gate_only:
            gates = getattr(self.backbone, "spatial_view_gates", None)
            weights = tuple(getattr(gate, "_last_weights", None) for gate in gates)
            if not weights or weights[0] is None:
                raise RuntimeError("spatial gate weights were not produced")
            outputs["spatial_gate_weights"] = weights
        return outputs

    # Do not force encoder/decoder into eval mode here.  Their parameters are
    # frozen, but D-FINE's decoder must remain in training mode so it emits
    # auxiliary and denoising outputs required by DFINECriterion.  The
    # MultiViewHGNetv2 wrapper independently keeps only the frozen backbones in
    # eval mode.
