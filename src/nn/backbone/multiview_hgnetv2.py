"""P2-P5/P3-P5 feature fusion for four separately trained HGNetv2 backbones."""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from .hgnetv2 import HGNetv2

__all__ = ["MultiViewHGNetv2"]


class ConcatConvFusion(nn.Module):
    """Concatenate four views and project 4C -> C with a 1x1 convolution."""

    def __init__(self, channels: int, num_views: int = 4):
        super().__init__()
        self.num_views = num_views
        self.proj = nn.Conv2d(channels * num_views, channels, 1, bias=True)
        # Exact arithmetic-mean initialization is a much safer starting point
        # than a random projection for short fusion experiments.
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.zero_()
            for channel in range(channels):
                for view in range(num_views):
                    self.proj.weight[channel, view * channels + channel, 0, 0] = (
                        1.0 / num_views
                    )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, views, channels, height, width = features.shape
        return self.proj(features.reshape(batch, views * channels, height, width))


class ChannelAttentionFusion(nn.Module):
    """Per-sample, per-channel soft selection among four illuminations."""

    def __init__(self, channels: int, num_views: int = 4, reduction: int = 16):
        super().__init__()
        self.num_views = num_views
        hidden = max(channels // reduction, 16)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels * num_views, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels * num_views, 1, bias=True),
        )
        # Zero logits => softmax gives exactly 0.25 for every view/channel.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, views, channels, _, _ = features.shape
        descriptor = self.pool(features.reshape(batch, views * channels, *features.shape[-2:]))
        logits = self.mlp(descriptor).reshape(batch, views, channels, 1, 1)
        weights = torch.softmax(logits, dim=1)
        return (features * weights).sum(dim=1)


class IlluminationDifferenceAdapter(nn.Module):
    """Encode registered, signed inter-illumination RGB differences at stride 8."""

    def __init__(self, out_channels: int, num_views: int = 4, hidden_channels: int = 64):
        super().__init__()
        if hidden_channels % 8:
            raise ValueError("difference hidden_channels must be divisible by 8")
        input_channels = num_views * 3 + 3
        stem_channels = hidden_channels // 2
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, stem_channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, stem_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                stem_channels,
                stem_channels,
                3,
                stride=2,
                padding=1,
                groups=stem_channels,
                bias=False,
            ),
            nn.Conv2d(stem_channels, hidden_channels, 1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                stride=2,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.Conv2d(hidden_channels, out_channels, 1, bias=True),
        )
        # An exact zero residual makes a converted baseline checkpoint produce
        # identical predictions before fine-tuning.
        nn.init.zeros_(self.stem[-1].weight)
        nn.init.zeros_(self.stem[-1].bias)

    def forward(self, packed_views: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = packed_views.shape
        views = packed_views.reshape(batch, -1, 3, height, width)
        mean = views.mean(dim=1, keepdim=True)
        signed_residuals = (views - mean).reshape(batch, channels, height, width)
        dynamic_range = views.amax(dim=1) - views.amin(dim=1)
        return self.stem(torch.cat([signed_residuals, dynamic_range], dim=1))


class PhotometricDifferencePyramid(nn.Module):
    """P3-P5 pyramid built only from registered illumination changes.

    The input contains signed and contrast-normalized deviations from the
    four-view mean, together with per-pixel range and standard deviation.
    Absolute RGB appearance is deliberately excluded from this stream.
    """

    def __init__(
        self,
        out_channels,
        num_views: int = 4,
        hidden_channels: int = 96,
    ):
        super().__init__()
        if hidden_channels % 8:
            raise ValueError("photometric hidden_channels must be divisible by 8")
        self.num_views = num_views
        input_channels = num_views * 3 * 2 + 6
        c1 = hidden_channels // 2
        c2 = hidden_channels
        c3 = hidden_channels
        c4 = hidden_channels * 2
        c5 = hidden_channels * 2

        def down_block(in_channels, channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, channels, 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
                nn.Conv2d(channels, channels, 1, bias=False),
                nn.GroupNorm(8, channels),
                nn.SiLU(inplace=True),
            )

        self.stem = down_block(input_channels, c1)  # stride 2
        self.to_p2 = down_block(c1, c2)             # stride 4
        self.to_p3 = down_block(c2, c3)             # stride 8
        self.to_p4 = down_block(c3, c4)             # stride 16
        self.to_p5 = down_block(c4, c5)             # stride 32
        self.projections = nn.ModuleList(
            [
                nn.Conv2d(c3, out_channels[0], 1, bias=False),
                nn.Conv2d(c4, out_channels[1], 1, bias=False),
                nn.Conv2d(c5, out_channels[2], 1, bias=False),
            ]
        )

    def _photometric_input(self, packed_views: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = packed_views.shape
        views = packed_views.reshape(batch, self.num_views, 3, height, width)
        mean = views.mean(dim=1, keepdim=True)
        residuals = views - mean
        std = residuals.float().square().mean(dim=1).add(1e-6).sqrt().to(views.dtype)
        normalized = residuals / std.unsqueeze(1)
        dynamic_range = views.amax(dim=1) - views.amin(dim=1)
        return torch.cat(
            [
                residuals.reshape(batch, channels, height, width),
                normalized.reshape(batch, channels, height, width),
                dynamic_range,
                std,
            ],
            dim=1,
        )

    def forward(self, packed_views: torch.Tensor):
        x = self.stem(self._photometric_input(packed_views))
        x = self.to_p2(x)
        p3 = self.to_p3(x)
        p4 = self.to_p4(p3)
        p5 = self.to_p5(p4)
        return [projection(level) for projection, level in zip(self.projections, (p3, p4, p5))]


class CrossStreamResidualFusion(nn.Module):
    """Inject a photometric feature through a bounded learned residual."""

    def __init__(
        self,
        channels: int,
        hidden_channels: int = 64,
        max_residual_scale: float = 0.5,
    ):
        super().__init__()
        if hidden_channels % 8:
            raise ValueError("cross-stream hidden_channels must be divisible by 8")
        self.max_residual_scale = float(max_residual_scale)
        self.appearance_projection = nn.Conv2d(channels, hidden_channels, 1, bias=False)
        self.photometric_projection = nn.Conv2d(channels, hidden_channels, 1, bias=False)
        self.interaction = nn.Sequential(
            nn.Conv2d(hidden_channels * 4, hidden_channels, 1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=True),
        )
        # Preserve the pretrained appearance detector exactly at initialization.
        nn.init.zeros_(self.interaction[-1].weight)
        nn.init.zeros_(self.interaction[-1].bias)
        # Initial upper multiplier is 0.10; it can grow as joint training proceeds.
        self.scale_logit = nn.Parameter(torch.full((channels,), -1.3862944))

    def forward(self, appearance: torch.Tensor, photometric: torch.Tensor):
        a = self.appearance_projection(appearance)
        p = self.photometric_projection(photometric)
        residual = self.interaction(torch.cat([a, p, a * p, (a - p).abs()], dim=1))
        reference = appearance.float().square().mean(dim=(-2, -1), keepdim=True)
        # Do not clamp in-place: ``reference`` participates in autograd and an
        # in-place version bump breaks SqrtBackward during mixed-precision
        # training.
        reference = reference.sqrt().clamp_min(1e-3).to(appearance.dtype)
        bounded = torch.tanh(residual) * reference
        scale = self.max_residual_scale * torch.sigmoid(self.scale_logit)
        correction = bounded * scale.view(1, -1, 1, 1)
        if not self.training:
            with torch.no_grad():
                base_rms = appearance.detach().float().square().mean(dim=(1, 2, 3)).sqrt().clamp_min(1e-8)
                correction_rms = correction.detach().float().square().mean(dim=(1, 2, 3)).sqrt()
                self._last_diagnostics = {
                    "correction_rms_ratio_mean": (correction_rms / base_rms).mean().cpu(),
                    "actual_channel_scale_mean": scale.detach().float().mean().cpu(),
                }
        return appearance + correction


class ViewDistributionCalibration(nn.Module):
    """Gated moment alignment for registered features from independent backbones."""

    def __init__(self, channels: int, num_views: int = 4, eps: float = 1e-5):
        super().__init__()
        self.num_views = num_views
        self.eps = eps
        # tanh(0) is exactly zero, hence the initial transform is identity.
        self.gate = nn.Parameter(torch.zeros(num_views, channels))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 5 or features.shape[1] != self.num_views:
            raise ValueError(
                f"Expected (B,{self.num_views},C,H,W), got {tuple(features.shape)}"
            )
        # Accumulate moments in fp32 even when the detector runs under AMP.
        values = features.float()
        view_mean = values.mean(dim=(-2, -1), keepdim=True)
        view_var = values.var(dim=(-2, -1), keepdim=True, unbiased=False)
        view_std = torch.sqrt(view_var + self.eps)
        common_mean = view_mean.mean(dim=1, keepdim=True)
        common_std = view_std.mean(dim=1, keepdim=True)
        aligned = (values - view_mean) / view_std * common_std + common_mean
        delta = (aligned - values).to(features.dtype)
        gate = torch.tanh(self.gate).to(features.dtype).view(
            1, self.num_views, -1, 1, 1
        )
        return features + gate * delta


class LocalCrossViewRelationFusion(nn.Module):
    """Nonlinear local relation modeling across four registered feature maps."""

    def __init__(
        self,
        channels: int,
        num_views: int = 4,
        hidden_channels: int = 64,
        view_specific_projection: bool = False,
    ):
        super().__init__()
        if hidden_channels % 8:
            raise ValueError("relation hidden_channels must be divisible by 8")
        self.num_views = num_views
        self.view_specific_projection = bool(view_specific_projection)
        if self.view_specific_projection:
            self.project = nn.ModuleList(
                [
                    nn.Conv2d(channels, hidden_channels, 1, bias=False)
                    for _ in range(num_views)
                ]
            )
        else:
            self.project = nn.Conv2d(channels, hidden_channels, 1, bias=False)
        self.view_spatial = nn.Conv3d(
            hidden_channels,
            hidden_channels,
            kernel_size=(num_views, 3, 3),
            padding=(0, 1, 1),
            groups=hidden_channels,
            bias=False,
        )
        self.relation = nn.Sequential(
            nn.Conv2d(hidden_channels * 4, hidden_channels, 1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=True),
        )
        # Exact baseline behavior at initialization. After the first update,
        # gradients propagate through the full nonlinear relation path.
        nn.init.zeros_(self.relation[-1].weight)
        nn.init.zeros_(self.relation[-1].bias)

    def forward(self, features: torch.Tensor, baseline: torch.Tensor) -> torch.Tensor:
        batch, views, channels, height, width = features.shape
        if views != self.num_views:
            raise ValueError(f"Expected {self.num_views} views, got {views}")
        if self.view_specific_projection:
            projected = torch.stack(
                [self.project[view](features[:, view]) for view in range(views)],
                dim=1,
            )
        else:
            projected = self.project(
                features.reshape(batch * views, channels, height, width)
            ).reshape(batch, views, -1, height, width)
        mean = projected.mean(dim=1)
        maximum = projected.amax(dim=1)
        std = projected.float().std(dim=1, unbiased=False).to(projected.dtype)
        signed = projected - mean.unsqueeze(1)
        ordered_relation = self.view_spatial(
            signed.permute(0, 2, 1, 3, 4)
        ).squeeze(2)
        residual = self.relation(
            torch.cat([mean, maximum, std, ordered_relation], dim=1)
        )
        return baseline + residual


class ViewAffineAdapter(nn.Module):
    """Small view-specific channel calibration applied to shared features."""

    def __init__(self, channels: int, num_views: int = 4, gain_limit: float = 0.25):
        super().__init__()
        self.num_views = num_views
        self.gain_limit = float(gain_limit)
        self.log_gain = nn.Parameter(torch.zeros(num_views, channels))
        self.bias = nn.Parameter(torch.zeros(num_views, channels))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 5 or features.shape[1] != self.num_views:
            raise ValueError(
                f"Expected (B,{self.num_views},C,H,W), got {tuple(features.shape)}"
            )
        gain = 1.0 + self.gain_limit * torch.tanh(self.log_gain)
        return features * gain[None, :, :, None, None] + self.bias[
            None, :, :, None, None
        ]


class SpatialViewGateFusion(nn.Module):
    """Spatial illumination selection with a bounded, zero-output residual."""

    def __init__(
        self,
        channels: int,
        num_views: int = 4,
        hidden_channels: int = 64,
        max_residual_scale: float = 0.25,
        ablation_mode: str = "full",
        view_temperature: float = 1.0,
        semantic_residual_gate: bool = False,
        semantic_channels: int | None = None,
    ):
        super().__init__()
        if hidden_channels % 8:
            raise ValueError("spatial gate hidden_channels must be divisible by 8")
        self.num_views = num_views
        self.max_residual_scale = float(max_residual_scale)
        self.view_temperature = float(view_temperature)
        if self.view_temperature <= 0.0:
            raise ValueError("view_temperature must be positive")
        if ablation_mode not in {
            "full",
            "selector_only",
            "disagreement_only",
            "reliability_selector",
        }:
            raise ValueError(
                "spatial gate ablation_mode must be full, selector_only, "
                "disagreement_only, or reliability_selector"
            )
        self.ablation_mode = ablation_mode
        self.semantic_residual_gate = bool(semantic_residual_gate)
        if self.semantic_residual_gate and semantic_channels is None:
            raise ValueError("semantic_residual_gate requires semantic_channels")
        self.compress = nn.Conv2d(channels, hidden_channels, 1, bias=False)
        self.score = nn.Sequential(
            nn.Conv2d(hidden_channels * 4, hidden_channels, 1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 3, padding=1, bias=True),
        )
        # Slightly non-uniform initial attention gives the zero-output residual
        # projection a learning signal on its first step.
        nn.init.normal_(self.score[-1].weight, std=1e-3)
        nn.init.zeros_(self.score[-1].bias)
        self.residual = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                3,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 1, bias=True),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        # sigmoid(-1.386) = 0.2, so the initial upper multiplier is 0.05.
        self.scale_logit = nn.Parameter(torch.full((channels,), -1.3862944))
        # Used only by selector_only.  It starts at exact identity, unlike a
        # direct selected-minus-mean injection that would perturb the loaded
        # shared model before any training.
        self.selector_gain = nn.Parameter(torch.zeros(channels))
        # The reliability branch answers a different question from ``score``:
        # whether a location contains useful cross-view evidence at all.  It
        # sees the local mean and cross-view standard deviation in the compact
        # feature space, so uniform/background regions can stay close to the
        # arithmetic-mean baseline even when a view selector is non-uniform.
        # Its output is deliberately not zero-initialized: the zero selector
        # gain still makes the whole module an exact identity at initialization,
        # while gradients can reach the selector on the first update.
        self.reliability = nn.Sequential(
            nn.Conv2d(hidden_channels * 2, hidden_channels, 1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 3, padding=1, bias=True),
        )
        nn.init.zeros_(self.reliability[-1].weight)
        # sigmoid(-1.735) is about 0.15: conservative correction initially.
        nn.init.constant_(self.reliability[-1].bias, -1.735)
        if self.semantic_residual_gate:
            # P5 carries stable defect semantics while each level carries
            # illumination disagreement. Zero output makes 2*sigmoid(0)=1.
            self.semantic_projection = nn.Conv2d(semantic_channels, hidden_channels, 1, bias=False)
            self.disagreement_projection = nn.Conv2d(channels, hidden_channels, 1, bias=False)
            self.semantic_residual_gate_head = nn.Sequential(
                nn.Conv2d(hidden_channels * 2, hidden_channels, 3, padding=1, bias=False),
                nn.GroupNorm(8, hidden_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden_channels, 1, 1, bias=True),
            )
            nn.init.zeros_(self.semantic_residual_gate_head[-1].weight)
            nn.init.zeros_(self.semantic_residual_gate_head[-1].bias)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Keep all pre-teacher-gate spatial checkpoints loadable strictly.

        ``selector_gain`` and ``reliability`` were added for a later optional
        Gate-only experiment.  They are unused by the original ``full`` and
        ``disagreement_only`` modes, so inserting their initialized values is
        semantically identical to loading the historical model.
        """
        current = self.state_dict()
        for name, value in current.items():
            if name == "selector_gain" or name.startswith("reliability."):
                key = prefix + name
                if key not in state_dict:
                    state_dict[key] = value.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(
        self,
        features: torch.Tensor,
        baseline: torch.Tensor,
        semantic_context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, views, channels, height, width = features.shape
        if views != self.num_views:
            raise ValueError(f"Expected {self.num_views} views, got {views}")
        compressed = self.compress(
            features.reshape(batch * views, channels, height, width)
        ).reshape(batch, views, -1, height, width)
        mean = compressed.mean(dim=1, keepdim=True)
        std = compressed.float().std(dim=1, keepdim=True, unbiased=False).to(
            compressed.dtype
        )
        descriptors = torch.cat(
            [
                compressed,
                mean.expand_as(compressed),
                compressed - mean,
                (compressed - mean).abs() / (std.expand_as(compressed) + 1e-5),
            ],
            dim=2,
        )
        logits = self.score(
            descriptors.reshape(batch * views, -1, height, width)
        ).reshape(batch, views, 1, height, width)
        weights = torch.softmax(logits / self.view_temperature, dim=1)
        # Retained only for the current training forward: an object-level
        # teacher loss can supervise selector weights directly.
        self._last_weights = weights
        selected = (features * weights).sum(dim=1)
        mean_features = features.mean(dim=1)
        if self.ablation_mode == "selector_only":
            correction = (
                self.max_residual_scale
                * torch.tanh(self.selector_gain).view(1, -1, 1, 1)
                * (selected - mean_features)
            )
            scale = self.max_residual_scale * torch.tanh(self.selector_gain)
        elif self.ablation_mode == "reliability_selector":
            # Selector-only directly injects its selected-minus-mean feature
            # at every position.  This variant activates that injection only
            # where the compact pyramid reports genuine cross-view variation.
            # It remains a selector-only experiment: no residual transform is
            # used, and the frozen detector sees an exact baseline at step 0.
            reliability = torch.sigmoid(
                self.reliability(torch.cat([mean.squeeze(1), std.squeeze(1)], dim=1))
            )
            correction = (
                self.max_residual_scale
                * reliability
                * torch.tanh(self.selector_gain).view(1, -1, 1, 1)
                * (selected - mean_features)
            )
            scale = self.max_residual_scale * torch.tanh(self.selector_gain)
        else:
            if self.ablation_mode == "disagreement_only":
                # No learned view routing: retain only illumination disagreement.
                delta = features.float().std(dim=1, unbiased=False).to(features.dtype)
            else:
                delta = selected - mean_features
            raw_residual = self.residual(delta)
            reference = baseline.float().square().mean(dim=(-2, -1), keepdim=True)
            reference = reference.sqrt().clamp_min(1e-3).to(baseline.dtype)
            bounded = torch.tanh(raw_residual) * reference
            scale = self.max_residual_scale * torch.sigmoid(self.scale_logit)
            correction = bounded * scale.view(1, -1, 1, 1)
            if self.semantic_residual_gate:
                if semantic_context is None:
                    raise RuntimeError("semantic residual gate needs P5 semantic context")
                semantic = F.interpolate(
                    semantic_context, size=(height, width), mode="bilinear", align_corners=False
                )
                gate_logits = self.semantic_residual_gate_head(torch.cat([
                    self.semantic_projection(semantic), self.disagreement_projection(delta)
                ], dim=1))
                # (0, 2), exactly 1 at initialization: the gate can suppress
                # background residuals without changing the loaded baseline.
                semantic_gate = 2.0 * torch.sigmoid(gate_logits)
                correction = correction * semantic_gate
        if not self.training:
            # Small CPU summaries only; no feature maps are retained.
            with torch.no_grad():
                values = weights.detach().float()
                entropy = -(
                    values.clamp_min(1e-8) * values.clamp_min(1e-8).log()
                ).sum(dim=1) / torch.log(
                    torch.tensor(float(self.num_views), device=values.device)
                )
                baseline_rms = baseline.detach().float().square().mean(
                    dim=(1, 2, 3)
                ).sqrt().clamp_min(1e-8)
                correction_rms = correction.detach().float().square().mean(
                    dim=(1, 2, 3)
                ).sqrt()
                self._last_diagnostics = {
                    "batch_size": batch,
                    "view_weight_mean": values.mean(dim=(0, 2, 3, 4)).cpu(),
                    "view_weight_second_moment": values.square().mean(
                        dim=(0, 2, 3, 4)
                    ).cpu(),
                    "view_spatial_std_mean": values.squeeze(2).std(
                        dim=(-2, -1), unbiased=False
                    ).mean(dim=0).cpu(),
                    "normalized_entropy_mean": entropy.mean().cpu(),
                    "max_weight_mean": values.max(dim=1).values.mean().cpu(),
                    "correction_rms_ratio_mean": (
                        correction_rms / baseline_rms
                    ).mean().cpu(),
                    "actual_channel_scale_mean": scale.detach().float().mean().cpu(),
                    "actual_channel_scale_min": scale.detach().float().min().cpu(),
                    "actual_channel_scale_max": scale.detach().float().max().cpu(),
                }
                if self.semantic_residual_gate:
                    self._last_diagnostics["semantic_residual_gate_mean"] = semantic_gate.detach().float().mean().cpu()
                    self._last_diagnostics["semantic_residual_gate_std"] = semantic_gate.detach().float().std(unbiased=False).cpu()
        return baseline + correction


class CrossViewTokenMixerFusion(nn.Module):
    """Mix the four aligned illumination tokens at every pyramid location.

    Unlike a scalar view gate, the attention matrix can represent relations
    such as "view 0 agrees with view 3 but view 2 is anomalous".  The final
    projection is zero-initialized so adding this module preserves a trained
    spatial-gate detector exactly before fine tuning.
    """

    def __init__(
        self,
        channels: int,
        num_views: int = 4,
        hidden_channels: int = 64,
        max_residual_scale: float = 0.20,
    ):
        super().__init__()
        if hidden_channels % 8:
            raise ValueError("token mixer hidden_channels must be divisible by 8")
        self.num_views = num_views
        self.hidden_channels = hidden_channels
        self.max_residual_scale = float(max_residual_scale)
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, hidden_channels * 3, bias=False)
        self.out = nn.Linear(hidden_channels, channels, bias=True)
        self.local = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=True),
        )
        # Exactly preserve the input detector initially.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)
        self.scale_logit = nn.Parameter(torch.full((channels,), -1.3862944))

    def forward(self, features: torch.Tensor, baseline: torch.Tensor) -> torch.Tensor:
        batch, views, channels, height, width = features.shape
        if views != self.num_views:
            raise ValueError(f"Expected {self.num_views} views, got {views}")
        # (B, H, W, V, C) -> (BHW, V, C): attention is only across views,
        # never across unrelated chip positions.
        tokens = features.permute(0, 3, 4, 1, 2).reshape(-1, views, channels)
        q, k, v = self.qkv(self.norm(tokens)).chunk(3, dim=-1)
        attention = torch.softmax(
            (q @ k.transpose(-2, -1)) * (self.hidden_channels ** -0.5), dim=-1
        )
        mixed = attention @ v
        # Average the view-specific evidence after relation modeling.
        update = self.out(mixed.mean(dim=1)).reshape(batch, height, width, channels)
        update = update.permute(0, 3, 1, 2).contiguous()
        update = self.local(update)
        reference = baseline.float().square().mean(dim=(-2, -1), keepdim=True)
        reference = reference.sqrt().clamp_min(1e-3).to(baseline.dtype)
        bounded = torch.tanh(update) * reference
        scale = self.max_residual_scale * torch.sigmoid(self.scale_logit)
        return baseline + bounded * scale.view(1, -1, 1, 1)


class CrossViewDeformableAttentionFusion(nn.Module):
    """Cross-view deformable attention for registered P3--P5 features.

    The four illuminations are spatially aligned, so every sampling offset is
    initialized at exactly zero and constrained to a small feature-map
    neighbourhood.  This lets the module collect local contextual evidence
    without turning the problem into unconstrained image registration.
    """

    def __init__(
        self,
        channels: int,
        num_views: int = 4,
        hidden_channels: int = 64,
        num_points: int = 4,
        max_offset: float = 1.0,
        max_residual_scale: float = 0.20,
    ):
        super().__init__()
        if hidden_channels % 8:
            raise ValueError("deformable hidden_channels must be divisible by 8")
        if num_points < 1:
            raise ValueError("deformable num_points must be positive")
        self.num_views = int(num_views)
        self.num_points = int(num_points)
        self.hidden_channels = int(hidden_channels)
        self.max_offset = float(max_offset)
        self.max_residual_scale = float(max_residual_scale)
        self.query = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1, bias=False),
            nn.GroupNorm(8, hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.value = nn.Conv2d(channels, hidden_channels, 1, bias=False)
        self.offset = nn.Conv2d(
            hidden_channels, self.num_views * self.num_points * 2, 3, padding=1
        )
        self.weight = nn.Conv2d(
            hidden_channels, self.num_views * self.num_points, 3, padding=1
        )
        self.output = nn.Conv2d(hidden_channels, channels, 1, bias=True)
        # Identical-coordinate / uniform-attention initialization.  The zero
        # output projection additionally makes the whole branch an identity.
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.weight.weight)
        nn.init.zeros_(self.weight.bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.scale_logit = nn.Parameter(torch.full((channels,), -1.3862944))

    @staticmethod
    def _reference_grid(height: int, width: int, device, dtype):
        ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack((xx, yy), dim=-1)

    def forward(self, features: torch.Tensor, baseline: torch.Tensor) -> torch.Tensor:
        batch, views, channels, height, width = features.shape
        if views != self.num_views:
            raise ValueError(f"Expected {self.num_views} views, got {views}")
        query = self.query(features.mean(dim=1))
        offsets = self.offset(query).reshape(
            batch, views, self.num_points, 2, height, width
        )
        # Offset unit is a feature-map pixel, bounded so P3 cannot wander far
        # from the aligned reference position.
        offsets = torch.tanh(offsets) * self.max_offset
        norm_x = 2.0 / max(width - 1, 1)
        norm_y = 2.0 / max(height - 1, 1)
        offsets = torch.stack(
            (offsets[:, :, :, 0] * norm_x, offsets[:, :, :, 1] * norm_y), dim=3
        )
        attention = self.weight(query).reshape(
            batch, views, self.num_points, height, width
        )
        attention = torch.softmax(attention.reshape(batch, -1, height, width), dim=1)
        attention = attention.reshape(batch, views, self.num_points, height, width)
        values = self.value(features.reshape(batch * views, channels, height, width))
        values = values.reshape(batch, views, self.hidden_channels, height, width)
        reference = self._reference_grid(height, width, features.device, features.dtype)
        aggregated = query.new_zeros(batch, self.hidden_channels, height, width)
        for view_idx in range(views):
            source = values[:, view_idx]
            for point_idx in range(self.num_points):
                offset = offsets[:, view_idx, point_idx].permute(0, 2, 3, 1)
                grid = (reference.unsqueeze(0) + offset).clamp(-1.0, 1.0)
                sampled = F.grid_sample(
                    source, grid, mode="bilinear", padding_mode="border", align_corners=True
                )
                aggregated = aggregated + sampled * attention[:, view_idx, point_idx].unsqueeze(1)
        update = self.output(aggregated)
        reference_scale = baseline.float().square().mean(dim=(-2, -1), keepdim=True)
        reference_scale = reference_scale.sqrt().clamp_min(1e-3).to(baseline.dtype)
        bounded = torch.tanh(update) * reference_scale
        scale = self.max_residual_scale * torch.sigmoid(self.scale_logit)
        return baseline + bounded * scale.view(1, -1, 1, 1)


@register()
class MultiViewHGNetv2(nn.Module):
    """Four view-specific backbones with optional gated P2-to-P3 assistance."""

    def __init__(
        self,
        name,
        use_lab=False,
        return_idx=(1, 2, 3),
        freeze_stem_only=True,
        freeze_at=-1,
        freeze_norm=False,
        pretrained=False,
        local_model_dir="weight/hgnetv2/",
        num_views=4,
        fusion_mode="concat_conv",
        freeze_backbones=True,
        attention_reduction=16,
        p2_residual_to_p3=False,
        freeze_base_fusion=False,
        illumination_difference_to_p3=False,
        difference_hidden_channels=64,
        photometric_dual_stream=False,
        photometric_hidden_channels=96,
        cross_stream_hidden_channels=64,
        cross_stream_max_residual_scale=0.5,
        feature_distribution_calibration=False,
        local_relation_p3=False,
        relation_hidden_channels=64,
        relation_view_specific_projection=False,
        spatial_view_gate=False,
        spatial_gate_levels=(0, 1, 2),
        spatial_gate_hidden_channels=64,
        spatial_gate_max_residual_scale=0.25,
        spatial_gate_ablation_mode="full",
        spatial_gate_temperature=1.0,
        spatial_gate_semantic_residual_gate=False,
        cross_view_token_mixer=False,
        token_mixer_hidden_channels=64,
        token_mixer_max_residual_scale=0.20,
        cross_view_deformable_encoder=False,
        deformable_hidden_channels=64,
        deformable_num_points=4,
        deformable_max_offset=1.0,
        deformable_max_residual_scale=0.20,
        shared_backbone=False,
        view_specific_affine=False,
        adapter_gain_limit=0.25,
        view_dropout_prob=0.0,
        view_dropout_mode="mean",
    ):
        super().__init__()
        supported_levels = {(1, 2, 3), (0, 1, 2, 3)}
        if tuple(return_idx) not in supported_levels:
            raise ValueError(
                "Multi-view fusion supports return_idx=[1,2,3] (P3-P5) or "
                "return_idx=[0,1,2,3] (P2-P5)"
            )
        if fusion_mode not in {"concat_conv", "channel_attention"}:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")
        self.num_views = num_views
        self.input_channels = num_views * 3
        self.fusion_mode = fusion_mode
        self.freeze_backbones = freeze_backbones
        self.p2_residual_to_p3 = p2_residual_to_p3
        self.freeze_base_fusion = freeze_base_fusion
        self.illumination_difference_to_p3 = illumination_difference_to_p3
        self.use_photometric_dual_stream = bool(photometric_dual_stream)
        self.feature_distribution_calibration = feature_distribution_calibration
        self.use_local_relation_p3 = local_relation_p3
        self.use_spatial_view_gate = bool(spatial_view_gate)
        self.use_cross_view_token_mixer = bool(cross_view_token_mixer)
        self.use_cross_view_deformable_encoder = bool(cross_view_deformable_encoder)
        self.spatial_gate_levels = tuple(int(level) for level in spatial_gate_levels)
        self.spatial_gate_ablation_mode = str(spatial_gate_ablation_mode)
        self.spatial_gate_temperature = float(spatial_gate_temperature)
        self.spatial_gate_semantic_residual_gate = bool(spatial_gate_semantic_residual_gate)
        self.shared_backbone = bool(shared_backbone)
        self.view_specific_affine = bool(view_specific_affine)
        self.view_dropout_prob = float(view_dropout_prob)
        self.view_dropout_mode = view_dropout_mode
        self._last_dropped_views = None
        # Cached registered per-view pyramids for query-level refinement.
        # They are consumed immediately by DFINEMultiView and are never part
        # of the serialized state dict.
        self._last_qclr_per_view_features = None
        if not 0.0 <= self.view_dropout_prob <= 1.0:
            raise ValueError("view_dropout_prob must be in [0, 1]")
        if view_dropout_mode not in {"mean", "zero"}:
            raise ValueError("view_dropout_mode must be 'mean' or 'zero'")
        if p2_residual_to_p3 and tuple(return_idx) != (0, 1, 2, 3):
            raise ValueError("p2_residual_to_p3 requires return_idx=[0,1,2,3]")
        if illumination_difference_to_p3 and tuple(return_idx) != (1, 2, 3):
            raise ValueError(
                "illumination_difference_to_p3 requires return_idx=[1,2,3]"
            )
        if self.use_photometric_dual_stream and tuple(return_idx) != (1, 2, 3):
            raise ValueError("photometric_dual_stream requires return_idx=[1,2,3]")
        if self.use_photometric_dual_stream and not shared_backbone:
            raise ValueError("photometric_dual_stream requires a shared backbone")
        if self.use_photometric_dual_stream and illumination_difference_to_p3:
            raise ValueError(
                "photometric_dual_stream and illumination_difference_to_p3 are exclusive"
            )
        if local_relation_p3 and tuple(return_idx) != (1, 2, 3):
            raise ValueError("local_relation_p3 requires return_idx=[1,2,3]")
        if spatial_view_gate and tuple(return_idx) != (1, 2, 3):
            raise ValueError("spatial_view_gate requires return_idx=[1,2,3]")
        if spatial_view_gate and not shared_backbone:
            raise ValueError("spatial_view_gate requires a shared backbone")
        if cross_view_token_mixer and not shared_backbone:
            raise ValueError("cross_view_token_mixer requires a shared backbone")
        if cross_view_deformable_encoder and not shared_backbone:
            raise ValueError("cross_view_deformable_encoder requires a shared backbone")
        if spatial_view_gate and local_relation_p3:
            raise ValueError("spatial_view_gate and local_relation_p3 are exclusive")
        if spatial_view_gate and (
            not self.spatial_gate_levels
            or len(set(self.spatial_gate_levels)) != len(self.spatial_gate_levels)
            or any(level not in (0, 1, 2) for level in self.spatial_gate_levels)
        ):
            raise ValueError(
                "spatial_gate_levels must be a non-empty unique subset of [0,1,2]"
            )
        if p2_residual_to_p3 and illumination_difference_to_p3:
            raise ValueError("P2 residual and illumination-difference modes are exclusive")
        if freeze_base_fusion and not (
            p2_residual_to_p3
            or illumination_difference_to_p3
            or feature_distribution_calibration
            or local_relation_p3
            or spatial_view_gate
        ):
            raise ValueError(
                "freeze_base_fusion requires a residual enhancement mode"
            )
        backbone_count = 1 if self.shared_backbone else num_views
        self.view_backbones = nn.ModuleList(
            [
                HGNetv2(
                    name=name,
                    use_lab=use_lab,
                    return_idx=list(return_idx),
                    freeze_stem_only=freeze_stem_only,
                    freeze_at=freeze_at,
                    freeze_norm=freeze_norm,
                    pretrained=pretrained,
                    local_model_dir=local_model_dir,
                )
                for _ in range(backbone_count)
            ]
        )
        channels = [self.view_backbones[0]._out_channels[i] for i in return_idx]
        if self.view_specific_affine:
            self.view_adapters = nn.ModuleList(
                [
                    ViewAffineAdapter(ch, num_views, adapter_gain_limit)
                    for ch in channels
                ]
            )
        fusion_class = (
            ConcatConvFusion if fusion_mode == "concat_conv" else ChannelAttentionFusion
        )
        self.fusion_layers = nn.ModuleList(
            [
                fusion_class(ch, num_views)
                if fusion_mode == "concat_conv"
                else fusion_class(ch, num_views, attention_reduction)
                for ch in channels
            ]
        )
        if feature_distribution_calibration:
            self.distribution_calibrators = nn.ModuleList(
                [ViewDistributionCalibration(ch, num_views) for ch in channels]
            )
        if local_relation_p3:
            self.local_relation_p3 = LocalCrossViewRelationFusion(
                channels[0],
                num_views,
                relation_hidden_channels,
                relation_view_specific_projection,
            )
        if spatial_view_gate:
            self.spatial_view_gates = nn.ModuleList(
                [
                    SpatialViewGateFusion(
                        ch,
                        num_views,
                        spatial_gate_hidden_channels,
                        spatial_gate_max_residual_scale,
                        spatial_gate_ablation_mode,
                        self.spatial_gate_temperature,
                        self.spatial_gate_semantic_residual_gate,
                        channels[-1],
                    )
                    for ch in channels
                ]
            )
            for level, gate in enumerate(self.spatial_view_gates):
                if level not in self.spatial_gate_levels:
                    for parameter in gate.parameters():
                        parameter.requires_grad_(False)
        if cross_view_token_mixer:
            self.cross_view_token_mixers = nn.ModuleList(
                [
                    CrossViewTokenMixerFusion(
                        ch,
                        num_views,
                        token_mixer_hidden_channels,
                        token_mixer_max_residual_scale,
                    )
                    for ch in channels
                ]
            )
        if cross_view_deformable_encoder:
            self.cross_view_deformable_encoders = nn.ModuleList(
                [
                    CrossViewDeformableAttentionFusion(
                        ch,
                        num_views,
                        deformable_hidden_channels,
                        deformable_num_points,
                        deformable_max_offset,
                        deformable_max_residual_scale,
                    )
                    for ch in channels
                ]
            )
        strides = [self.view_backbones[0]._out_strides[i] for i in return_idx]
        if p2_residual_to_p3:
            # P2 is fused at stride 4, then injected into P3 through a learned
            # stride-2 adapter. A zero per-channel gate makes initialization
            # exactly identical to the trained P3-P5 model.
            self.p2_adapter = nn.Sequential(
                nn.Conv2d(channels[0], channels[1], 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(32, channels[1]),
                nn.SiLU(inplace=True),
            )
            nn.init.kaiming_normal_(self.p2_adapter[0].weight, mode="fan_out")
            self.p2_gate = nn.Parameter(torch.zeros(channels[1]))
            self._out_channels = channels[1:]
            self._out_strides = strides[1:]
            if freeze_base_fusion:
                for fusion in self.fusion_layers[1:]:
                    for parameter in fusion.parameters():
                        parameter.requires_grad_(False)
        else:
            self._out_channels = channels
            self._out_strides = strides
        if illumination_difference_to_p3:
            self.illumination_difference_adapter = IlluminationDifferenceAdapter(
                out_channels=self._out_channels[0],
                num_views=num_views,
                hidden_channels=difference_hidden_channels,
            )
            if freeze_base_fusion:
                for fusion in self.fusion_layers:
                    for parameter in fusion.parameters():
                        parameter.requires_grad_(False)
        if self.use_photometric_dual_stream:
            self.photometric_pyramid = PhotometricDifferencePyramid(
                out_channels=self._out_channels,
                num_views=num_views,
                hidden_channels=photometric_hidden_channels,
            )
            self.cross_stream_fusions = nn.ModuleList(
                [
                    CrossStreamResidualFusion(
                        channels=channel,
                        hidden_channels=cross_stream_hidden_channels,
                        max_residual_scale=cross_stream_max_residual_scale,
                    )
                    for channel in self._out_channels
                ]
            )
        if feature_distribution_calibration and freeze_base_fusion:
            for fusion in self.fusion_layers:
                for parameter in fusion.parameters():
                    parameter.requires_grad_(False)
        if local_relation_p3 and freeze_base_fusion:
            for fusion in self.fusion_layers:
                for parameter in fusion.parameters():
                    parameter.requires_grad_(False)
        if spatial_view_gate and freeze_base_fusion:
            for fusion in self.fusion_layers:
                for parameter in fusion.parameters():
                    parameter.requires_grad_(False)
        if freeze_base_fusion and self.view_specific_affine:
            # View adapters are part of the trained base fusion path. Keep
            # them fixed when testing a zero-output residual enhancement.
            for adapter in self.view_adapters:
                for parameter in adapter.parameters():
                    parameter.requires_grad_(False)
        if freeze_backbones:
            for backbone in self.view_backbones:
                for parameter in backbone.parameters():
                    parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbones:
            for backbone in self.view_backbones:
                backbone.eval()
        return self

    def _sample_dropped_views(self, batch_size: int, device: torch.device):
        """Return one dropped view index per active sample, otherwise -1."""
        dropped = torch.full((batch_size,), -1, dtype=torch.long, device=device)
        if not self.training or self.view_dropout_prob <= 0.0:
            return dropped
        active = torch.rand(batch_size, device=device) < self.view_dropout_prob
        if active.any():
            dropped[active] = torch.randint(
                self.num_views, (int(active.sum()),), device=device
            )
        return dropped

    def _apply_view_dropout(self, features: torch.Tensor, dropped: torch.Tensor):
        """Apply the same per-sample view decision to one pyramid level."""
        active = dropped >= 0
        if not active.any():
            return features
        output = features.clone()
        batch_indices = torch.arange(features.shape[0], device=features.device)[active]
        view_indices = dropped[active]
        if self.view_dropout_mode == "zero":
            replacement = torch.zeros_like(output[batch_indices, view_indices])
        else:
            selected = output[batch_indices, view_indices]
            replacement = (output[batch_indices].sum(dim=1) - selected) / (
                self.num_views - 1
            )
        output[batch_indices, view_indices] = replacement
        return output

    def forward(self, x: torch.Tensor):
        if x.ndim != 4 or x.shape[1] != self.num_views * 3:
            raise ValueError(
                f"Expected (B,{self.num_views * 3},H,W), got {tuple(x.shape)}"
            )
        context = torch.no_grad if self.freeze_backbones else nullcontext
        if self.shared_backbone:
            batch, _, height, width = x.shape
            packed = x.reshape(batch, self.num_views, 3, height, width).reshape(
                batch * self.num_views, 3, height, width
            )
            with context():
                packed_levels = self.view_backbones[0](packed)
            per_view = [
                [
                    level.reshape(batch, self.num_views, *level.shape[1:])[:, view]
                    for level in packed_levels
                ]
                for view in range(self.num_views)
            ]
        else:
            per_view = []
            for view_idx, backbone in enumerate(self.view_backbones):
                with context():
                    per_view.append(
                        backbone(x[:, view_idx * 3 : (view_idx + 1) * 3])
                    )
        dropped_views = self._sample_dropped_views(x.shape[0], x.device)
        self._last_dropped_views = dropped_views.detach().cpu()
        fused = []
        gate_levels = []
        raw_baselines = []
        qclr_per_view_features = []
        for level_idx, fusion in enumerate(self.fusion_layers):
            level = torch.stack(
                [per_view[view][level_idx] for view in range(self.num_views)], dim=1
            )
            if self.view_specific_affine:
                level = self.view_adapters[level_idx](level)
            level = self._apply_view_dropout(level, dropped_views)
            if self.feature_distribution_calibration:
                level = self.distribution_calibrators[level_idx](level)
            qclr_per_view_features.append(level)
            baseline = fusion(level)
            if self.use_local_relation_p3 and level_idx == 0:
                baseline = self.local_relation_p3(level, baseline)
            gate_levels.append(level)
            raw_baselines.append(baseline)
        semantic_context = raw_baselines[-1] if self.spatial_gate_semantic_residual_gate else None
        for level_idx, (level, baseline) in enumerate(zip(gate_levels, raw_baselines)):
            if self.use_spatial_view_gate and level_idx in self.spatial_gate_levels:
                baseline = self.spatial_view_gates[level_idx](level, baseline, semantic_context)
            if self.use_cross_view_token_mixer:
                baseline = self.cross_view_token_mixers[level_idx](level, baseline)
            if self.use_cross_view_deformable_encoder:
                baseline = self.cross_view_deformable_encoders[level_idx](level, baseline)
            fused.append(baseline)
        self._last_qclr_per_view_features = tuple(qclr_per_view_features)
        if self.illumination_difference_to_p3:
            difference = self.illumination_difference_adapter(x)
            if difference.shape[-2:] != fused[0].shape[-2:]:
                difference = F.interpolate(
                    difference,
                    size=fused[0].shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            fused[0] = fused[0] + difference
        if self.use_photometric_dual_stream:
            photometric_levels = self.photometric_pyramid(x)
            for level_idx, (photometric, cross_fusion) in enumerate(
                zip(photometric_levels, self.cross_stream_fusions)
            ):
                if photometric.shape[-2:] != fused[level_idx].shape[-2:]:
                    photometric = F.interpolate(
                        photometric,
                        size=fused[level_idx].shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                fused[level_idx] = cross_fusion(fused[level_idx], photometric)
        if self.p2_residual_to_p3:
            p2_residual = self.p2_adapter(fused[0])
            fused[1] = fused[1] + p2_residual * self.p2_gate.view(1, -1, 1, 1)
            return fused[1:]
        return fused

    @property
    def out_channels(self):
        return self._out_channels

    @property
    def out_strides(self):
        return self._out_strides
