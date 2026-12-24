"""EViL/Loss.py"""

from functools import partial

import torch
import torchmetrics

from Framework import ConfigParameterList
from Optim.Losses.Base import BaseLoss
from Thirdparty.FusedSSIM import FusedSSIMMap
from Methods.EViL.Model import EViLModel


def compute_error_volume_target(input: torch.Tensor, target: torch.Tensor, loss_config: ConfigParameterList, downsampling: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns the per-pixel L1 and DSSIM maps and the error map (the detached per-pixel color loss, averaged over downsampling x downsampling pixels)."""
    l1_map = torch.nn.functional.l1_loss(input, target, reduction='none')
    dssim_map = 1.0 - FusedSSIMMap.apply(0.01 ** 2, 0.03 ** 2, input[None].contiguous(), target[None], 'same', True)[0]
    error_map = loss_config.LAMBDA_L1 * l1_map.detach() + loss_config.LAMBDA_DSSIM * dssim_map.detach()
    error_map = error_map.mean(dim=0, keepdim=True)
    if downsampling > 1:
        error_map = torch.nn.functional.avg_pool2d(error_map, downsampling, ceil_mode=True)
    return l1_map, dssim_map, error_map


def confidence_regularization(confidence: torch.Tensor | None) -> torch.Tensor:
    """Keeps the rendered confidences from vanishing (mean of -log(confidence))."""
    if confidence is None:
        return torch.tensor(0.0)
    return -confidence.log().mean()


class EViLLoss(BaseLoss):
    def __init__(self, loss_config: ConfigParameterList, model: EViLModel, downsampling: int) -> None:
        super().__init__()
        self.error_volume_target = partial(compute_error_volume_target, loss_config=loss_config, downsampling=downsampling)
        self.add_loss_metric('L1_Color', torch.mean, loss_config.LAMBDA_L1)
        self.add_loss_metric('DSSIM_Color', torch.mean, loss_config.LAMBDA_DSSIM)
        self.add_loss_metric('OPACITY_REGULARIZATION', model.gaussians.opacity_regularization_loss, loss_config.LAMBDA_OPACITY_REGULARIZATION)
        self.add_loss_metric('SCALE_REGULARIZATION', model.gaussians.scale_regularization_loss, loss_config.LAMBDA_SCALE_REGULARIZATION)
        if model.gaussians.confidences is None:
            self.add_loss_metric('CONFIDENCE_REGULARIZATION', lambda: 0.0, 0.0)
        else:
            self.add_loss_metric('CONFIDENCE_REGULARIZATION', confidence_regularization, loss_config.LAMBDA_CONFIDENCE_REGULARIZATION)
        if model.ppisp is None:
            self.add_loss_metric('PPISP_REGULARIZATION', lambda: 0.0, 0.0)
        else:
            self.add_loss_metric('PPISP_REGULARIZATION', model.ppisp.model.get_regularization_loss, 1.0)
        self.add_loss_metric('L2_Error_Volume', torch.nn.functional.mse_loss, loss_config.LAMBDA_L2_ERROR_VOLUME if model.error_volume is not None else 0.0)
        self.add_loss_metric('MASS_REGULARIZATION_Error_Volume', torch.mean, loss_config.LAMBDA_MASS_REGULARIZATION_ERROR_VOLUME if model.error_volume is not None else 0.0)
        self.add_quality_metric('PSNR', torchmetrics.functional.image.peak_signal_noise_ratio)

    def forward(self, input: torch.Tensor, target: torch.Tensor, optical_depth: torch.Tensor | None = None, confidence: torch.Tensor | None = None, structural_error_map: torch.Tensor | None = None) -> torch.Tensor:
        """A given confidence map weights the color loss, a given structural error map is filled with the per-pixel DSSIM."""
        l1_map, dssim_map, error_map = self.error_volume_target(input, target)
        if structural_error_map is not None:
            structural_error_map.copy_(dssim_map.detach().mean(dim=0).clamp_min(0.0))
        if confidence is not None:
            confidence = confidence.clamp(1e-3, 5.0)
            l1_map = l1_map * confidence
            dssim_map = dssim_map * confidence
        return super().forward({
            'L1_Color': {'input': l1_map},
            'DSSIM_Color': {'input': dssim_map},
            'OPACITY_REGULARIZATION': {},
            'SCALE_REGULARIZATION': {},
            'CONFIDENCE_REGULARIZATION': {'confidence': confidence},
            'PPISP_REGULARIZATION': {},
            'L2_Error_Volume': {'input': optical_depth, 'target': error_map},
            'MASS_REGULARIZATION_Error_Volume': {'input': optical_depth},
            'PSNR': {'preds': input, 'target': target, 'data_range': 1.0}
        })
