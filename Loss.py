"""EViL/Loss.py"""

from functools import partial

import torch
import torchmetrics

from Framework import ConfigParameterList
from Optim.Losses.Base import BaseLoss
from Methods.EViL.Model import EViLModel
from CudaUtils.GaussianSplattingLoss import gaussian_splatting_loss


def compute_error_volume_target(l1_map: torch.Tensor, dssim_map: torch.Tensor, loss_config: ConfigParameterList, downsampling: int) -> torch.Tensor:
    """Returns the error map (the per-pixel color loss, averaged over downsampling x downsampling pixels)."""
    error_map = (loss_config.LAMBDA_L1 * l1_map + loss_config.LAMBDA_DSSIM * dssim_map)[None]
    if downsampling > 1:
        error_map = torch.nn.functional.avg_pool2d(error_map, downsampling, ceil_mode=True)
    return error_map


def confidence_regularization(confidence: torch.Tensor | None) -> torch.Tensor:
    """Keeps the rendered confidences from vanishing (mean of -log(confidence))."""
    if confidence is None:
        return torch.tensor(0.0)
    return -confidence.log().mean()


class EViLLoss(BaseLoss):
    def __init__(self, loss_config: ConfigParameterList, model: EViLModel, downsampling: int) -> None:
        super().__init__()
        self.error_volume_target = partial(compute_error_volume_target, loss_config=loss_config, downsampling=downsampling)
        self.add_loss_metric('L1_Color', lambda l1: l1, loss_config.LAMBDA_L1)
        self.add_loss_metric('DSSIM_Color', lambda dssim: dssim, loss_config.LAMBDA_DSSIM)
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
        if confidence is not None:
            confidence = confidence.clamp(1e-3, 5.0)
        l1_map = torch.empty_like(input[0]) if optical_depth is not None else None
        dssim_map = torch.empty_like(input[0]) if optical_depth is not None and structural_error_map is None else structural_error_map
        l1, dssim = gaussian_splatting_loss(input, target, confidence, l1_map, dssim_map)
        error_map = self.error_volume_target(l1_map, dssim_map) if optical_depth is not None else None
        return super().forward({
            'L1_Color': {'l1': l1},
            'DSSIM_Color': {'dssim': dssim},
            'OPACITY_REGULARIZATION': {},
            'SCALE_REGULARIZATION': {},
            'CONFIDENCE_REGULARIZATION': {'confidence': confidence},
            'PPISP_REGULARIZATION': {},
            'L2_Error_Volume': {'input': optical_depth, 'target': error_map},
            'MASS_REGULARIZATION_Error_Volume': {'input': optical_depth},
            'PSNR': {'preds': input, 'target': target, 'data_range': 1.0}
        })
