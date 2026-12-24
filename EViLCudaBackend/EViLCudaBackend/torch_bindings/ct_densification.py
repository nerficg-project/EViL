import torch

from EViLCudaBackend import _C
from .ct_rendering import DensityFalloff


def ct_add_noise(
    raw_scales: torch.Tensor,
    raw_rotations: torch.Tensor,
    raw_densities: torch.Tensor,
    means: torch.Tensor,
    current_lr: float,
    density_falloff: DensityFalloff,
) -> None:
    _C.ct_add_noise(raw_scales, raw_rotations, raw_densities, means, current_lr, int(density_falloff))
