import torch

from EViLCudaBackend import _C


def relocation_adjustment(
    old_opacities: torch.Tensor,
    old_scales: torch.Tensor,
    n_samples_per_primitive: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _C.relocation_adjustment(old_opacities, old_scales, n_samples_per_primitive)


def add_noise(
    raw_scales: torch.Tensor,
    raw_rotations: torch.Tensor,
    raw_opacities: torch.Tensor,
    means: torch.Tensor,
    current_lr: float,
) -> None:
    _C.add_noise(raw_scales, raw_rotations, raw_opacities, means, current_lr)


def farthest_point_sampling(
    points: torch.Tensor,
    n_samples: int,
) -> torch.Tensor:
    start_idx = torch.randint(points.shape[0], (1,)).item()
    return _C.farthest_point_sampling(points.cuda().contiguous(), n_samples, start_idx).to(points.device)


def compute_color_initialization_targets(
    candidates: torch.Tensor,
    visible: torch.Tensor,
    means: torch.Tensor,
    raw_scales: torch.Tensor,
    color_init_iterations: torch.Tensor,
    w2c: torch.Tensor,
    rgb_gt: torch.Tensor,
    focal_x: float,
    focal_y: float,
    center_x: float,
    center_y: float,
    iteration: int,
    n_iterations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _C.compute_color_initialization_targets(
        candidates, visible, means, raw_scales, color_init_iterations, w2c, rgb_gt, focal_x, focal_y, center_x, center_y, iteration, n_iterations,
    )
