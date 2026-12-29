"""EViL/Model.py"""

import math

import torch
import numpy as np

import Framework
from Cameras.Perspective import PerspectiveCamera
from CudaUtils.MortonEncoding import morton_encode
from CudaUtils.MultinomialSampling import multinomial
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud, View
from Logging import Logger
from Methods.Base.Model import BaseModel
from Cameras.utils import quaternion_to_rotation_matrix
from Methods.EViL.Appearance import create_appearance_model
from Methods.EViL.utils import GaussianPointCloud
from Methods.EViL.EViLCudaBackend import DensityFalloff, FusedAdam, update_3d_filter, relocation_adjustment, add_noise, ct_add_noise
from Optim.adam_utils import replace_param_group_data, prune_param_groups, extend_param_groups, sort_param_groups, reset_state
from Optim.lr_utils import LRDecayPolicy
from Optim.knn_utils import compute_root_mean_squared_knn_distances
from Optim.ppisp import PPISPWrapper


class Gaussians(torch.nn.Module):
    """Stores a set of 3D Gaussians."""

    def __init__(self, appearance_config: Framework.ConfigParameterList) -> None:
        super().__init__()
        self.appearance = create_appearance_model(appearance_config)
        self.register_parameter('_means', None)
        self.register_parameter('_scales', None)
        self.register_parameter('_rotations', None)
        self.register_parameter('_opacities', None)
        self.register_parameter('_confidences', None)
        self._densification_info = None
        self._relocation_scores = None
        self._structural_errors = None
        self._color_init_iterations = None
        self._color_init_candidates = None
        self.optimizer = None
        self.late_decay = None
        self.num_iterations = 0
        self.parameter_ema = None
        self.percent_dense = 0.0
        self.training_cameras_extent = 1.0
        self._filter_3d = None
        self.use_original_3d_filter = False
        self.use_optimized_3d_filter = False
        self.distance2filter = 0
        self.lr_means = 0.0
        self.lr_means_scheduler = None

    @property
    def means(self) -> torch.Tensor:
        """Returns the Gaussians' means (N, 3)."""
        return self._means

    @property
    def scales(self) -> torch.Tensor:
        """Returns the Gaussians' scales (N, 3)."""
        scales = self._scales.exp()
        if self.use_original_3d_filter:
            scales = (scales.square() + self._filter_3d).sqrt()
        return scales

    @property
    def raw_scales(self) -> torch.Tensor:
        """Returns the Gaussians' scales in logspace (N, 3)."""
        raw_scales = self._scales
        if self.use_original_3d_filter:
            scales = (raw_scales.exp().square() + self._filter_3d).sqrt()
            raw_scales = scales.log()
        return raw_scales

    @property
    def rotations(self) -> torch.Tensor:
        """Returns the Gaussians' rotations as quaternions (N, 4)."""
        return torch.nn.functional.normalize(self._rotations)

    @property
    def raw_rotations(self) -> torch.Tensor:
        """Returns the Gaussians' rotations as unnormalized quaternions (N, 4)."""
        return self._rotations

    @property
    def opacities(self) -> torch.Tensor:
        """Returns the Gaussians' opacities (N, 1)."""
        opacities = self._opacities.sigmoid()
        if self.use_original_3d_filter:
            scales_square = self._scales.exp().square()
            det1 = scales_square.prod(dim=1)
            scales_after_square = scales_square + self._filter_3d
            det2 = scales_after_square.prod(dim=1)
            coef = torch.sqrt(det1 / det2)
            opacities = opacities * coef[..., None]
        return opacities

    @property
    def raw_opacities(self) -> torch.Tensor:
        """Returns the Gaussians' unactivated opacities (N, 1)."""
        raw_opacities = self._opacities
        if self.use_original_3d_filter:
            scales_square = self._scales.exp().square()
            det1 = scales_square.prod(dim=1)
            scales_after_square = scales_square + self._filter_3d
            det2 = scales_after_square.prod(dim=1)
            coef = torch.sqrt(det1 / det2)
            opacities = raw_opacities.sigmoid() * coef[..., None]
            raw_opacities = opacities.logit(eps=1e-6)
        return raw_opacities

    @property
    def confidences(self) -> torch.Tensor | None:
        """Returns the Gaussians' confidences (N, 1), if available."""
        return self._confidences.exp() if self._confidences is not None else None

    @property
    def raw_appearance_parameters(self) -> dict[str, torch.Tensor]:
        """Returns the raw appearance parameters for the fused rasterizer kernels."""
        return self.appearance.raw_parameters

    def precomputed_colors(self, view: View, render_base: bool = True, render_residual: bool = True) -> dict[str, torch.Tensor]:
        """Computes the primitive colors outside the rasterizer (reference/debug path)."""
        return self.appearance.precomputed_colors(self._means, view, render_base, render_residual)

    @property
    def densification_info(self) -> torch.Tensor:
        """Returns the current densification info buffers (2 or 3, N): [visibility count, grad, (absgrad)]."""
        return self._densification_info

    @property
    def relocation_scores(self) -> torch.Tensor:
        """Returns every Gaussian's largest impact since the last relocation (N,), inf if placed since then."""
        return self._relocation_scores

    @property
    def structural_errors(self) -> torch.Tensor:
        """Returns the structural error every Gaussian contributed to since the last densification step (N,)."""
        return self._structural_errors

    @property
    def covariances(self) -> torch.Tensor:
        """Returns the Gaussians' covariance matrices (N, 3, 3)."""
        R = quaternion_to_rotation_matrix(self.rotations, normalize=False)
        S = torch.diag_embed(self.scales)
        RS = R @ S
        return RS @ RS.transpose(-2, -1)

    def opacity_regularization_loss(self) -> torch.Tensor:
        """Encourages the Gaussians' opacities to be small."""
        return self.opacities.mean()

    def scale_regularization_loss(self) -> torch.Tensor:
        """Encourages the Gaussians' scales to be small."""
        return self.scales.mean()

    def increase_appearance_degree(self) -> None:
        """Increases the used appearance degree."""
        self.appearance.increase_degree()

    def setup_3d_filter(self, filter_config: Framework.ConfigParameterList, dataset: 'BaseDataset') -> None:
        """Sets up a 3D filter (see https://arxiv.org/abs/2311.16493)."""
        if filter_config.ORIGINAL_FORMULATION:
            self.use_original_3d_filter = True
            Logger.log_info(f'using mip-splatting 3d filter with variance {filter_config.FILTER_VARIANCE}')
        else:
            self.use_optimized_3d_filter = True
            Logger.log_info(f'using optimized 3d filter with variance {filter_config.FILTER_VARIANCE}')
        max_focal = 1e-12
        for view in dataset:
            if not isinstance(view.camera, PerspectiveCamera):
                raise Framework.ModelError('3d filter only supports perspective cameras')
            if view.camera.distortion is not None:
                Logger.log_warning('3d filter ignores all distortion parameters')
            max_focal = max(max_focal, max(view.camera.focal_x, view.camera.focal_y))
        # assume max_focal is focal length of the highest resolution camera
        self.distance2filter = math.sqrt(filter_config.FILTER_VARIANCE) / max_focal
        self.compute_3d_filter(dataset)

    def compute_3d_filter(self, dataset: 'BaseDataset', clipping_tolerance: float = 0.15) -> None:
        """Computes the 3D filter."""
        positions = self.means
        filter_3d = torch.full((positions.shape[0], 1), fill_value=torch.finfo(torch.float32).max, device=positions.device, dtype=torch.float32)
        visibility_mask = torch.zeros((positions.shape[0], 1), device=positions.device, dtype=torch.bool)
        for view in dataset:
            if not isinstance(view.camera, PerspectiveCamera):
                raise Framework.ModelError('3d filter only supports perspective cameras')
            if view.camera.distortion is not None:
                Logger.log_warning('3d filter ignores all distortion parameters')
            update_3d_filter(
                positions,
                view.w2c,
                filter_3d,
                visibility_mask,
                view.camera.width,
                view.camera.height,
                view.camera.focal_x,
                view.camera.focal_y,
                view.camera.center_x,
                view.camera.center_y,
                view.camera.near_plane,
                view.camera.far_plane,
                clipping_tolerance,
                self.distance2filter,
            )
        filter_3d_max = filter_3d[visibility_mask].max()
        filter_3d = torch.where(visibility_mask, filter_3d, filter_3d_max, out=filter_3d)
        if self.use_original_3d_filter:
            filter_3d = filter_3d.square()  # original implementation always needs this in squared form
        elif self.use_optimized_3d_filter:
            filter_3d = filter_3d.log()  # optimized implementation uses this to directly clamp scales in logspace
        self._filter_3d = filter_3d

    def initialize_from_point_cloud(self, point_cloud: GaussianPointCloud) -> None:
        """Initializes the model from a point cloud."""
        # initial means
        means = point_cloud.positions.cuda()
        n_initial_gaussians = means.shape[0]
        Logger.log_info(f'number of Gaussians at initialization: {n_initial_gaussians:,}')
        # initial scales, rotations, and opacities
        scales = point_cloud.scales.cuda().log()
        rotations = point_cloud.rotations.cuda()
        opacities = point_cloud.opacities.cuda().logit(eps=1e-6)
        # initial appearance parameters
        self.appearance.initialize_parameters(n_initial_gaussians, point_cloud.colors)
        # setup parameters
        self._means = torch.nn.Parameter(means.contiguous())
        self._scales = torch.nn.Parameter(scales.contiguous())
        self._rotations = torch.nn.Parameter(rotations.contiguous())
        self._opacities = torch.nn.Parameter(opacities.contiguous())

    def training_setup(self, training_wrapper, training_cameras_extent: float) -> None:
        """Sets up the optimizer."""
        self.percent_dense = training_wrapper.ADC.PERCENT_DENSE
        self.late_decay = training_wrapper.OPTIMIZER.LATE_COSINE_DECAY
        self.num_iterations = training_wrapper.NUM_ITERATIONS
        self.training_cameras_extent = training_cameras_extent

        param_groups = [
            {'params': [self._means], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_INIT * self.training_cameras_extent, 'name': 'means'},
            {'params': [self._scales], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_SCALES, 'name': 'scales'},
            {'params': [self._rotations], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_ROTATIONS, 'name': 'rotations'},
            {'params': [self._opacities], 'lr': training_wrapper.OPTIMIZER.LEARNING_RATE_OPACITIES, 'name': 'opacities'},
        ]

        if training_wrapper.DENSIFICATION_MODE == 'confidence':
            # confidences in log space
            self._confidences = torch.nn.Parameter(torch.zeros_like(self._opacities))
            param_groups.append({'params': [self._confidences], 'lr': 0.00025, 'name': 'confidences'})
        if training_wrapper.DENSIFICATION_MODE in ('evil', 'confidence'):
            # placement iterations of the Gaussians awaiting color initialization (-1 otherwise)
            self._color_init_iterations = torch.full((self._means.shape[0],), -1, dtype=torch.int32, device='cuda')

        self.optimizer = FusedAdam(param_groups, lr=0.0, eps=1e-15)
        self.lr_means_scheduler = LRDecayPolicy(
            lr_init=training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_INIT * self.training_cameras_extent,
            lr_final=training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_FINAL * self.training_cameras_extent,
            max_steps=training_wrapper.OPTIMIZER.LEARNING_RATE_MEANS_MAX_STEPS
        )
        self.appearance.setup_optimizer(training_wrapper.OPTIMIZER)

    def update_learning_rate(self, iteration: int) -> None:
        """Computes the current learning rates for the given iteration."""
        self.lr_means = self.lr_means_scheduler(iteration)
        # late cosine decay of all other learning rates: removes the late random walk of the parameters with a constant lr
        progress = min(max((iteration - self.late_decay.START_ITERATION) / max(self.num_iterations - self.late_decay.START_ITERATION, 1), 0.0), 1.0)
        factor = self.late_decay.FINAL_FACTOR + (1.0 - self.late_decay.FINAL_FACTOR) * 0.5 * (1.0 + math.cos(math.pi * progress))
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.lr_means if param_group['name'] == 'means' else param_group.setdefault('base_lr', param_group['lr']) * factor
        self.appearance.update_learning_rate(iteration, factor)

    def optimizer_step(self) -> None:
        """Performs an optimizer step on all Gaussian parameters."""
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.appearance.optimizer_step()

    @torch.no_grad()
    def update_parameter_ema(self, decay: float) -> None:
        """Updates the exponential moving average of all Gaussian parameters (requires a fixed number of Gaussians)."""
        params = [param_group['params'][0].detach() for param_group in self.optimizer.param_groups + self.appearance.optimizer.param_groups]
        if self.parameter_ema is None:
            self.parameter_ema = [param.clone() for param in params]
        else:
            torch._foreach_lerp_(self.parameter_ema, params, 1.0 - decay)

    @torch.no_grad()
    def apply_parameter_ema(self) -> None:
        """Replaces all Gaussian parameters by their exponential moving average."""
        if self.parameter_ema is None:
            return
        params = [param_group['params'][0] for param_group in self.optimizer.param_groups + self.appearance.optimizer.param_groups]
        for param, average in zip(params, self.parameter_ema):
            param.copy_(average)
        self.parameter_ema = None
        self.post_optimizer_step(inject_noise=False)

    def reset_opacities(self) -> None:
        """Resets the opacities to a fixed value."""
        opacities_new = self._opacities.clamp_max(-4.595119953155518)  # sigmoid(-4.595119953155518) = 0.01
        if self.use_original_3d_filter:
            # make sure that the current 3d filter has the same effect on the new opacities
            scales_square = self._scales.exp().square()
            det1 = scales_square.prod(dim=1)
            scales_after_square = scales_square + self._filter_3d
            det2 = scales_after_square.prod(dim=1)
            coef = torch.sqrt(det1 / det2)
            opacities_new = (opacities_new.sigmoid() / coef[..., None]).logit(eps=1e-6)
        replace_param_group_data(self.optimizer, opacities_new, 'opacities')

    def _assign_parameters(self, param_groups: dict[str, torch.nn.Parameter]) -> None:
        """Assign the given Gaussian parameters."""
        self._means = param_groups['means']
        self._scales = param_groups['scales']
        self._rotations = param_groups['rotations']
        self._opacities = param_groups['opacities']
        if 'confidences' in param_groups:
            self._confidences = param_groups['confidences']

    def prune(self, prune_mask: torch.Tensor) -> None:
        """Prunes Gaussians that are not visible or too large."""
        valid_mask = ~prune_mask
        self._assign_parameters(prune_param_groups(self.optimizer, valid_mask))
        self.appearance.prune_parameters(valid_mask)

        if self._densification_info is not None:
            self._densification_info = self._densification_info[:, valid_mask].contiguous()
        if self._relocation_scores is not None:
            self._relocation_scores = self._relocation_scores[valid_mask].contiguous()
        if self._structural_errors is not None:
            self._structural_errors = self._structural_errors[valid_mask].contiguous()
        if self._color_init_iterations is not None:
            self._color_init_iterations = self._color_init_iterations[valid_mask].contiguous()
            self._color_init_candidates = None
        if self._filter_3d is not None:
            self._filter_3d = self._filter_3d[valid_mask].contiguous()

    def sort(self, ordering: torch.Tensor) -> None:
        """Applies the given ordering to the Gaussians."""
        self._assign_parameters(sort_param_groups(self.optimizer, ordering))
        self.appearance.sort_parameters(ordering)

        if self._densification_info is not None:
            self._densification_info = self._densification_info[:, ordering].contiguous()
        if self._relocation_scores is not None:
            self._relocation_scores = self._relocation_scores[ordering].contiguous()
        if self._structural_errors is not None:
            self._structural_errors = self._structural_errors[ordering].contiguous()
        if self._color_init_iterations is not None:
            self._color_init_iterations = self._color_init_iterations[ordering].contiguous()
            self._color_init_candidates = None
        if self._filter_3d is not None:
            self._filter_3d = self._filter_3d[ordering].contiguous()

    def reset_relocation_scores(self) -> None:
        """Resets the relocation scores to zero."""
        self._relocation_scores = torch.zeros(self._means.shape[0], dtype=torch.float32, device='cuda')

    def reset_densification_info(self, use_abs_grad: bool) -> None:
        """Resets the densification info buffers to zero."""
        n_rows = 3 if use_abs_grad else 2
        self._densification_info = torch.zeros((n_rows, self._means.shape[0]), dtype=torch.float32, device='cuda')

    def reset_structural_errors(self) -> None:
        """Resets the structural errors to zero."""
        self._structural_errors = torch.zeros(self._means.shape[0], dtype=torch.float32, device='cuda')

    def adaptive_density_control(self, grad_threshold: float, min_opacity: float, prune_large_gaussians: bool) -> None:
        """Densify Gaussians and prune those that are not visible or too large."""
        denominator = self.densification_info[0].clamp_min(1.0)
        densification_mask = self.densification_info[1] >= grad_threshold * denominator
        if self.densification_info.shape[0] == 3:
            # absolute gradient densification from AbsGS using the selection strategy of Gaussian Opacity Fields
            n_selected = densification_mask.sum().item()
            if n_selected > 0:
                grads_abs = self.densification_info[2] / denominator
                abs_grad_threshold = grads_abs.kthvalue(grads_abs.shape[0] - n_selected + 1).values
                densification_mask |= grads_abs >= abs_grad_threshold
        is_small = torch.max(self._scales, dim=1).values <= math.log(self.percent_dense * self.training_cameras_extent)

        # duplicate small gaussians
        duplicate_mask = densification_mask & is_small
        n_new_gaussians_duplicate = duplicate_mask.sum().item()
        duplicated_means = self._means[duplicate_mask]
        duplicated_scales = self._scales[duplicate_mask]
        duplicated_rotations = self._rotations[duplicate_mask]
        duplicated_opacities = self._opacities[duplicate_mask]
        duplicated_appearance = self.appearance.select_parameters(duplicate_mask)

        # split large gaussians
        split_mask = densification_mask & ~is_small
        n_new_gaussians_split = 2 * split_mask.sum().item()
        split_scales = self._scales[split_mask].exp().expand(2, -1, -1).flatten(end_dim=1)
        split_rotations = self._rotations[split_mask].expand(2, -1, -1).flatten(end_dim=1)
        offsets = (quaternion_to_rotation_matrix(split_rotations) @ (split_scales * torch.randn_like(split_scales))[..., None])[..., 0]
        split_means = self._means[split_mask].expand(2, -1, -1).flatten(end_dim=1) + offsets
        split_scales = split_scales.mul(0.625).log()  # 1 / 1.6 = 0.625
        split_opacities = self._opacities[split_mask].expand(2, -1, -1).flatten(end_dim=1)
        split_appearance = self.appearance.select_parameters(split_mask, n_copies=2)

        # incorporate
        n_new_gaussians = n_new_gaussians_duplicate + n_new_gaussians_split
        self._assign_parameters(extend_param_groups(self.optimizer, {
            'means': torch.cat([duplicated_means, split_means]),
            'scales': torch.cat([duplicated_scales, split_scales]),
            'rotations': torch.cat([duplicated_rotations, split_rotations]),
            'opacities': torch.cat([duplicated_opacities, split_opacities]),
        }))
        self.appearance.extend_parameters(duplicated_appearance, split_appearance)

        # if they were set, densification info and 3d filter are now no longer valid
        self._densification_info = None
        self._filter_3d = None

        # prune
        prune_mask = torch.cat([split_mask, torch.zeros(n_new_gaussians, dtype=torch.bool, device='cuda')])
        prune_mask |= self._opacities.flatten() < math.log(min_opacity / (1 - min_opacity))
        prune_mask |= self._rotations.mul(self._rotations).sum(dim=1) < 1e-8
        if prune_large_gaussians:
            prune_mask |= self._scales.max(dim=1).values > math.log(0.1 * self.training_cameras_extent)
        self.prune(prune_mask)

    def mcmc_densification(self, min_opacity: float, cap_max: int) -> None:
        """Relocates low-opacity/degenerate Gaussians and adds new ones up to a cap."""
        # relocate
        dead_mask = self.raw_opacities.flatten() <= math.log(min_opacity / (1 - min_opacity))
        dead_mask |= self._rotations.mul(self._rotations).sum(dim=1) < 1e-8
        n_dead_gaussians = dead_mask.sum().item()
        if n_dead_gaussians > 0:
            # sample existing Gaussians to copy to the dead ones, with probability proportional to opacity
            dead_indices = torch.where(dead_mask)[0]
            alive_indices = torch.where(~dead_mask)[0]
            opacities = self.opacities.flatten()
            sampled_indices = multinomial(opacities[alive_indices], n_dead_gaussians)
            sampled_indices = alive_indices[sampled_indices]

            # compute the adjusted opacities and scales
            _, inverse, counts_per_unique = sampled_indices.unique(sorted=False, return_inverse=True, return_counts=True)
            counts = counts_per_unique[inverse] + 1  # +1 for the original Gaussian
            adjusted_opacities, adjusted_scales = relocation_adjustment(
                opacities[sampled_indices],
                self.raw_scales[sampled_indices].exp(),
                counts,
            )
            if self.use_original_3d_filter:
                filter_3d = self._filter_3d[sampled_indices]
                adjusted_scales_square = adjusted_scales.square() - filter_3d
                adjusted_scales_square = torch.where(adjusted_scales_square > 0, adjusted_scales_square, self._scales[sampled_indices].exp().square())
                adjusted_opacities = adjusted_opacities / (adjusted_scales_square / (adjusted_scales_square + filter_3d)).prod(dim=1).sqrt()[:, None]
                adjusted_scales = adjusted_scales_square.sqrt()
                self._filter_3d[dead_indices] = filter_3d  # required for adding new Gaussians below
            adjusted_opacities = adjusted_opacities.clamp(min_opacity, 1.0 - torch.finfo(torch.float32).eps).logit()
            adjusted_scales = adjusted_scales.log()

            # update existing sampled Gaussians
            self._opacities[sampled_indices] = adjusted_opacities
            self._scales[sampled_indices] = adjusted_scales

            # copy sampled Gaussians to the dead ones
            self._means[dead_indices] = self._means[sampled_indices]
            self._scales[dead_indices] = adjusted_scales
            self._rotations[dead_indices] = self._rotations[sampled_indices]
            self._opacities[dead_indices] = adjusted_opacities
            self.appearance.copy_parameters(dead_indices, sampled_indices)

            # reset optimizer state for the sampled Gaussians
            reset_state(self.optimizer, indices=sampled_indices)
            self.appearance.reset_optimizer_state(sampled_indices)

            # if it was set, densification info is now no longer valid
            self._densification_info = None

        # add new Gaussians
        current_n_points = self._means.shape[0]
        n_target = min(cap_max, int(1.05 * current_n_points))
        n_added_gaussians = max(0, n_target - current_n_points)
        if n_added_gaussians > 0:
            # sample existing Gaussians to duplicate, with probability proportional to opacity
            opacities = self.opacities.flatten()
            sampled_indices = multinomial(opacities, n_added_gaussians)

            # compute the adjusted opacities and scales
            _, inverse, counts_per_unique = sampled_indices.unique(sorted=False, return_inverse=True, return_counts=True)
            counts = counts_per_unique[inverse] + 1  # +1 for the original Gaussian
            adjusted_opacities, adjusted_scales = relocation_adjustment(
                opacities[sampled_indices],
                self.raw_scales[sampled_indices].exp(),
                counts,
            )
            if self.use_original_3d_filter:
                filter_3d = self._filter_3d[sampled_indices]
                adjusted_scales_square = adjusted_scales.square() - filter_3d
                adjusted_scales_square = torch.where(adjusted_scales_square > 0, adjusted_scales_square, self._scales[sampled_indices].exp().square())
                adjusted_opacities = adjusted_opacities / (adjusted_scales_square / (adjusted_scales_square + filter_3d)).prod(dim=1).sqrt()[:, None]
                adjusted_scales = adjusted_scales_square.sqrt()
            adjusted_opacities = adjusted_opacities.clamp(min_opacity, 1.0 - torch.finfo(torch.float32).eps).logit()
            adjusted_scales = adjusted_scales.log()

            # update existing sampled Gaussians
            self._opacities[sampled_indices] = adjusted_opacities
            self._scales[sampled_indices] = adjusted_scales

            # add new Gaussians by duplicating the sampled ones
            sampled_appearance = self.appearance.select_parameters(sampled_indices)
            self._assign_parameters(extend_param_groups(self.optimizer, {
                'means': self._means[sampled_indices],
                'scales': adjusted_scales,
                'rotations': self._rotations[sampled_indices],
                'opacities': adjusted_opacities,
            }))
            self.appearance.extend_parameters(sampled_appearance)

            # reset optimizer state for the sampled Gaussians
            reset_state(self.optimizer, indices=sampled_indices)
            self.appearance.reset_optimizer_state(sampled_indices)

            # if they were set, densification info and 3d filter are now no longer valid
            self._densification_info = None
            self._filter_3d = None

    def evil_densification(self, min_opacity: float, cap_max: int, iteration: int, relocate: bool) -> None:
        """Relocation densification with the rendered error volume every Gaussian contributed to as the error signal."""
        self.relocation_densification(self._structural_errors, self._structural_errors, min_opacity, cap_max, iteration, relocate)

    def confidence_densification(self, min_opacity: float, cap_max: int, iteration: int, relocate: bool) -> None:
        """Relocation densification with the inverse confidence as the error signal and the structural error as the secondary one (Hofer et al.,
        https://arxiv.org/abs/2610.13541)."""
        self.relocation_densification(-self._confidences[:, 0], self._structural_errors, min_opacity, cap_max, iteration, relocate)

    def relocation_densification(self, errors: torch.Tensor, secondary_errors: torch.Tensor, min_opacity: float, cap_max: int, iteration: int, relocate: bool) -> None:
        """Relocates the lowest-impact Gaussians and adds new ones up to a cap, copying mostly high-gradient Gaussians with large errors."""
        # relocate
        n_gaussians = self._means.shape[0]
        dead_mask = torch.zeros(n_gaussians, dtype=torch.bool, device='cuda')
        if relocate:
            # the 10 % with the lowest impact (until 5k only those that never contributed, fading out after 10k)
            share = 0.1 if iteration < 10_000 else 0.1 * math.exp(-0.5 * ((iteration - 10_000) / 5_000) ** 2)
            n_relocated = int(share * n_gaussians)
            if iteration < 5_000:
                n_relocated = min(n_relocated, (self._relocation_scores == 0.0).sum().item())
            if n_relocated > 0:
                dead_mask[torch.topk(self._relocation_scores, n_relocated, largest=False, sorted=False).indices] = True
            self.reset_relocation_scores()
        n_dead_gaussians = dead_mask.sum().item()

        # refill the dead Gaussians and add new ones up to the cap
        n_target = min(cap_max, int(1.05 * n_gaussians))
        n_added_gaussians = max(0, n_target - n_gaussians)
        n_sampled = n_dead_gaussians + n_added_gaussians
        if n_sampled > 0:
            # sample existing Gaussians to copy: 80 % by gradient rank (increasingly weighted by error rank until 5k),
            # 20 % by secondary error; faint Gaussians and those awaiting color initialization are skipped
            dead_indices = torch.where(dead_mask)[0]
            alive_indices = torch.where(~dead_mask)[0]
            n_alive = alive_indices.shape[0]
            normalized_ranks = torch.arange(n_alive, dtype=torch.float32, device='cuda') / (n_alive - 1)
            grads = self._densification_info[2, alive_indices] / self._densification_info[0, alive_indices].clamp_min(1.0)
            grad_ranks = torch.empty_like(grads).scatter_(0, grads.argsort(), normalized_ranks)
            errors = errors[alive_indices]
            error_ranks = torch.searchsorted(errors.sort().values, errors).float() / (n_alive - 1)  # equal errors share the lowest rank
            error_weight = min(iteration / 5_000, 1.0)
            weights = grad_ranks * ((1.0 - error_weight) + error_weight * (0.2 + error_ranks))
            opacities = self.opacities.flatten()
            faint_or_pending = (opacities[alive_indices] <= min_opacity) | (self._color_init_iterations[alive_indices] >= 0)
            weights[faint_or_pending] = 0.0
            if weights.sum() <= 0.0:
                weights = torch.ones_like(weights)
            secondary_errors = secondary_errors[alive_indices].masked_fill(faint_or_pending, 0.0)
            n_secondary_samples = int(0.2 * n_sampled) if secondary_errors.sum() > 0.0 else 0
            sampled_indices = alive_indices[torch.cat([
                multinomial(secondary_errors, n_secondary_samples),
                multinomial(weights, n_sampled - n_secondary_samples),
            ])]

            # compute the adjusted opacities and scales
            _, inverse, counts_per_unique = sampled_indices.unique(sorted=False, return_inverse=True, return_counts=True)
            counts = counts_per_unique[inverse] + 1  # +1 for the original Gaussian
            adjusted_opacities, adjusted_scales = relocation_adjustment(
                opacities[sampled_indices],
                self._scales[sampled_indices].exp(),
                counts,
            )
            adjusted_opacities = adjusted_opacities.clamp(min_opacity, 1.0 - torch.finfo(torch.float32).eps).logit()

            # sample the positions of the copies within the adjusted Gaussians
            offsets = (quaternion_to_rotation_matrix(self._rotations[sampled_indices]) @ (adjusted_scales * torch.randn_like(adjusted_scales))[..., None])[..., 0]
            new_means = self._means[sampled_indices] + offsets
            adjusted_scales = adjusted_scales.log()

            # update existing sampled Gaussians
            self._opacities[sampled_indices] = adjusted_opacities
            self._scales[sampled_indices] = adjusted_scales

            # copy the first sampled Gaussians to the dead ones
            relocated_sources = sampled_indices[:n_dead_gaussians]
            self._means[dead_indices] = new_means[:n_dead_gaussians]
            self._scales[dead_indices] = adjusted_scales[:n_dead_gaussians]
            self._rotations[dead_indices] = self._rotations[relocated_sources]
            self._opacities[dead_indices] = adjusted_opacities[:n_dead_gaussians]
            if self._confidences is not None:
                self._confidences[dead_indices] = self._confidences[relocated_sources]
            self.appearance.copy_parameters(dead_indices, relocated_sources)

            # add new Gaussians by duplicating the remaining sampled ones
            added_sources = sampled_indices[n_dead_gaussians:]
            added_appearance = self.appearance.select_parameters(added_sources)
            extension = {
                'means': new_means[n_dead_gaussians:],
                'scales': adjusted_scales[n_dead_gaussians:],
                'rotations': self._rotations[added_sources],
                'opacities': adjusted_opacities[n_dead_gaussians:],
            }
            if self._confidences is not None:
                extension['confidences'] = self._confidences[added_sources]
            self._assign_parameters(extend_param_groups(self.optimizer, extension))
            self.appearance.extend_parameters(added_appearance)

            # reset optimizer state for the sampled Gaussians
            reset_state(self.optimizer, indices=sampled_indices)
            self.appearance.reset_optimizer_state(sampled_indices)

            # exempt sampled Gaussians and their copies from the next relocation
            self._relocation_scores[torch.cat([sampled_indices, dead_indices])] = float('inf')
            self._relocation_scores = torch.cat([self._relocation_scores, torch.full((n_added_gaussians,), float('inf'), dtype=torch.float32, device='cuda')])
            # relocated Gaussians await color initialization, added ones get a single attempt
            self._color_init_iterations[dead_indices] = iteration
            self._color_init_iterations = torch.cat([self._color_init_iterations, torch.zeros(n_added_gaussians, dtype=torch.int32, device='cuda')])
            self._color_init_candidates = None
            self._filter_3d = None

        # densification info and structural errors are now no longer valid
        self.reset_densification_info(use_abs_grad=True)
        self.reset_structural_errors()

    def color_init_candidates(self) -> torch.Tensor:
        """Returns the indices of the Gaussians that may await color initialization (cached until the next densification or sorting)."""
        if self._color_init_candidates is None:
            self._color_init_candidates = torch.where(self._color_init_iterations >= 0)[0]
        return self._color_init_candidates

    @torch.no_grad()
    def initialize_colors(self, view: View, rgb_gt: torch.Tensor, iteration: int, candidates: torch.Tensor, visibility_counts: torch.Tensor, n_iterations: int) -> None:
        """Sets the base colors of pending Gaussians seen small and in front of the camera to the ground truth colors at their projected centers."""
        if candidates.shape[0] == 0:
            return
        camera = view.camera
        placement_iterations = self._color_init_iterations[candidates]
        positions_view = self._means[candidates] @ view.w2c[:3, :3].T + view.w2c[:3, 3]
        depths = positions_view[:, 2]
        x = positions_view[:, 0] / depths * camera.focal_x + camera.center_x
        y = positions_view[:, 1] / depths * camera.focal_y + camera.center_y
        radii = camera.focal_x * self._scales[candidates].amax(dim=1).exp() / depths
        initialize = (placement_iterations >= 0) & (self._densification_info[0, candidates] > visibility_counts) & (depths > 0.2) \
            & (x >= 0.0) & (x <= camera.width) & (y >= 0.0) & (y <= camera.height) & (radii < 16.0)
        grid = torch.stack([x / camera.width * 2.0 - 1.0, y / camera.height * 2.0 - 1.0], dim=-1)
        rgbs = torch.nn.functional.grid_sample(rgb_gt[None], grid[None, None], mode='bilinear', align_corners=False)[0, :, 0].T
        self.appearance.initialize_colors(candidates, initialize, self._means, view.position, rgbs)
        expired = initialize | (iteration - placement_iterations >= n_iterations)
        self._color_init_iterations[candidates] = placement_iterations.masked_fill(expired, -1)

    def apply_morton_ordering(self) -> None:
        """Applies Morton ordering to the Gaussians."""
        morton_encoding = morton_encode(self._means.data)
        order = torch.argsort(morton_encoding)
        self.sort(order)

    def importance_pruning(self, scores: torch.Tensor, pruning_ratio: float) -> None:
        """Prunes the given percentage of Gaussians with the lowest importance score (from Speedy-Splat)."""
        k = int(pruning_ratio * (scores.numel() - 1)) + 1  # kthvalue is 1-based
        threshold = torch.kthvalue(scores, k).values
        prune_mask = scores <= threshold
        self.prune(prune_mask)

    @torch.no_grad()
    def post_optimizer_step(self, inject_noise: bool) -> None:
        """Applies modifications to the Gaussians after every optimizer step."""
        if self.use_optimized_3d_filter:
            self._scales.clamp_min_(self._filter_3d)
        if inject_noise:
            add_noise(self.raw_scales, self.raw_rotations, self.raw_opacities, self._means, 5e5 * self.lr_means)

    @torch.no_grad()
    def training_cleanup(self, min_opacity: float) -> int:
        """Cleans the model after training."""
        # bake 3d filter if used
        if self.use_optimized_3d_filter:
            # nothing to do, already baked in
            self.use_optimized_3d_filter = False
        elif self.use_original_3d_filter:
            # the 3d filter must be baked into the opacities before the scales to get the correct result
            self._opacities.data = self.raw_opacities
            self._scales.data = self.raw_scales
            self.use_original_3d_filter = False
        self._filter_3d = None

        # densification info and relocation state no longer needed
        self._densification_info = None
        self._relocation_scores = None
        self._structural_errors = None
        self._color_init_iterations = None
        self._color_init_candidates = None

        # prune low-opacity and degenerate Gaussians
        prune_mask = self.opacities.flatten() < min_opacity
        prune_mask |= self._rotations.mul(self._rotations).sum(dim=1) < 1e-8
        self.prune(prune_mask)

        # sort by morton code
        self.apply_morton_ordering()

        # clear any leftover gradients and delete the optimizers
        self.optimizer.zero_grad()
        self.optimizer = None
        self.appearance.teardown_optimizer()

        return self.means.shape[0]

    @torch.no_grad()
    def as_ply_dict(self) -> dict[str, np.ndarray]:
        """Returns the model as a ply-compatible dictionary using structured numpy arrays."""
        if self.means.shape[0] == 0:
            return {}

        # construct attributes
        means = self.means.detach().contiguous().cpu().numpy()
        appearance_attributes, appearance_attribute_names = self.appearance.ply_attributes()
        opacities = self.raw_opacities.detach().contiguous().cpu().numpy()  # most viewers expect unactivated opacities
        scales = self.raw_scales.detach().contiguous().cpu().numpy()  # most viewers expect unactivated scales
        rotations = self.rotations.detach().contiguous().cpu().numpy()
        attributes = np.concatenate((means, appearance_attributes, opacities, scales, rotations), axis=1)

        # construct structured array
        attribute_names = (
              ['x', 'y', 'z']                         # 3d mean
            + appearance_attribute_names              # appearance model parameters
            + ['opacity']                             # opacity (pre-activation)
            + ['scale_0', 'scale_1', 'scale_2']       # 3d scale (pre-activation)
            + ['rot_0', 'rot_1', 'rot_2', 'rot_3']    # rotation quaternion
        )
        dtype = 'f4'  # store all attributes as float32 for compatibility
        full_dtype = [(attribute_name, dtype) for attribute_name in attribute_names]
        vertices = np.empty(means.shape[0], dtype=full_dtype)

        # insert attributes into structured array
        vertices[:] = list(map(tuple, attributes))

        return {'vertex': vertices}


TRUNCATION_VARIANCE_3DGS = -2 * math.log(1 / 255)  # roughly 11.083
TRUNCATION_SIGMA_3DGS = math.sqrt(TRUNCATION_VARIANCE_3DGS)  # roughly 3.329


def max_cutoff_sq(density_falloff: DensityFalloff) -> float:
    """Returns the squared radius of the primitive's extent in units of its scales (ModeTraits<MODE>::max_cutoff_sq)."""
    match density_falloff:
        case DensityFalloff.CONSTANT:
            return 1.0
        case DensityFalloff.GAUSSIAN:
            return TRUNCATION_VARIANCE_3DGS
        case DensityFalloff.EPANECHNIKOV:
            return 7.0


def reference_length_factor(density_falloff: DensityFalloff) -> float:
    """Returns the reference intersection length in units of the largest scale (ModeTraits<MODE>::reference_length_factor)."""
    match density_falloff:
        case DensityFalloff.CONSTANT:
            return 2.0
        case DensityFalloff.GAUSSIAN:
            return math.sqrt(2.0 * math.pi) * math.erf(math.sqrt(0.5 * TRUNCATION_VARIANCE_3DGS))
        case DensityFalloff.EPANECHNIKOV:
            return 4.0 / 3.0 * math.sqrt(7.0)


def get_reference_length(scales: torch.Tensor, density_falloff: DensityFalloff) -> torch.Tensor:
    """Returns the length of the reference intersection along the largest axis: the diameter for constant density, the central line integral otherwise."""
    return torch.max(scales, dim=-1, keepdim=True).values.mul(reference_length_factor(density_falloff))


def volume_factor(density_falloff: DensityFalloff) -> float:
    """Returns the integral of the unit-peak falloff over space in units of the product of the scales, i.e., mass per peak density."""
    c2 = max_cutoff_sq(density_falloff)
    match density_falloff:
        case DensityFalloff.CONSTANT:
            return 4.0 / 3.0 * math.pi
        case DensityFalloff.GAUSSIAN:  # (2 pi)^1.5 times the chi-squared (3 dof) probability of the cutoff ellipsoid
            return (2.0 * math.pi) ** 1.5 * (math.erf(math.sqrt(0.5 * c2)) - math.sqrt(2.0 * c2 / math.pi) * math.exp(-0.5 * c2))
        case DensityFalloff.EPANECHNIKOV:  # integral of 1 - r^2 / c2 over the ball of radius sqrt(c2)
            return 8.0 / 15.0 * math.pi * c2 ** 1.5


class ErrorVolume(torch.nn.Module):
    """Stores the error volume as a set of 3D ellipsoids with constant, Gaussian, or Epanechnikov density (the primitives of LagrangianCT)."""

    def __init__(self, error_volume_config: Framework.ConfigParameterList) -> None:
        super().__init__()
        match error_volume_config.DENSITY_FALLOFF:
            case 'constant':
                self.density_falloff = DensityFalloff.CONSTANT
            case 'gaussian':
                self.density_falloff = DensityFalloff.GAUSSIAN
            case 'epanechnikov':
                self.density_falloff = DensityFalloff.EPANECHNIKOV
            case _:
                raise Framework.ModelError(f'unknown density falloff: {error_volume_config.DENSITY_FALLOFF} (supported: constant, gaussian, epanechnikov)')
        self.register_parameter('_means', None)
        self.register_parameter('_scales', None)
        self.register_parameter('_rotations', None)
        self.register_parameter('_densities', None)
        self.optimizer = None
        self.training_cameras_extent = 1.0
        self.lr_means = 0.0
        self.lr_schedulers = {}
        self.max_raw_density = 20.0  # guards against overflow
        self.max_raw_scale = None  # optional upper bound for the scales (raw space)
        self._filter_3d = None  # optional lower bound for the scales (raw space), see compute_3d_filter
        self._densification_info = None  # (3, N): number of renderings each primitive appeared in, its rendered optical depth summed over pixels, position gradient norm
        self._relocation_scores = None  # (N,): optical depth per rendering since the last relocation (confidence densification), inf if placed since then

    @property
    def means(self) -> torch.Tensor:
        """Returns the primitives' means (N, 3)."""
        return self._means

    @property
    def scales(self) -> torch.Tensor:
        """Returns the primitives' scales (N, 3)."""
        return self._scales.exp()

    @property
    def raw_scales(self) -> torch.Tensor:
        """Returns the primitives' unactivated scales (N, 3)."""
        return self._scales

    @property
    def rotations(self) -> torch.Tensor:
        """Returns the primitives' rotations as quaternions (N, 4)."""
        return torch.nn.functional.normalize(self._rotations)

    @property
    def raw_rotations(self) -> torch.Tensor:
        """Returns the primitives' rotations as unnormalized quaternions (N, 4)."""
        return self._rotations

    @property
    def densities(self) -> torch.Tensor:
        """Returns the primitives' densities (N, 1)."""
        return self._densities.exp()

    @property
    def raw_densities(self) -> torch.Tensor:
        """Returns the primitives' unactivated densities (N, 1)."""
        return self._densities

    @property
    def opacities(self) -> torch.Tensor:
        """Returns the primitives' opacities (N, 1), i.e., the opacity of the reference intersection."""
        return -torch.expm1(-self.densities * get_reference_length(self.scales.detach(), self.density_falloff))

    @property
    def masses(self) -> torch.Tensor:
        """Returns the primitives' masses (N), i.e., the integrals of their density over space."""
        return self.densities.flatten() * self.scales.prod(dim=1) * volume_factor(self.density_falloff)

    @property
    def n_primitives(self) -> int:
        """Returns the number of primitives."""
        return self._means.shape[0]

    @property
    def densification_info(self) -> torch.Tensor:
        """Returns the observation statistics accumulated by the renderer since the last reset (3, N)."""
        return self._densification_info

    def reset_densification_info(self) -> None:
        """Resets the observation statistics (renderings, rendered contribution, and position gradient norm per primitive)."""
        self._densification_info = torch.zeros((3, self.n_primitives), dtype=torch.float32, device='cuda')

    def set_max_scale(self, max_scale: float) -> None:
        """Bounds the scales from above."""
        self.max_raw_scale = math.log(max_scale)

    @torch.no_grad()
    def compute_3d_filter(self, dataset: 'BaseDataset', downsampling: int, clipping_tolerance: float = 0.15) -> None:
        """Computes the 3D filter: lower-bounds the scales so that the primitive's cutoff has a radius of one pixel in its closest training view (Nyquist)."""
        filter_3d = torch.full((self._means.shape[0], 1), fill_value=torch.finfo(torch.float32).max, dtype=torch.float32, device='cuda')
        visibility_mask = torch.zeros((self._means.shape[0], 1), dtype=torch.bool, device='cuda')
        cutoff = math.sqrt(max_cutoff_sq(self.density_falloff))
        for view in dataset:
            # the error volume is rendered at 1/downsampling of the resolution
            focal_x, focal_y = view.camera.focal_x / downsampling, view.camera.focal_y / downsampling
            update_3d_filter(
                self._means,
                view.w2c,
                filter_3d,
                visibility_mask,
                math.ceil(view.camera.width / downsampling),
                math.ceil(view.camera.height / downsampling),
                focal_x,
                focal_y,
                view.camera.center_x / downsampling,
                view.camera.center_y / downsampling,
                view.camera.near_plane,
                view.camera.far_plane,
                clipping_tolerance,
                1.0 / (cutoff * max(focal_x, focal_y)),
            )
        # primitives outside all training views get the largest bound
        filter_3d = torch.where(visibility_mask, filter_3d, filter_3d[visibility_mask].max())
        self._filter_3d = filter_3d.log()

    def initialize_from_point_cloud(self, point_cloud: BasicPointCloud) -> None:
        """Initializes the error volume from a point cloud."""
        means = point_cloud.positions.cuda()
        n_initial_primitives = means.shape[0]
        Logger.log_info(f'number of error volume primitives at initialization: {n_initial_primitives:,}')
        distances = compute_root_mean_squared_knn_distances(means)
        # the primitive's extent covers the 1/255 truncation of a Gaussian with the distances as standard deviations
        distances = distances * (TRUNCATION_SIGMA_3DGS / math.sqrt(max_cutoff_sq(self.density_falloff)))
        scales = distances.log()[..., None].repeat(1, 3)
        rotations = torch.zeros((n_initial_primitives, 4), dtype=torch.float32, device='cuda')
        rotations[:, 0] = 1.0
        initial_peak_optical_depth = -math.log1p(-0.1)  # opacity of 0.1
        densities = initial_peak_optical_depth / get_reference_length(scales.exp(), self.density_falloff)
        self._means = torch.nn.Parameter(means.contiguous())
        self._scales = torch.nn.Parameter(scales.contiguous())
        self._rotations = torch.nn.Parameter(rotations.contiguous())
        self._densities = torch.nn.Parameter(densities.log().contiguous())

    def training_setup(self, optimizer_config: Framework.ConfigParameterList, training_cameras_extent: float) -> None:
        """Sets up the optimizer."""
        self.training_cameras_extent = training_cameras_extent
        param_groups = [
            {'params': [self._means], 'lr': 0.0, 'name': 'means'},
            {'params': [self._densities], 'lr': 0.0, 'name': 'densities'},
            {'params': [self._scales], 'lr': 0.0, 'name': 'scales'},
            {'params': [self._rotations], 'lr': 0.0, 'name': 'rotations'}
        ]
        self.optimizer = FusedAdam(param_groups, lr=0.0, eps=1e-15)
        # as in LagrangianCT, all learning rates are decayed
        self.lr_schedulers = {
            'means': LRDecayPolicy(
                lr_init=optimizer_config.LEARNING_RATE_MEANS_INIT * self.training_cameras_extent,
                lr_final=optimizer_config.LEARNING_RATE_MEANS_FINAL * self.training_cameras_extent,
                max_steps=optimizer_config.LEARNING_RATE_MAX_STEPS
            ),
            'densities': LRDecayPolicy(
                lr_init=optimizer_config.LEARNING_RATE_DENSITIES_INIT,
                lr_final=optimizer_config.LEARNING_RATE_DENSITIES_FINAL,
                max_steps=optimizer_config.LEARNING_RATE_MAX_STEPS
            ),
            'scales': LRDecayPolicy(
                lr_init=optimizer_config.LEARNING_RATE_SCALES_INIT,
                lr_final=optimizer_config.LEARNING_RATE_SCALES_FINAL,
                max_steps=optimizer_config.LEARNING_RATE_MAX_STEPS
            ),
            'rotations': LRDecayPolicy(
                lr_init=optimizer_config.LEARNING_RATE_ROTATIONS_INIT,
                lr_final=optimizer_config.LEARNING_RATE_ROTATIONS_FINAL,
                max_steps=optimizer_config.LEARNING_RATE_MAX_STEPS
            ),
        }

    def update_learning_rate(self, iteration: int) -> None:
        """Computes the current learning rates for the given iteration."""
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.lr_schedulers[param_group['name']](iteration)
        self.lr_means = self.optimizer.param_groups[0]['lr']

    def optimizer_step(self) -> None:
        """Performs an optimizer step on all error volume parameters."""
        self.optimizer.step()
        self.optimizer.zero_grad()

    def sort(self, ordering: torch.Tensor) -> None:
        """Applies the given ordering to the primitives."""
        param_groups = sort_param_groups(self.optimizer, ordering)
        self._means = param_groups['means']
        self._densities = param_groups['densities']
        self._scales = param_groups['scales']
        self._rotations = param_groups['rotations']
        if self._filter_3d is not None:
            self._filter_3d = self._filter_3d[ordering].contiguous()
        if self._densification_info is not None:
            self._densification_info = self._densification_info[:, ordering].contiguous()
        if self._relocation_scores is not None:
            self._relocation_scores = self._relocation_scores[ordering].contiguous()

    def apply_morton_ordering(self) -> None:
        """Applies Morton ordering to the primitives."""
        morton_encoding = morton_encode(self._means.data)
        order = torch.argsort(morton_encoding)
        self.sort(order)

    @torch.no_grad()
    def training_cleanup(self) -> None:
        """Cleans the error volume after training."""
        if self.optimizer is not None:
            self.optimizer.zero_grad()
            self.optimizer = None
        self._densification_info = None
        self._relocation_scores = None

    def dead_mask(self, min_opacity: float) -> torch.Tensor:
        """Returns a mask of low-opacity/degenerate primitives."""
        dead_mask = self.opacities.flatten() <= min_opacity
        dead_mask |= self._rotations.mul(self._rotations).sum(dim=1) < 1e-8
        return dead_mask

    @torch.no_grad()
    def mcmc_densification(self, min_opacity: float, cap_max: int) -> None:
        """Relocates low-opacity/degenerate primitives and adds new ones up to a cap."""
        # relocate
        dead_mask = self.dead_mask(min_opacity)
        n_dead_primitives = dead_mask.sum().item()
        if 0 < n_dead_primitives < self.n_primitives:
            # sample existing primitives to copy to the dead ones, with probability proportional to opacity
            dead_indices = torch.where(dead_mask)[0]
            alive_indices = torch.where(~dead_mask)[0]
            sampled_indices = multinomial(self.opacities.flatten()[alive_indices], n_dead_primitives)
            sampled_indices = alive_indices[sampled_indices]
            adjusted_densities = self._split_densities(sampled_indices, min_opacity)

            # update existing sampled primitives
            self._densities[sampled_indices] = adjusted_densities

            # copy sampled primitives to the dead ones
            self._means[dead_indices] = self._means[sampled_indices]
            self._densities[dead_indices] = adjusted_densities
            self._scales[dead_indices] = self._scales[sampled_indices]
            self._rotations[dead_indices] = self._rotations[sampled_indices]

            # reset optimizer state for the sampled and relocated primitives
            reset_state(self.optimizer, indices=torch.cat([sampled_indices, dead_indices]))

        # add new primitives
        n_target = min(cap_max, int(1.05 * self.n_primitives))
        n_added_primitives = max(0, n_target - self.n_primitives)
        if n_added_primitives > 0:
            # sample existing primitives to duplicate, with probability proportional to opacity
            sampled_indices = multinomial(self.opacities.flatten(), n_added_primitives)
            adjusted_densities = self._split_densities(sampled_indices, min_opacity)

            # update existing sampled primitives
            self._densities[sampled_indices] = adjusted_densities

            # add new primitives by duplicating the sampled ones
            param_groups = extend_param_groups(self.optimizer, {
                'means': self._means[sampled_indices],
                'densities': adjusted_densities,
                'scales': self._scales[sampled_indices],
                'rotations': self._rotations[sampled_indices],
            })
            self._means = param_groups['means']
            self._densities = param_groups['densities']
            self._scales = param_groups['scales']
            self._rotations = param_groups['rotations']

            # reset optimizer state for the sampled primitives
            reset_state(self.optimizer, indices=sampled_indices)

        # if they were set, the observation statistics and the 3d filter are now no longer valid
        if self._densification_info is not None:
            self.reset_densification_info()
        self._filter_3d = None

    def setup_confidence_densification(self) -> None:
        """Creates the statistics of the confidence densification (call once after the initialization)."""
        self._relocation_scores = torch.zeros(self.n_primitives, dtype=torch.float32, device='cuda')

    @torch.no_grad()
    def confidence_densification(self, min_opacity: float, cap_max: int, iteration: int, relocate: bool) -> None:
        """Confidence-aware densification for the error volume: relocates dead primitives and, when relocating, the ones explaining the
        least error, and adds new ones up to a cap; the copies' sources are sampled by the rank of their mean gradient (the pull of the residual)."""
        counts, contributions, gradient_norms = self._densification_info
        self._relocation_scores += contributions / counts.clamp_min(1.0)
        dead_mask = self.dead_mask(min_opacity)
        if relocate:
            # until 5k only primitives that never explained error, then the lowest 10 %, decaying with a gaussian of width 5k after 10k;
            # primitives placed since the last relocation are exempt (inf)
            share = 0.1 if iteration < 10_000 else 0.1 * math.exp(-0.5 * ((iteration - 10_000) / 5_000) ** 2)
            n_relocated = int(share * self.n_primitives)
            if iteration < 5_000:
                n_relocated = min(n_relocated, (self._relocation_scores == 0.0).sum().item())
            if n_relocated > 0:
                dead_mask[torch.topk(self._relocation_scores, n_relocated, largest=False, sorted=False).indices] = True
            self._relocation_scores.zero_()
        dead_indices = torch.where(dead_mask)[0]
        alive_indices = torch.where(~dead_mask)[0]
        n_dead_primitives = dead_indices.shape[0]
        n_target = min(cap_max, int(1.05 * self.n_primitives))
        n_added_primitives = max(0, n_target - self.n_primitives)
        n_sampled = n_dead_primitives + n_added_primitives
        if n_sampled > 0 and alive_indices.shape[0] > 1:
            # sources by the rank of the mean gradient per rendering
            grads = (gradient_norms / counts.clamp_min(1.0))[alive_indices]
            normalized_ranks = torch.arange(alive_indices.shape[0], dtype=torch.float32, device='cuda') / (alive_indices.shape[0] - 1)
            weights = torch.empty_like(grads).scatter_(0, grads.argsort(), normalized_ranks)
            if weights.sum() <= 0.0:
                weights = torch.ones_like(weights)
            sampled_indices = alive_indices[multinomial(weights, n_sampled)]
            adjusted_densities = self._split_densities(sampled_indices, min_opacity)
            self._densities[sampled_indices] = adjusted_densities

            # copy the first samples to the dead slots
            relocated_indices = sampled_indices[:n_dead_primitives]
            self._means[dead_indices] = self._means[relocated_indices]
            self._densities[dead_indices] = adjusted_densities[:n_dead_primitives]
            self._scales[dead_indices] = self._scales[relocated_indices]
            self._rotations[dead_indices] = self._rotations[relocated_indices]
            self._relocation_scores[dead_indices] = float('inf')

            # add the remaining samples as new primitives
            added_indices = sampled_indices[n_dead_primitives:]
            if added_indices.shape[0] > 0:
                param_groups = extend_param_groups(self.optimizer, {
                    'means': self._means[added_indices],
                    'densities': adjusted_densities[n_dead_primitives:],
                    'scales': self._scales[added_indices],
                    'rotations': self._rotations[added_indices],
                })
                self._means = param_groups['means']
                self._densities = param_groups['densities']
                self._scales = param_groups['scales']
                self._rotations = param_groups['rotations']
                self._relocation_scores = torch.cat([self._relocation_scores, torch.full((added_indices.shape[0],), float('inf'), device='cuda')])
            reset_state(self.optimizer, indices=torch.cat([sampled_indices, dead_indices]))
        self.reset_densification_info()
        self._filter_3d = None

    def _split_densities(self, sampled_indices: torch.Tensor, min_opacity: float) -> torch.Tensor:
        """Computes unactivated densities such that each sampled primitive and its copies (at the same position) share the original mass.

        As in LagrangianCT, the opacities are floored at min_opacity: otherwise, repeated splits can push copies below the relocation
        threshold, where they are relocated again, which cascades."""
        _, inverse, counts_per_unique = sampled_indices.unique(sorted=False, return_inverse=True, return_counts=True)
        counts = counts_per_unique[inverse] + 1  # +1 for the original primitive
        split_densities = self._densities[sampled_indices] - counts.float().log()[:, None]
        max_scales = self._scales[sampled_indices].exp().max(dim=1, keepdim=True).values
        min_densities = torch.log(-math.log1p(-min_opacity) / (max_scales * reference_length_factor(self.density_falloff)))
        return torch.maximum(split_densities, min_densities)

    @torch.no_grad()
    def post_optimizer_step(self, inject_noise: bool) -> None:
        """Applies modifications to the primitives after every optimizer step."""
        self._densities.clamp_max_(self.max_raw_density)
        if self.max_raw_scale is not None:
            self._scales.clamp_max_(self.max_raw_scale)
        if self._filter_3d is not None:
            self._scales.clamp_min_(self._filter_3d)
        if inject_noise:
            ct_add_noise(self.raw_scales, self.raw_rotations, self.raw_densities, self._means, 5e5 * self.lr_means, self.density_falloff)


@Framework.Configurable.configure(
    APPEARANCE=Framework.ConfigParameterList(
        TYPE='SH',  # class name of an appearance model from Methods/EViL/Appearance ('SH', 'SV', 'NASG', 'NASGabor', 'Neural', 'SB')
        BASE_ACTIVATION='none',  # 'none' or 'exp' (exp(3x))
        RESIDUAL_ACTIVATION='none',  # 'none', 'tanh', or 'softplus' (beta=10)
        COLOR_ACTIVATION='relu',  # 'none', 'relu', 'softplus' (beta=10), 'sigmoid' (sigmoid(4x)), 'hardsigmoid' (clamp(x + 0.5, 0, 1)), or 'satexp' (1 - exp(-x))
        DIRECTION_GRADIENT=True,  # backpropagate the color gradient through the view direction onto the 3d mean (jit-compiled constant); the SV reference does with Gaussian kernels, but not with beta kernels
        SH=Framework.ConfigParameterList(
            SH_DEGREE=3,
        ),
        SV=Framework.ConfigParameterList(
            N_SITES=7,  # reference default with Gaussian kernels (the beta-kernel variant uses 8)
        ),
        NASG=Framework.ConfigParameterList(
            N_LOBES=1,
        ),
        NASGABOR=Framework.ConfigParameterList(
            N_LOBES=1,
        ),
        NEURAL=Framework.ConfigParameterList(
            FEATURE_DIM=8,
            BASE_INPUT=False,  # if True, base colors replace 3 of the FEATURE_DIM mlp inputs, leaving FEATURE_DIM - 3 learned features
            FEATURE_N_FREQUENCIES=1,  # 0: raw features; k>0: NeRF-style frequency encoding (encoded dims = FEATURE_DIM * 2 * k)
            SH_DEGREES=[0, 1, 2, 3],  # degrees of the SH bands used to encode the view direction; enabled one by one every 1000 training steps
            N_NEURONS=16,
            N_HIDDEN_LAYERS=2,
            HIDDEN_ACTIVATION='ReLU',
        ),
        SB=Framework.ConfigParameterList(
            N_LOBES=2,
        ),
    ),
    ERROR_VOLUME=Framework.ConfigParameterList(
        USE=True,  # if False, no error volume is built (only evil densification needs it)
        DENSITY_FALLOFF='gaussian',  # 'constant': ellipsoids with constant density (EVER); 'gaussian': Gaussians truncated at 1/255; 'epanechnikov': Epanechnikov kernels (both arXiv:2405.15425)
    ),
    PPISP=Framework.ConfigParameterList(
        USE=True,
        CONTROLLER_TRAINING_STEPS=5_000,
        CONTROLLER_DISTILLATION=True,
    ),
)
class EViLModel(BaseModel):
    """Defines the EViL model."""

    def __init__(self, name: str = None) -> None:
        super().__init__(name)
        self.gaussians: Gaussians | None = None
        self.error_volume: ErrorVolume | None = None
        self.ppisp: PPISPWrapper | None = None

    def build(self) -> 'EViLModel':
        """Builds the model."""
        self.gaussians = Gaussians(self.APPEARANCE)
        if self.ERROR_VOLUME.USE:
            self.error_volume = ErrorVolume(self.ERROR_VOLUME)
        if self.PPISP.USE:
            self.ppisp = PPISPWrapper(self.PPISP)
        return self

    def get_ply_dict(self) -> dict[str, np.ndarray | list[str]]:
        """Returns the model as a ply-compatible dictionary using structured numpy arrays."""
        data: dict[str, np.ndarray | list[str]] = {}
        if self.gaussians is None or not (data := self.gaussians.as_ply_dict()):
            return data

        # add method-specific comments
        splat_render_mode = 'mip-0.1' if Framework.config.RENDERER.PROPER_ANTIALIASING else 'default'
        data['comments'] = [f'SplatRenderMode: {splat_render_mode}', 'Generated with NeRFICG/EViL']

        return data
