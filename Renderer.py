"""EViL/Renderer.py"""

import math

import torch

import Framework
from Cameras.Perspective import PerspectiveCamera
from Datasets.Base import BaseDataset
from Datasets.utils import View
from Logging import Logger
from Methods.Base.Renderer import BaseModel
from Methods.Base.Renderer import BaseRenderer
from Methods.EViL.Model import EViLModel
from Methods.EViL.EViLCudaBackend import diff_rasterize, rasterize, update_pruning_scores, RasterizerSettings, diff_ct_render, ct_render, CTRendererSettings, DensityFalloff
from Visual.utils import apply_color_map


def extract_settings(
    view: View,
    bg_color: torch.Tensor,
    appearance_degree: int,
    proper_antialiasing: bool,
    eval3d: bool,
    render_base: bool,
    render_residual: bool,
) -> RasterizerSettings:
    if not isinstance(view.camera, PerspectiveCamera):
        raise Framework.RendererError('EViL renderer only supports perspective cameras')
    if view.camera.distortion is not None:
        Logger.log_warning('found distortion parameters that will be ignored by the rasterizer')
    return RasterizerSettings(
        view.w2c,
        view.position,
        bg_color,
        appearance_degree,
        view.camera.width,
        view.camera.height,
        view.camera.focal_x,
        view.camera.focal_y,
        view.camera.center_x,
        view.camera.center_y,
        view.camera.near_plane,
        view.camera.far_plane,
        proper_antialiasing,
        eval3d,
        render_base,
        render_residual,
    )


def extract_ct_settings(view: View, density_falloff: DensityFalloff, downsampling: int, depth_stats: torch.Tensor | None) -> CTRendererSettings:
    if not isinstance(view.camera, PerspectiveCamera):
        raise Framework.RendererError('EViL renderer only supports perspective cameras')
    if view.camera.distortion is not None:
        Logger.log_warning('found distortion parameters that will be ignored by the renderer')
    if depth_stats is not None and downsampling > 1:
        # average the alpha-weighted depth moments over the pooled pixels
        expected_depth, variance, alpha = depth_stats
        alpha, first_moment, second_moment = torch.nn.functional.avg_pool2d(torch.stack([alpha, alpha * expected_depth, alpha * (variance + expected_depth ** 2)]), downsampling, ceil_mode=True)
        expected_depth = first_moment / alpha.clamp_min(1e-8)
        depth_stats = torch.stack([expected_depth, (second_moment / alpha.clamp_min(1e-8) - expected_depth ** 2).clamp_min(0.0), alpha])
    return CTRendererSettings(
        view.w2c,
        view.position,
        density_falloff,
        math.ceil(view.camera.width / downsampling),
        math.ceil(view.camera.height / downsampling),
        view.camera.focal_x / downsampling,
        view.camera.focal_y / downsampling,
        view.camera.center_x / downsampling,
        view.camera.center_y / downsampling,
        view.camera.near_plane,
        view.camera.far_plane,
        depth_stats,
    )


@Framework.Configurable.configure(
    RENDER_ERROR_VOLUME=False,  # if True, the error volume's optical depth is rendered as well
    ERROR_VOLUME_SURFACE_WEIGHTING=True,  # weights the error volume rendering by the distance to the rgb model's expected depth relaxed by its variance
    SCALE_MODIFIER=1.0,
    PROPER_ANTIALIASING=True,
    EVAL3D=False,  # if True, Gaussians are evaluated along the pixel rays (FasterHTGS render mode 0) instead of EWA splatted
    RENDER_BASE_COLOR=True,  # if False, the view-independent base color is omitted from the rendered color
    RENDER_RESIDUAL_COLOR=True,  # if False, the view-dependent residual is omitted from the rendered color
    USE_FUSED_APPEARANCE=True,  # if False, colors are precomputed outside the rasterizer
    FORCE_OPTIMIZED_INFERENCE=False,
)
class EViLRenderer(BaseRenderer):
    """Wrapper around the rasterization module from 3DGS."""

    def __init__(self, model: 'BaseModel') -> None:
        super().__init__(model, [EViLModel])
        if not Framework.config.GLOBAL.GPU_INDICES:
            raise Framework.RendererError('EViL renderer not implemented in CPU mode')
        if len(Framework.config.GLOBAL.GPU_INDICES) > 1:
            Logger.log_warning(f'EViL renderer not implemented in multi-GPU mode: using GPU {Framework.config.GLOBAL.GPU_INDICES[0]}')

    def render_image(self, view: View, to_chw: bool = False, benchmark: bool = False) -> dict[str, torch.Tensor]:
        """Renders an image for a given view."""
        if benchmark or self.FORCE_OPTIMIZED_INFERENCE:
            return self.render_image_benchmark(view, to_chw=to_chw or benchmark)
        elif self.model.training:
            raise Framework.RendererError('please directly call render_image_training() instead of render_image() during training')
        else:
            return self.render_image_inference(view, to_chw)

    def render_image_training(
        self,
        view: View,
        update_densification_info: bool,
        bg_color: torch.Tensor,
        update_error_volume_densification_info: bool,
        structural_error_map: torch.Tensor | None,
        downsampling: int,
        render_confidence: bool,
        render_error_volume: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Renders an image, the confidence map (if requested and available), and the error volume's optical depth (if requested and available, at 1/downsampling of the resolution) for a given view."""
        render_error_volume = render_error_volume and self.model.error_volume is not None
        depth_stats = torch.empty((3, view.camera.height, view.camera.width), dtype=torch.float32, device='cuda') if render_error_volume and self.ERROR_VOLUME_SURFACE_WEIGHTING else None
        confidences = self.model.gaussians.raw_confidences if render_confidence else None
        output = diff_rasterize(
            means=self.model.gaussians.means,
            scales=self.model.gaussians.raw_scales,
            rotations=self.model.gaussians.raw_rotations,
            opacities=self.model.gaussians.raw_opacities,
            **(self.model.gaussians.raw_appearance_parameters if self.USE_FUSED_APPEARANCE else self.model.gaussians.precomputed_colors(view)),
            densification_info=self.model.gaussians.densification_info if update_densification_info else torch.empty(0),
            rasterizer_settings=extract_settings(
                view, bg_color, self.model.gaussians.appearance.active_degree,
                self.PROPER_ANTIALIASING, self.EVAL3D, True, True,
            ),
            confidences=confidences,
            depth_stats=depth_stats,
            relocation_scores=self.model.gaussians.relocation_scores if structural_error_map is not None else None,
            structural_errors=self.model.gaussians.structural_errors if structural_error_map is not None else None,
            structural_error_map=structural_error_map,
        )
        image, confidence = output if confidences is not None else (output, None)
        if self.model.ppisp is not None:
            image = self.model.ppisp(image, view)
        if not render_error_volume:
            return image, confidence, None
        optical_depth = diff_ct_render(
            means=self.model.error_volume.means,
            scales=self.model.error_volume.raw_scales,
            rotations=self.model.error_volume.raw_rotations,
            densities=self.model.error_volume.raw_densities,
            densification_info=self.model.error_volume.densification_info if update_error_volume_densification_info else torch.empty(0),
            renderer_settings=extract_ct_settings(view, self.model.error_volume.density_falloff, downsampling, depth_stats),
        )
        return image, confidence, optical_depth

    @torch.no_grad()
    def render_image_inference(self, view: View, to_chw: bool = False) -> dict[str, torch.Tensor]:
        """Renders an image (and the confidence map and error volume, if available) for a given view."""
        apply_ppisp = self.model.ppisp is not None and self.RENDER_BASE_COLOR  # PPISP does not make sense for the residual-only visualization
        confidences = self.model.gaussians.raw_confidences
        render_error_volume = self.RENDER_ERROR_VOLUME and self.model.error_volume is not None
        depth_stats = None
        if render_error_volume and self.ERROR_VOLUME_SURFACE_WEIGHTING:
            depth_stats = torch.empty((3, view.camera.height, view.camera.width), dtype=torch.float32, device='cuda')
        output = rasterize(
            means=self.model.gaussians.means,
            scales=self.model.gaussians.raw_scales + math.log(max(self.SCALE_MODIFIER, 1e-6)),
            rotations=self.model.gaussians.raw_rotations,
            opacities=self.model.gaussians.raw_opacities,
            **(self.model.gaussians.raw_appearance_parameters if self.USE_FUSED_APPEARANCE else
               self.model.gaussians.precomputed_colors(view, render_base=self.RENDER_BASE_COLOR, render_residual=self.RENDER_RESIDUAL_COLOR)),
            confidences=confidences,
            rasterizer_settings=extract_settings(
                view, view.camera.background_color, self.model.gaussians.appearance.active_degree,
                self.PROPER_ANTIALIASING, self.EVAL3D, self.RENDER_BASE_COLOR, self.RENDER_RESIDUAL_COLOR,
            ),
            to_chw=to_chw,
            clamp_output=not apply_ppisp,
            depth_stats=depth_stats,
        )
        image, confidence = output if confidences is not None else (output, None)
        if apply_ppisp:
            image = self.model.ppisp(image, view)
        outputs = {'rgb': image} if confidence is None else {'rgb': image, 'confidence': confidence}
        if render_error_volume:
            optical_depth = ct_render(
                means=self.model.error_volume.means,
                scales=self.model.error_volume.raw_scales,
                rotations=self.model.error_volume.raw_rotations,
                densities=self.model.error_volume.raw_densities,
                renderer_settings=extract_ct_settings(view, self.model.error_volume.density_falloff, 1, depth_stats),
            )
            # octaves around the median, red = high error
            level = torch.nanmedian(optical_depth.masked_fill(optical_depth <= 0.0, torch.nan)).nan_to_num(1.0)  # empty pixels do not set the level
            octaves = torch.log2(optical_depth.clamp_min(1e-6)) - torch.log2(level.clamp_min(1e-6))
            colorized = apply_color_map('RDBU', octaves, min_max=(-3.0, 3.0), interpolate=True, invert=True)
            outputs['optical_depth'] = optical_depth if to_chw else optical_depth.permute(1, 2, 0)
            outputs['error_volume'] = colorized if to_chw else colorized.permute(1, 2, 0)
        return outputs

    @torch.inference_mode()
    def render_image_benchmark(self, view: View, to_chw: bool = False) -> dict[str, torch.Tensor]:
        """Renders an image for a given view."""
        image = rasterize(
            means=self.model.gaussians.means,
            scales=self.model.gaussians.raw_scales,
            rotations=self.model.gaussians.raw_rotations,
            opacities=self.model.gaussians.raw_opacities,
            **(self.model.gaussians.raw_appearance_parameters if self.USE_FUSED_APPEARANCE else self.model.gaussians.precomputed_colors(view)),
            rasterizer_settings=extract_settings(
                view, view.camera.background_color, self.model.gaussians.appearance.active_degree,
                self.PROPER_ANTIALIASING, self.EVAL3D, True, True,
            ),
            to_chw=to_chw,
            clamp_output=self.model.ppisp is None,
        )
        if self.model.ppisp is not None:
            image = self.model.ppisp(image, view)
        return {'rgb': image}

    def ppisp_controller_distillation(self, view: View) -> torch.Tensor:
        """Renders an image for a given view where only the PPISP module will receive gradients."""
        image = rasterize(
            means=self.model.gaussians.means,
            scales=self.model.gaussians.raw_scales,
            rotations=self.model.gaussians.raw_rotations,
            opacities=self.model.gaussians.raw_opacities,
            **(self.model.gaussians.raw_appearance_parameters if self.USE_FUSED_APPEARANCE else self.model.gaussians.precomputed_colors(view)),
            rasterizer_settings=extract_settings(
                view, view.camera.background_color, self.model.gaussians.appearance.active_degree,
                self.PROPER_ANTIALIASING, self.EVAL3D, True, True,
            ),
            to_chw=True,
            clamp_output=False,
        )
        image = self.model.ppisp(image, view)
        return image

    @torch.inference_mode()
    def compute_pruning_scores(self, dataset: BaseDataset) -> torch.Tensor:
        """Computes the pruning scores for the current dataset."""
        scores = torch.zeros(self.model.gaussians.means.shape[0], device=self.model.gaussians.means.device, dtype=torch.float32)
        for view in dataset:
            update_pruning_scores(
                scores=scores,
                means=self.model.gaussians.means,
                scales=self.model.gaussians.raw_scales,
                rotations=self.model.gaussians.raw_rotations,
                opacities=self.model.gaussians.raw_opacities,
                **(self.model.gaussians.raw_appearance_parameters if self.USE_FUSED_APPEARANCE else self.model.gaussians.precomputed_colors(view)),
                rasterizer_settings=extract_settings(
                    view, view.camera.background_color, self.model.gaussians.appearance.active_degree,
                    self.PROPER_ANTIALIASING, self.EVAL3D, True, True,
                ),
            )
        return scores

    def postprocess_outputs(self, outputs: dict[str, torch.Tensor], *_) -> dict[str, torch.Tensor]:
        """Postprocesses the model outputs, returning tensors of shape 3xHxW."""
        return {key: outputs[key] for key in ('rgb', 'error_volume') if key in outputs}
