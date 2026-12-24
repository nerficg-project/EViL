#! /usr/bin/env python3

"""
fgbg_eval.py: Computes foreground and background image quality metrics for the test renderings of trained models.
Follows Hofer et al., "Efficient Confidence-Aware Densification for 3DGS" (https://arxiv.org/abs/2610.13541), who do not
specify the depth alignment and how SSIM and LPIPS are restricted to a region, so these are our choices.
Depth Anything V2 predicts the relative inverse depth of every ground truth test image, which is aligned to the COLMAP
points observed in that image (scale and shift, least squares with one trimming pass). The farthest 25% of the test
pixels of a scene are background, the others are foreground. A band of +-5% around the cut is excluded, and both masks
are eroded by 3 pixels. All metrics are averaged over the pixels of a region first, and then over the test images that
contain the region.
Results are written to test_<iterations>/metrics_fgbg.txt in the output directory of the model. With --recursive, all
models in the subdirectories are evaluated, and a table with all results is written to summary_fgbg.txt.
"""

import sys
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median

import cv2
import lpips
import numpy as np
import pycolmap
import torch
import torchmetrics
import yaml
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'scripts'))
import utils
from monocular_depth import DepthAnything, MonocularDepthEstimator
with utils.DiscoverSourcePath():
    import Framework
    from Logging import Logger
    from Datasets.utils import list_sorted_directories, list_sorted_files, load_image, save_image
    from Optim.metric_utils import compute_mPSNR


BACKGROUND_FRACTION = 0.25
BAND = 0.05
EROSION_RADIUS = 3
NUM_DECIMALS = {'PSNR': 2, 'SSIM': 3, 'LPIPS': 3}


def align_inverse_depth(inverse_depth: torch.Tensor, image: pycolmap.Image, reconstruction: pycolmap.Reconstruction) -> torch.Tensor:
    """Aligns the relative inverse depth (1HW) of an image to the COLMAP points observed in it."""
    points2d = image.get_observation_points2D()
    xy = np.array([point2d.xy for point2d in points2d]) / np.array([image.camera.width, image.camera.height])
    z = (image.cam_from_world() * np.array([reconstruction.points3D[point2d.point3D_id].xyz for point2d in points2d]))[:, 2]
    valid = (z > 0.0) & (xy >= 0.0).all(axis=1) & (xy < 1.0).all(axis=1)
    grid = torch.from_numpy(xy[valid] * 2.0 - 1.0).to(inverse_depth)
    samples = torch.nn.functional.grid_sample(inverse_depth[None], grid[None, None], align_corners=False).flatten().cpu().numpy()
    A = np.stack([samples, np.ones_like(samples)], axis=1)
    b = 1.0 / z[valid]
    # refit after dropping the 10% largest residuals
    keep = np.ones_like(b, dtype=bool)
    for _ in range(2):
        scale, shift = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
        residuals = np.abs(scale * samples + shift - b)
        keep = residuals <= np.quantile(residuals, 0.9)
    return scale * inverse_depth + shift


def compute_region_masks(gt_paths: list[Path], dataset_path: Path, test_step: int, depth_estimator: MonocularDepthEstimator) -> dict[str, torch.Tensor]:
    """Returns the foreground and background masks (N1HW) of the test images of a scene."""
    reconstruction = pycolmap.Reconstruction(dataset_path / 'sparse' / '0')
    images = sorted(reconstruction.images.values(), key=lambda image: image.name)[::test_step]
    if len(images) != len(gt_paths):
        raise Framework.MetricsError(f'found {len(gt_paths)} ground truth images, but {dataset_path} has {len(images)} test images')
    inverse_depths = torch.stack([
        align_inverse_depth(depth_estimator(cv2.imread(str(gt_path))), image, reconstruction).cpu()
        for gt_path, image in Logger.log_progress(zip(gt_paths, images), total=len(images), desc='predicting depth', leave=False)
    ])
    # pixels at infinity (inverse depth <= 0) are background, but do not count towards the quantiles
    far, near = np.quantile(inverse_depths.numpy()[inverse_depths.numpy() > 0.0], [BACKGROUND_FRACTION - BAND, BACKGROUND_FRACTION + BAND])
    return {
        region: torch.nn.functional.max_pool2d(excluded.float(), 2 * EROSION_RADIUS + 1, stride=1, padding=EROSION_RADIUS) == 0.0
        for region, excluded in [('foreground', inverse_depths <= near), ('background', inverse_depths >= far)]
    }


def compute_region_metrics(
    result_paths: list[Path], gt_paths: list[Path], masks: dict[str, torch.Tensor], lpips_model: torch.nn.Module
) -> dict[str, list[float | None]]:
    """Returns the values of all metrics for all images (None if an image has no pixels of the region)."""
    values = {f'{metric_name}_{region}': [] for region in masks for metric_name in NUM_DECIMALS}
    for i, (result_path, gt_path) in Logger.log_progress(enumerate(zip(result_paths, gt_paths)), total=len(gt_paths), desc='calculate metrics', leave=False):
        result = load_image(result_path, None)[0].to(Framework.config.GLOBAL.DEFAULT_DEVICE)
        gt = load_image(gt_path, None)[0].to(Framework.config.GLOBAL.DEFAULT_DEVICE)
        # unlike mSSIM and mLPIPS in Optim/metric_utils.py, only average the maps of the unmasked images over the region
        ssim_map = torchmetrics.functional.image.structural_similarity_index_measure(result[None], gt[None], data_range=1.0, return_full_image=True)[1].mean(dim=1)
        lpips_map = lpips_model(result[None], gt[None], normalize=True)[0]
        for region, region_masks in masks.items():
            mask = region_masks[i].to(Framework.config.GLOBAL.DEFAULT_DEVICE)
            is_visible = mask.any()
            values[f'PSNR_{region}'].append(compute_mPSNR(result, gt, mask) if is_visible else None)
            values[f'SSIM_{region}'].append(ssim_map[mask].mean().item() if is_visible else None)
            values[f'LPIPS_{region}'].append(lpips_map[mask].mean().item() if is_visible else None)
    return values


def write_metrics(output_path: Path, model_name: str, values: dict[str, list[float | None]]) -> dict[str, float]:
    """Writes the metrics of a model in the format of metrics_8bit.txt and returns their means."""
    available_values = {name: [value for value in metric_values if value is not None] for name, metric_values in values.items()}
    means = {name: mean(metric_values) for name, metric_values in available_values.items()}
    num_decimals = {name: NUM_DECIMALS[name.split('_')[0]] for name in values}
    with open(output_path, 'w') as f:
        f.write('\n'.join(
            [model_name, 'Metric\tMean\tMedian'] +
            [f'{name}\t{means[name]:.{num_decimals[name]}f}\t{median(available_values[name]):.{num_decimals[name]}f}' for name in values] +
            ['', '\t'.join(['Image'] + list(values))] +
            [
                f'{i}\t' + '\t'.join('--' if value is None else f'{value:.{num_decimals[name]}f}' for name, value in zip(values, image_values))
                for i, image_values in enumerate(zip(*values.values()))
            ] +
            [' '.join(f'{name}:{value}' for name, value in means.items()) + '\n']
        ))
    Logger.log_info('\n'.join(['results:'] + [f'{name}\t{value:.{num_decimals[name]}f}' for name, value in means.items()]))
    return means


def write_summary(output_path: Path, results: dict[str, dict[str, float]]) -> None:
    """Writes a table with the metrics of all models and their means."""
    metric_names = list(next(iter(results.values())))
    with open(output_path, 'w') as f:
        f.write(tabulate(
            [
                [name] + [f'{value:.{NUM_DECIMALS[name.split("_")[0]]}f}' for value in metric_values + [mean(metric_values)]]
                for name, metric_values in [(name, [metrics[name] for metrics in results.values()]) for name in metric_names]
            ],
            ['Metric'] + list(results) + ['Mean'],
            disable_numparse=True,
        ) + '\n')
    Logger.log_info(f'summary written to {output_path}')


@torch.no_grad()
def main(*, base_dir: Path, recursive: bool, visualize: bool) -> None:
    depth_estimator = DepthAnything()
    lpips_model = lpips.LPIPS(net='vgg', spatial=True, verbose=False).to(Framework.config.GLOBAL.DEFAULT_DEVICE).eval()
    results = {}
    for model_dir in [base_dir / name for name in list_sorted_directories(base_dir)] if recursive else [base_dir]:
        test_dirs = [model_dir / name for name in list_sorted_directories(model_dir) if name.startswith('test_')]
        if not test_dirs:
            Logger.log_warning(f'no test renderings found in {model_dir} -> skipped')
            continue
        Logger.log_info(f'evaluating {test_dirs[-1]}')
        with open(model_dir / 'training_config.yaml') as f:
            config = yaml.safe_load(f)
        result_paths, gt_paths = [[test_dirs[-1] / key / name for name in list_sorted_files(test_dirs[-1] / key)] for key in ('rgb', 'rgb_gt')]
        masks = compute_region_masks(gt_paths, Path(config['DATASET']['PATH']), config['DATASET']['TEST_STEP'], depth_estimator)
        if visualize:
            for region, region_masks in masks.items():
                (test_dirs[-1] / f'mask_{region}').mkdir(exist_ok=True)
                for gt_path, mask in zip(gt_paths, region_masks):
                    save_image(test_dirs[-1] / f'mask_{region}' / gt_path.name, mask.float())
        values = compute_region_metrics(result_paths, gt_paths, masks, lpips_model)
        results[model_dir.name] = write_metrics(test_dirs[-1] / 'metrics_fgbg.txt', config['TRAINING']['MODEL_NAME'], values)
    if recursive and results:
        write_summary(base_dir / 'summary_fgbg.txt', results)
    Logger.log_info('done')


if __name__ == '__main__':
    parser = ArgumentParser(
        prog='fgbg_eval.py',
        description='Computes foreground and background image quality metrics for the test renderings of trained models.'
    )
    parser.add_argument(
        '-d', '--dir', action='store', dest='base_dir', default=None,
        metavar='path/to/output/directory', required=True,
        help='A directory containing the outputs of a completed training.'
    )
    parser.add_argument(
        '-r', '--recursive', action='store_true', dest='recursive',
        help='Evaluate all trained models in the subdirectories, e.g., the outputs of sequential_train.py.'
    )
    parser.add_argument(
        '-v', '--visualize', action='store_true', dest='visualize',
        help='Store the foreground and background masks next to the test renderings.'
    )
    args = parser.parse_args()
    # init Framework with defaults
    Framework.setup()
    # run main
    Logger.set_mode(Logger.MODE_VERBOSE)
    main(base_dir=Path(args.base_dir), recursive=args.recursive, visualize=args.visualize)
