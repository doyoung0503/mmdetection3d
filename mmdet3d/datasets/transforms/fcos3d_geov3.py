from __future__ import annotations

from typing import Sequence

import numpy as np
from mmcv import BaseTransform

from mmdet3d.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadFCOS3DGeoV3Meta(BaseTransform):
    """Inject explicit known geometry for FCOS3D-GeoV3.

    GeoV3 assumes each sample already carries the known vehicle dimensions and
    gravity-center height as part of the dataset info. Unlike GeoV2.x, this
    transform never falls back to annotations or global priors. Missing fields
    are treated as a configuration error so the reduced-DoF assumption stays
    explicit across train/val/test.
    """

    def __init__(self, expected_dims: Sequence[float] | None = None) -> None:
        self.expected_dims = None
        if expected_dims is not None:
            self.expected_dims = np.asarray(expected_dims, dtype=np.float32)

    def transform(self, results: dict) -> dict:
        if 'known_dims' not in results or 'known_gravity_y' not in results:
            raise KeyError(
                'FCOS3D-GeoV3 requires `known_dims` and `known_gravity_y` in '
                'the dataset info. Regenerate kitti_infos_*.pkl with the '
                'updated converter instead of relying on annotation fallback.')

        known_dims = np.asarray(results['known_dims'], dtype=np.float32)
        if known_dims.shape != (3,):
            raise ValueError(
                '`known_dims` must have shape (3,), '
                f'but received {tuple(known_dims.shape)}.')
        known_gravity_y = float(results['known_gravity_y'])

        if self.expected_dims is not None and not np.allclose(
                known_dims, self.expected_dims, atol=1e-4):
            raise ValueError(
                'FCOS3D-GeoV3 received known_dims that do not match the '
                f'expected geometry. got={known_dims.tolist()} '
                f'expected={self.expected_dims.tolist()}')

        results['known_dims'] = known_dims.astype(np.float32)
        results['known_gravity_y'] = np.float32(known_gravity_y)
        return results

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}(expected_dims='
            f'{None if self.expected_dims is None else self.expected_dims.tolist()})')
