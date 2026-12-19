"""Coordinate-conversion tests for Blender Cycles denoising guides."""
from __future__ import annotations

import unittest

import numpy as np

from render_blender_rt_denoise import (
    convert_world_normals_to_view_space,
    convert_world_positions_to_view_depth,
)


class Matrix3:
    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, index):
        return self.rows[index]


class Quaternion:
    def __init__(self, inverse_rotation):
        self.inverse_rotation = inverse_rotation

    def inverted(self):
        return self

    def to_matrix(self):
        return Matrix3(self.inverse_rotation)


class MatrixWorld:
    def __init__(self, inverse_rotation, translation=None):
        self.inverse_rotation = inverse_rotation
        self.translation = translation or (0.0, 0.0, 0.0)

    def to_quaternion(self):
        return Quaternion(self.inverse_rotation)


class Camera:
    def __init__(self, inverse_rotation=None, translation=None):
        self.matrix_world = MatrixWorld(
            inverse_rotation or [[1.0, 0.0, 0.0],
                                 [0.0, 1.0, 0.0],
                                 [0.0, 0.0, 1.0]],
            translation,
        )


class BlenderGuideConversionTests(unittest.TestCase):
    def test_world_normals_are_normalized_and_background_has_safe_fallback(self):
        camera = Camera()
        normals = np.array(
            [[[0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]],
            dtype=np.float32,
        )
        result = convert_world_normals_to_view_space(camera, normals)
        self.assertTrue(np.allclose(result[0, 0], [0.0, 0.0, 1.0]))
        self.assertTrue(np.allclose(result[0, 1], [0.0, 0.0, 1.0]))

    def test_world_normals_are_rotated_into_camera_basis(self):
        camera = Camera([
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        normals = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
        result = convert_world_normals_to_view_space(camera, normals)
        self.assertTrue(np.allclose(result[0, 0], [0.0, -1.0, 0.0], atol=1e-6))

    def test_world_positions_produce_positive_camera_z_depth(self):
        camera = Camera()
        positions = np.array(
            [[[0.0, 0.0, -2.0], [0.0, 0.0, -8.0], [0.0, 0.0, 0.0]]],
            dtype=np.float32,
        )
        result = convert_world_positions_to_view_depth(camera, positions, 10.0)
        self.assertTrue(np.allclose(result[..., 0], [[0.2, 0.8, 1.0]], atol=1e-6))

    def test_depth_conversion_subtracts_camera_world_translation(self):
        camera = Camera(translation=(1.0, 2.0, 3.0))
        positions = np.array([[[1.0, 2.0, 1.0]]], dtype=np.float32)
        result = convert_world_positions_to_view_depth(camera, positions, 10.0)
        self.assertTrue(np.allclose(result[0, 0, 0], 0.2, atol=1e-6))

    def test_depth_conversion_rotates_world_position_before_z_projection(self):
        camera = Camera([
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        positions = np.array([[[0.0, 0.0, -5.0]]], dtype=np.float32)
        result = convert_world_positions_to_view_depth(camera, positions, 10.0)
        self.assertTrue(np.allclose(result[0, 0, 0], 0.5, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
