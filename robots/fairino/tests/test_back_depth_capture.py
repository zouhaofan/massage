import unittest

import numpy as np

import ft
from ft_agent_api import _FusedBackDepth


class BackDepthCaptureTests(unittest.TestCase):
    def test_fusion_ignores_invalid_values_and_requires_majority_support(self):
        frames = np.array([[[980, 0]], [[0, 1000]], [[983, 0]], [[984, 990]], [[1200, 0]]])
        fused = _FusedBackDepth(frames, 0.001)
        self.assertAlmostEqual(fused.get_distance(0, 0), 0.9835, places=5)
        self.assertEqual(fused.get_distance(1, 0), 0.0)

    def test_quality_filter_drops_sparse_depth_and_rejects_normal_jump(self):
        demo = object.__new__(ft.LastTimeRos2Demo)
        demo.massage_target = "back"
        frames = [
            {"index": i, "point_mm": [0.0, 40.0 * i, 100.0],
             "tool_z_unit": [1.0, 0.0, 0.0],
             "depth_patch_stats": {"valid_count": 20 if i == 0 else 81}}
            for i in range(5)
        ]
        demo.massage_frames = frames
        self.assertTrue(demo._filter_back_trajectory_quality())
        self.assertEqual([frame["index"] for frame in demo.massage_frames], [1, 2, 3, 4])

        frames[-1]["tool_z_unit"] = [-0.5, 0.8660254, 0.0]
        demo.massage_frames = frames
        self.assertFalse(demo._filter_back_trajectory_quality())
