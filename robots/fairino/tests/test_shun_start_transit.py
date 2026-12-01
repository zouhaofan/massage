import contextlib
import unittest
from unittest import mock

import ft
from ft_agent_api import AgentFTMassageDemo


class ShunStartTransitTests(unittest.TestCase):
    def _run_shun_only(self, at_hover):
        demo = mock.MagicMock()
        demo.massage_frames = [{"index": 1, "point_mm": [790.0, -439.0, 100.0]}]
        demo.hover_height_mm = 20.0
        demo.force_target_n = 10.0
        demo._build_session_safe_pose.return_value = ([0.0] * 6, False)
        demo._pose_from_frame_offset.return_value = [1.0] * 6
        demo._current_pose_close_to.return_value = (at_hover, 0.2, 0.02)
        demo._move_to_start_frame.return_value = True
        demo._move_to_work_pose.return_value = True
        demo.execute_shun_jin.return_value = True

        with mock.patch.object(ft, "_RobotMotionSpeedScaleOverride", side_effect=lambda _scale: contextlib.nullcontext()):
            result = AgentFTMassageDemo.execute_massage_actions(
                demo, actions=["shun_jin"], start_stage="point_actions"
            )
        return result, demo

    def test_shun_only_skips_second_transit_at_same_hover_pose(self):
        result, demo = self._run_shun_only(at_hover=True)

        self.assertTrue(result)
        self.assertEqual(demo._move_to_start_frame.call_count, 1)
        demo.execute_shun_jin.assert_called_once()

    def test_shun_only_keeps_transit_when_hover_pose_does_not_match(self):
        result, demo = self._run_shun_only(at_hover=False)

        self.assertTrue(result)
        self.assertEqual(demo._move_to_start_frame.call_count, 2)
        self.assertEqual(demo._move_to_start_frame.call_args_list[1].args[2], "回到顺筋起点")


if __name__ == "__main__":
    unittest.main()
