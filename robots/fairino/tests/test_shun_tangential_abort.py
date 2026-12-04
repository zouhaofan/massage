import unittest
from unittest import mock

import ft
from ft_agent_api import AgentFTMassageDemo


class ShunTangentialAbortTests(unittest.TestCase):
    def test_local_shun_retry_retracts_and_checks_ik_before_approaching(self):
        demo = object.__new__(AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        frame = {"index": 5}
        revised = dict(frame, point_mm=[1, 2, 3])
        demo._retract_to_hover = mock.Mock(return_value=True)
        demo._resolve_local_back_point = mock.Mock(return_value=revised)
        demo._back_frame_reachability_ok = mock.Mock(side_effect=[True, False])
        demo._move_to_hover_for_force = mock.Mock(return_value=True)
        demo._approach_to_target_force = mock.Mock(return_value=(5.0, True))

        self.assertEqual(demo._retry_shun_contact_from_hover(frame, [frame], "顺筋点6"), (revised, 5.0, True))
        self.assertEqual(demo._retry_shun_contact_from_hover(frame, [frame], "顺筋点6"), (frame, -20.0, False))
        demo._approach_to_target_force.assert_called_once_with(revised, "顺筋点6 重新贴合")

    def test_back_slide_reduces_pressure_above_old_threshold_and_continues(self):
        demo = object.__new__(AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo.force_target_n = 10.0
        demo._pose_from_frame_offset = mock.Mock(
            side_effect=lambda frame, offset: [frame["point_mm"][0], 0, offset, 0, 0, 0]
        )
        demo._move_force_pose_checked = mock.Mock(return_value=True)
        readings = iter([10.1, 16.0, 10.1])

        def pressure_sample(_):
            pressure = next(readings, 10.1)
            return pressure, [0, 0, -pressure]

        demo._read_force_axis = pressure_sample
        start = {"point_mm": [0, 0, 0], "tool_z_unit": [0, 0, 1],
                 "split_axis_unit": [0, 1, 0], "base_pose": [0, 0, 0]}
        end = dict(start, point_mm=[24, 0, 0])
        record_retract = mock.Mock()
        offset, ok = demo._slide_back_shun_subsegment(start, end, 31.5, "点10", record_retract)

        self.assertTrue(ok)
        moves = [call.args[0] for call in demo._move_force_pose_checked.call_args_list]
        self.assertEqual([move[0] for move in moves[:2]], [2.0, 2.0])
        self.assertLess(offset, 31.5)
        self.assertEqual(record_retract.call_args.args[0]["point_mm"][0], 24.0)

    def test_back_slide_pauses_progress_to_relieve_pressure_and_rechecks(self):
        for readings, expect_success in (([10.2, 12.1, 10.7, 10.1, 10.1, 10.1, 10.1], True),
                                         ([10.2, 12.1, 12.3, 12.4, 12.6], False)):
            with self.subTest(expect_success=expect_success):
                demo = object.__new__(AgentFTMassageDemo)
                demo.hover_height_mm = 20.0
                demo.force_approach_max_offset_mm = 35.0
                demo.force_target_n = 10.0
                demo._pose_from_frame_offset = mock.Mock(
                    side_effect=lambda frame, offset: [frame["point_mm"][0], 0, offset, 0, 0, 0]
                )
                demo._move_force_pose_checked = mock.Mock(return_value=True)
                demo._release_shun_contact = mock.Mock(return_value=(-20.0, True))
                demo._recontact_shun_after_release = mock.Mock(return_value=(24.6, False))
                demo._read_force_axis = mock.Mock(
                    side_effect=[(pressure, [0, 2, -pressure]) for pressure in readings]
                )
                start = {"point_mm": [0, 0, 0], "tool_z_unit": [0, 0, 1],
                         "split_axis_unit": [0, 1, 0], "base_pose": [0, 0, 0]}
                end = dict(start, point_mm=[8, 0, 0])
                offset, ok = demo._slide_back_shun_subsegment(start, end, 26.1, "点7", mock.Mock())

                self.assertEqual(ok, expect_success)
                moves = [call.args[0] for call in demo._move_force_pose_checked.call_args_list]
                self.assertEqual([move[0] for move in moves],
                                 [2.0, 2.0, 3.0, 5.0, 8.0] if expect_success else [2.0] * 4)
                self.assertAlmostEqual(offset, 25.6 if expect_success else 24.6)
                self.assertEqual(demo._release_shun_contact.call_count, int(not expect_success))
                self.assertEqual(demo._recontact_shun_after_release.call_count, int(not expect_success))

    def test_back_slide_halves_the_step_after_pressure_rises_below_limit(self):
        demo = object.__new__(AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo.force_target_n = 10.0
        demo._pose_from_frame_offset = lambda frame, offset: [frame["point_mm"][0], 0, offset, 0, 0, 0]
        demo._move_force_pose_checked = mock.Mock(return_value=True)
        readings = iter([10.0, 11.2, 11.1, 10.9])
        def pressure_sample(_):
            pressure = next(readings, 10.9)
            return pressure, [0, 16, -pressure]
        demo._read_force_axis = pressure_sample
        start = {"point_mm": [0, 0, 0], "tool_z_unit": [0, 0, 1],
                 "split_axis_unit": [0, 1, 0], "base_pose": [0, 0, 0]}
        end = dict(start, point_mm=[12, 0, 0])

        _, ok = demo._slide_back_shun_subsegment(start, end, 29.7, "点6", mock.Mock())

        self.assertTrue(ok)
        moves = [call.args[0][0] for call in demo._move_force_pose_checked.call_args_list]
        self.assertEqual(moves[:3], [2.0, 3.0, 5.0])
        self.assertEqual(moves[-1], 12.0)

    def test_generic_lateral_limit_applies_to_the_combined_force(self):
        with mock.patch.object(ft, "FORCE_SOFTWARE_NORMAL_LIMIT_N", 90.0), mock.patch.object(
            ft, "FORCE_SOFTWARE_TANGENTIAL_LIMIT_N", 90.0
        ):
            controller = ft.Ros2ForceController(mock.Mock(), target_force_n=10.0)
        controller.read = mock.Mock(side_effect=[
            [54.0, 72.0, -10.0, 0, 0, 0],
            [54.0, 72.1, -10.0, 0, 0, 0],
        ])
        controller.stop = mock.Mock()
        controller._stop_robot_motion = mock.Mock()

        self.assertEqual(controller.check_limits("顺筋")[:2], [54.0, 72.0])
        controller.stop.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "软件横向力限触发"):
            controller.check_limits("顺筋")
        controller.stop.assert_called_once_with("软件横向力限触发")

    def test_interpolated_tcp_orientation_matches_approach_axis(self):
        frames = []
        for index, pose in enumerate(([-153.65, -70.97, -33.748], [-159.42, -61.96, -33.748])):
            frames.append({
                "index": index,
                "base_pose": pose,
                "point_mm": [790.0, 45.0 * index, 100.0],
                "tool_z_unit": ft._tool_z_unit_from_rpy(*pose),
                "split_axis_unit": [0.0, 0.0, 1.0],
            })

        for fraction in (0.25, 0.5, 0.75):
            with self.subTest(fraction=fraction):
                frame = ft._interpolate_shun_frame(*frames, fraction)
                angle = ft._angle_between_unit_vectors(
                    frame["tool_z_unit"], ft._tool_z_unit_from_rpy(*frame["base_pose"])
                )
                self.assertLess(angle, 1e-4)

    def test_unload_checks_each_axis_against_the_common_limit(self):
        demo = object.__new__(AgentFTMassageDemo)
        demo.force_controller = mock.Mock()
        demo.force_controller.check_limits.side_effect = [
            [5.0, 5.0, -5.0, 0, 0, 0], [5.1, 0, -1, 0, 0, 0],
        ]
        with mock.patch.object(ft, "FORCE_RELEASE_TIMEOUT_S", 0), mock.patch.object(
            ft, "FORCE_RELEASE_LIMIT_N", 5.0
        ):
            self.assertTrue(demo._wait_force_released("顺筋卸力"))
            self.assertFalse(demo._wait_force_released("顺筋卸力"))

    def test_short_unload_falls_back_to_hover_and_requires_force_confirmation(self):
        for hover_released in (True, False):
            with self.subTest(hover_released=hover_released):
                demo = object.__new__(AgentFTMassageDemo)
                demo.hover_height_mm = 20.0
                demo._pose_from_frame_offset = mock.Mock(side_effect=lambda frame, offset: offset)
                demo._move_force_pose_checked = mock.Mock(return_value=True)
                demo._wait_force_released = mock.Mock(side_effect=[False, hover_released])
                with mock.patch.object(ft, "FORCE_SHUN_RELEASE_LIFT_MM", 4.0), mock.patch.object(
                    ft, "FORCE_SHUN_RELEASE_DWELL_S", 0.0
                ):
                    self.assertEqual(demo._release_shun_contact({}, 14.9, "顺筋"), (-20.0, hover_released))
                self.assertEqual(demo._move_force_pose_checked.call_args.args[0], -20.0)

    def test_motion_failure_retracts_before_skipping_to_next_point(self):
        demo = object.__new__(AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo._set_agent_control_context = mock.Mock()
        demo._control_checkpoint = mock.Mock(return_value=None)
        demo._pose_from_frame_offset = mock.Mock(return_value=[0.0] * 6)
        demo._move_to_hover_for_force = mock.Mock(return_value=True)
        demo._approach_to_target_force = mock.Mock(return_value=(1.0, True))
        demo._move_force_pose_checked = mock.Mock(side_effect=[False, True, True, True])
        demo.force_controller = mock.Mock()
        demo.force_controller.check_limits.return_value = [0.0] * 6
        demo._hold_target_force = mock.Mock(return_value=(1.0, True))
        demo.update_preview_status = mock.Mock()

        with mock.patch.object(ft, "LASTTIME_ROS2_FORCE", True), mock.patch.object(
            ft, "_subdivide_shun_edge", side_effect=lambda _previous, frame, _length: [frame]
        ), mock.patch.object(ft, "FORCE_SHUN_RECONTACT", False), mock.patch.object(
            ft, "FT_CONTINUE_ON_POINT_ERROR", True
        ):
            result = demo._execute_shun_jin([{"index": 0}, {"index": 1}])

        self.assertFalse(result)
        self.assertEqual(demo._move_force_pose_checked.call_args_list[1].args[1], "顺筋点1移动失败回悬空位")
        demo.force_controller.check_limits.assert_called_once()

    def test_generic_lateral_limit_stops_shun_before_recontact(self):
        demo = object.__new__(AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.massage_target = "back"
        demo.last_trajectory_path = "locked.json"
        demo._resolve_shun_local_back_point = mock.Mock()
        demo._set_agent_control_context = mock.Mock()
        demo._control_checkpoint = mock.Mock(return_value=None)
        demo._pose_from_frame_offset = mock.Mock(return_value=[0.0] * 6)
        demo._move_to_hover_for_force = mock.Mock(return_value=True)
        demo._approach_to_target_force = mock.Mock(return_value=(1.0, True))
        demo._move_force_pose_checked = mock.Mock(return_value=True)
        demo.force_controller = mock.Mock()
        demo.force_controller.check_limits.side_effect = RuntimeError("软件横向力限触发")
        demo._release_shun_contact = mock.Mock(return_value=(-3.0, True))
        demo._recontact_shun_after_release = mock.Mock(return_value=(1.0, True))
        demo._hold_target_force = mock.Mock(side_effect=lambda _frame, _split, offset, _duration, _context: (offset, True))
        demo.update_preview_status = mock.Mock()
        frames = [{"index": index} for index in range(3)]
        frames[0]["back_local_recheck"] = True

        with mock.patch.object(ft, "LASTTIME_ROS2_FORCE", True), mock.patch.object(
            ft, "_subdivide_shun_edge", side_effect=lambda _previous, frame, _length: [frame]
        ), mock.patch.object(ft, "FORCE_SHUN_RECONTACT", False), mock.patch.dict(
            "os.environ", {}, clear=True,
        ):
            result = demo._execute_shun_jin(frames)

        self.assertFalse(result)
        demo._resolve_shun_local_back_point.assert_not_called()
        demo._release_shun_contact.assert_not_called()
        demo._recontact_shun_after_release.assert_not_called()
        demo.force_controller.check_limits.assert_called_once()
        demo._move_force_pose_checked.assert_called_with([0.0] * 6, "顺筋结束回悬空位")


if __name__ == "__main__":
    unittest.main()
