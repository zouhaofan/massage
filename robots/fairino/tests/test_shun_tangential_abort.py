import unittest
from unittest import mock

import ft
from ft_agent_api import AgentFTMassageDemo


class ShunTangentialAbortTests(unittest.TestCase):
    def test_back_slide_corrects_offset_then_stops_at_sampled_overpressure(self):
        demo = object.__new__(AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo.force_target_n = 10.0
        demo._pose_from_frame_offset = mock.Mock(
            side_effect=lambda frame, offset: [frame["point_mm"][0], 0, offset, 0, 0, 0]
        )
        demo._move_force_pose_checked = mock.Mock(return_value=True)
        demo._read_force_axis = mock.Mock(side_effect=[
            (10.1, [0, 0, -10.1]),
            (12.6, [0, 2, -12.6]),
            (27.6, [0, 8.5, -27.6]),
        ])
        start = {"point_mm": [0, 0, 0], "tool_z_unit": [0, 0, 1],
                 "split_axis_unit": [0, 1, 0], "base_pose": [0, 0, 0]}
        end = dict(start, point_mm=[24, 0, 0])
        record_retract = mock.Mock()
        offset, ok = demo._slide_back_shun_subsegment(start, end, 31.5, "点10", record_retract)

        self.assertFalse(ok)
        moves = [call.args[0] for call in demo._move_force_pose_checked.call_args_list]
        self.assertEqual([move[0] for move in moves], [4.0, 4.0])
        self.assertLess(offset, 31.5)
        self.assertEqual(record_retract.call_args.args[0]["point_mm"][0], 4.0)

    def test_back_slide_pauses_progress_to_relieve_pressure_and_rechecks(self):
        for readings, expect_success in (([10.2, 12.1, 10.7, 10.1], True),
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
                                 [4.0, 4.0, 8.0] if expect_success else [4.0] * 4)
                self.assertAlmostEqual(offset, 25.6 if expect_success else 24.6)

    def test_tangential_trigger_tracks_current_force_target(self):
        demo = object.__new__(AgentFTMassageDemo)
        demo.force_controller = mock.Mock()
        for target in (5.0, 10.0):
            demo.force_target_n = target
            for force, release in ((target - 0.1, False), (target, True)):
                with self.subTest(target=target, force=force):
                    demo.force_controller.check_limits.return_value = [force, 0, 0, 0, 0, 0]
                    self.assertEqual(demo._check_shun_tangential_force("顺筋"), (force, release))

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

    def test_unload_rejects_residual_shear_even_when_each_axis_is_small(self):
        demo = object.__new__(AgentFTMassageDemo)
        demo.force_controller = mock.Mock()
        demo.force_controller.check_limits.return_value = [2.5, 2.5, -1, 0, 0, 0]
        with mock.patch.object(ft, "FORCE_RELEASE_TIMEOUT_S", 0):
            self.assertFalse(demo._wait_force_released("顺筋卸力", tangent_limit_n=3.0))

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
        demo._check_shun_tangential_force = mock.Mock(return_value=(0.0, False))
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
        self.assertEqual(demo._check_shun_tangential_force.call_count, 1)

    def test_repeated_tangential_release_stops_before_another_recontact(self):
        demo = object.__new__(AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo._set_agent_control_context = mock.Mock()
        demo._control_checkpoint = mock.Mock(return_value=None)
        demo._pose_from_frame_offset = mock.Mock(return_value=[0.0] * 6)
        demo._move_to_hover_for_force = mock.Mock(return_value=True)
        demo._approach_to_target_force = mock.Mock(return_value=(1.0, True))
        demo._move_force_pose_checked = mock.Mock(return_value=True)
        demo._check_shun_tangential_force = mock.Mock(side_effect=[(4.0, True), (5.0, True)])
        demo._release_shun_contact = mock.Mock(return_value=(-3.0, True))
        demo._recontact_shun_after_release = mock.Mock(return_value=(1.0, True))
        demo._hold_target_force = mock.Mock(side_effect=lambda _frame, _split, offset, _duration, _context: (offset, True))
        demo.update_preview_status = mock.Mock()
        frames = [{"index": index} for index in range(3)]

        with mock.patch.object(ft, "LASTTIME_ROS2_FORCE", True), mock.patch.object(
            ft, "_subdivide_shun_edge", side_effect=lambda _previous, frame, _length: [frame]
        ), mock.patch.object(ft, "FORCE_SHUN_RECONTACT", False):
            result = demo._execute_shun_jin(frames)

        self.assertFalse(result)
        self.assertEqual(demo._release_shun_contact.call_count, 2)
        demo._recontact_shun_after_release.assert_called_once()
        self.assertEqual(demo._check_shun_tangential_force.call_count, 2)
        demo._move_force_pose_checked.assert_called_with([0.0] * 6, "顺筋结束回悬空位")


if __name__ == "__main__":
    unittest.main()
