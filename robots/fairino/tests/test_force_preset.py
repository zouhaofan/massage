import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import ft_agent_api
import ft_agent_process
from massage_methods.roufa import RouFaConfig, config_from_environment


class SessionForceOverrideTests(unittest.TestCase):
    def test_confirmed_session_force_overrides_each_action_default(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.massage_target = "back"
        demo.session_force_target_n = 1.5

        self.assertEqual(demo._force_target_for_session_action("point_actions"), 1.5)
        self.assertEqual(demo._force_target_for_session_action("shun_jin"), 1.5)

    def test_unconfirmed_session_keeps_existing_per_action_defaults(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.massage_target = "back"
        demo.session_force_target_n = None

        with mock.patch.object(
            ft_agent_api.ft,
            "_force_target_for_massage_action",
            side_effect=lambda _target, _action: 10.0,
        ):
            self.assertEqual(
                demo._force_target_for_session_action("point_actions"), 10.0
            )
            self.assertEqual(demo._force_target_for_session_action("shun_jin"), 10.0)

    def test_combined_back_session_preserves_confirmed_force_for_shun(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.massage_target = "back"
        demo.session_force_target_n = 20.0

        with mock.patch.object(
            ft_agent_api.ft, "_force_target_for_massage_action", return_value=10.0
        ):
            self.assertEqual(demo._force_target_for_session_action("point_actions"), 20.0)
            self.assertEqual(demo._force_target_for_session_action("shun_jin"), 20.0)

    def test_roufa_defaults_to_ten_newtons(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(RouFaConfig().force_target_n, 10.0)
            settings = config_from_environment()
            self.assertEqual(settings.force_target_n, 10.0)
            self.assertEqual(settings.circle_duration_s, 1.8)
            self.assertEqual(settings.motion_speed_percent, 3.5)

    def test_execute_cli_distinguishes_value_from_confirmed_override(self):
        parser = ft_agent_process.build_parser()
        common = [
            "execute",
            "--session-id",
            "test-session",
            "--trajectory-path",
            "trajectory.json",
            "--state-path",
            "state.json",
            "--control-path",
            "control.json",
            "--result-path",
            "result.json",
            "--force-target-n",
            "1.5",
        ]

        default_args = parser.parse_args(common)
        override_args = parser.parse_args(common + ["--force-target-override"])

        self.assertFalse(default_args.force_target_override)
        self.assertTrue(override_args.force_target_override)


class AgentContinuousPointMotionTests(unittest.TestCase):
    def test_dummy_limit_worker_cannot_use_the_normal_execution_entry(self):
        state_dir = Path(ft_agent_process.__file__).resolve().parent / "ft_agent_state"
        common = [
            "--session-id", "test",
            "--target", "back",
            "--trajectory-path", "locked.json",
            "--actions", "dummy_limit_pilot",
            "--state-path", str(state_dir / "current_session.json"),
            "--control-path", str(state_dir / "current_control.json"),
            "--result-path", str(state_dir / "results" / "test.json"),
        ]
        with mock.patch.object(ft_agent_process, "run_execute") as runner, mock.patch.dict(
            "os.environ", {"MASSAGE_TRIAL_MODE": "1"}
        ):
            with self.assertRaises(SystemExit) as normal_exit:
                ft_agent_process.main(["execute", *common])
            with self.assertRaises(SystemExit) as trial_exit:
                ft_agent_process.main(["dummy-limit", *common, "--force-trial-directory", "trial"])
            self.assertEqual(normal_exit.exception.code, 2)
            self.assertEqual(trial_exit.exception.code, 2)
            runner.assert_not_called()

    def test_opening_uses_locked_frames_without_visual_recheck(self):
        for action, pilot_path in (("shun_jin", None), ("rou_fa", None), ("dian_jin", "pilot")):
            with self.subTest(action=action, pilot_path=pilot_path):
                demo = ft_agent_api.AgentFTMassageDemo("back")
                demo.massage_frames = [{"index": 0, "point_mm": [0, 0, 0]}]
                demo.last_trajectory_path = "locked.json"
                demo._build_session_safe_pose = mock.Mock(return_value=([0.0] * 6, False))
                demo._move_to_initial_safe_pose = mock.Mock(return_value=True)
                demo._pose_from_frame_offset = mock.Mock(return_value=[0.0] * 6)
                demo._current_pose_close_to = mock.Mock(return_value=(False, 99.0, 0.0))
                demo.update_preview_status = mock.Mock()
                demo._recapture_back_contact_frames = mock.Mock()
                demo._redetect_back_contact_frames = mock.Mock()
                demo._activate_back_posture_seed = mock.Mock(return_value=True)
                demo._adjust_leg_frames_for_reachability = mock.Mock(return_value=True)
                demo._adjust_back_frames_for_reachability = mock.Mock(return_value=False)
                demo._run_dummy_limit_pilot = mock.Mock(return_value=bool(pilot_path))

                with mock.patch.dict("os.environ", {"FT_ROU_FA_ENABLED": "1"}, clear=True):
                    result = demo.execute_massage_actions([action], dummy_limit_directory=pilot_path)
                    self.assertEqual(result, bool(pilot_path))

                demo._recapture_back_contact_frames.assert_not_called()
                demo._redetect_back_contact_frames.assert_not_called()
                if pilot_path is None:
                    demo._adjust_back_frames_for_reachability.assert_called_once_with()
                else:
                    demo._run_dummy_limit_pilot.assert_called_once_with(demo.massage_frames, None, pilot_path)
                self.assertEqual(demo.last_trajectory_path, "locked.json")

    def test_opening_recheck_redetects_once_before_motion_preflight(self):
        for action in ("shun_jin", "rou_fa"):
            for retry_ok in (True, False):
                with self.subTest(action=action, retry_ok=retry_ok):
                    demo = ft_agent_api.AgentFTMassageDemo("back")
                    demo.massage_frames = [{"index": 0, "point_mm": [0, 0, 0]}]
                    demo.last_trajectory_path = "old.json"
                    demo._build_session_safe_pose = mock.Mock(return_value=([0.0] * 6, False))
                    demo._move_to_initial_safe_pose = mock.Mock(return_value=True)
                    demo._pose_from_frame_offset = mock.Mock(return_value=[0.0] * 6)
                    demo._current_pose_close_to = mock.Mock(return_value=(False, 99.0, 0.0))
                    demo.update_preview_status = mock.Mock()
                    demo._recapture_back_contact_frames = mock.Mock(side_effect=RuntimeError("偏移"))
                    frames = [{"index": 0, "point_mm": [20, 0, 0]}]
                    demo._redetect_back_contact_frames = mock.Mock(
                        return_value=((frames, 0.0, 0.0, 0.0), "new.json"),
                        side_effect=None if retry_ok else RuntimeError("新轨迹不稳定"),
                    )
                    demo._activate_back_posture_seed = mock.Mock(return_value=False)
                    control = mock.Mock()
                    control.checkpoint.return_value = "continue"

                    with mock.patch.dict("os.environ", {"FT_ROU_FA_ENABLED": "1", "FT_BACK_VISUAL_RECHECK": "1"}):
                        self.assertFalse(demo.execute_massage_actions([action], control=control))

                    demo._redetect_back_contact_frames.assert_called_once()
                    if retry_ok:
                        self.assertEqual(demo.massage_frames, frames)
                        self.assertEqual(control.checkpoint.call_args.args[0]["trajectory_path"], "new.json")
                        demo._activate_back_posture_seed.assert_called_once()
                    else:
                        self.assertEqual(demo.last_trajectory_path, "old.json")
                        self.assertIn("自动重检未通过", demo.last_action_report["error"])
                        demo._activate_back_posture_seed.assert_not_called()

    def test_automatic_redetection_saves_only_after_two_captures_agree(self):
        demo = ft_agent_api.AgentFTMassageDemo("back")
        for displacements, expected_captures, accepted in (
            ((0, 1), 2, True),
            ((0, None, 20, 21), 4, True),
            ((0, 20, 21), 3, True),
            ((0, 20, 0, 20), 4, False),
        ):
            with self.subTest(displacements=displacements):
                probe = mock.Mock()
                checkpoint = mock.Mock()
                captures = iter(displacements)

                def capture(**_):
                    displacement = next(captures)
                    if displacement is None:
                        return False
                    probe.demo.massage_frames = [
                        {"index": i, "point_mm": [30 * i, displacement, 0], "tool_z_unit": [0, 0, 1]}
                        for i in range(3)
                    ]
                    return True

                probe.demo.capture_back_trajectory.side_effect = capture
                with mock.patch.object(ft_agent_api, "FTMassageAgentInterface", return_value=probe):
                    if accepted:
                        alignment, _ = demo._redetect_back_contact_frames(checkpoint)
                        self.assertEqual(alignment[0], probe.demo.massage_frames)
                        probe.demo.save_current_trajectory.assert_called_once()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "已用完 4 轮采集"):
                            demo._redetect_back_contact_frames(checkpoint)
                        probe.demo.save_current_trajectory.assert_not_called()
                self.assertEqual(checkpoint.call_count, expected_captures)
                self.assertEqual(probe.demo.capture_back_trajectory.call_count, expected_captures)
                probe.close_vision.assert_called_once()

    def test_back_recheck_requires_coherent_displacements_and_normals(self):
        align = ft_agent_api.AgentFTMassageDemo._back_contact_alignment
        locked = [
            {"index": i, "point_mm": [float(i * 30), 0.0, 0.0], "tool_z_unit": [0, 0, 1]}
            for i in range(3)
        ]
        shifted = [dict(frame, point_mm=[frame["point_mm"][0], 6.0, 0.0]) for frame in locked]
        frames, shift, residual, normal_change = align(locked, shifted[::-1])
        self.assertEqual(frames, shifted)
        self.assertEqual((shift, residual, normal_change), (6.0, 0.0, 0.0))
        with self.assertRaisesRegex(RuntimeError, "点号不完整"):
            align(locked, shifted[:-1])
        with self.assertRaisesRegex(RuntimeError, "局部偏差"):
            align(locked, shifted[:2] + [dict(shifted[2], point_mm=[60.0, 0.0, 0.0])])
        with self.assertRaisesRegex(RuntimeError, "法向"):
            align(locked, shifted[:2] + [dict(shifted[2], tool_z_unit=[0, 1, 0])])

    def test_back_recheck_defers_one_missing_sample_without_renumbering_the_route(self):
        align = ft_agent_api.AgentFTMassageDemo._back_contact_alignment
        locked = [
            {"index": i, "sample_index": i, "point_mm": [30.0 * i, 0, 0], "tool_z_unit": [0, 0, 1]}
            for i in range(10)
        ]
        fresh = [
            dict(frame, index=i)
            for i, frame in enumerate(frame for frame in locked if frame["sample_index"] != 4)
        ]
        revised, *_ = align(locked, fresh, allow_isolated=True)
        self.assertEqual([frame["index"] for frame in revised], list(range(10)))
        self.assertEqual([frame["index"] for frame in revised if frame.get("back_local_recheck")], [4])
        with self.assertRaisesRegex(RuntimeError, "点位变化过大"):
            align(
                locked, [dict(frame, point_mm=[frame["point_mm"][0], 15, 0]) for frame in fresh],
                allow_isolated=True,
            )

    def test_local_recheck_limits_adjustment_to_the_locked_normal(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.massage_target = "back"
        demo.last_trajectory_path = "locked.json"
        demo._motion_axes_from_frame = mock.Mock(return_value=([0, 0, 1], [1, 0, 0]))
        frames = [
            {"index": i, "pixel": [30 * i, 100], "point_mm": [30.0 * i, 0, 0], "back_local_recheck": True}
            for i in range(3)
        ]
        samples = {"captured": 7, "timeouts": 0, "counts": {1: (6, 5)}}
        demo._sample_local_back_depth = mock.Mock(return_value=({1: np.array([31.0, 2.0, 3.0])}, samples))

        revised = demo._resolve_local_back_point(frames[1], frames)

        self.assertEqual(revised["point_mm"], [30.0, 0.0, 3.0])
        self.assertNotIn("back_local_recheck", revised)
        for counts, reason in (((2, 2), "有效深度不足"), ((6, 2), "有效深度不一致")):
            demo._sample_local_back_depth.return_value = ({}, dict(samples, counts={1: counts}))
            with mock.patch("builtins.print") as log:
                self.assertIsNone(demo._resolve_local_back_point(frames[1], frames))
            self.assertIn(reason, log.call_args.args[0])
            self.assertIn(f"有效={counts[0]}", log.call_args.args[0])
        demo._sample_local_back_depth.return_value = ({1: np.array([30.0, 0.0, 6.0])}, samples)
        with mock.patch("builtins.print") as log:
            self.assertIsNone(demo._resolve_local_back_point(frames[1], frames))
        self.assertIn("法向=+6.00mm", log.call_args.args[0])
        demo._sample_local_back_depth.return_value = ({
            frame["index"]: np.asarray(frame["point_mm"]) + [0, 0, 15] for frame in frames
        }, samples)
        with self.assertRaises(ft_agent_api.BackTrajectoryMoved):
            demo._resolve_local_back_point(frames[1], frames)

    def test_roufa_preflight_accepts_short_high_transit(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo.last_action_report = {"status": "running"}
        demo.robot = mock.Mock(default_ik_config=-1)
        demo.robot.inverse_kin_joints_deg.return_value = (0, [0.0] * 6)
        demo._pose_ik_ok = mock.Mock(return_value=True)
        demo._roufa_pose_from_frame = mock.Mock(return_value=[0.0] * 6)
        demo._pose_from_frame_offset = mock.Mock(
            side_effect=lambda frame, _offset: [
                71.1 * frame["index"], 0.0, 0.0,
                9.0 * frame["index"], 0.0, 0.0,
            ]
        )

        result = demo._validate_roufa_reachability(
            [{"index": 0}, {"index": 1}], RouFaConfig()
        )

        self.assertTrue(result)
        self.assertGreater(demo._pose_ik_ok.call_count, 20)

    def test_roufa_preflight_rejects_joint_jump(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo.last_action_report = {"status": "running"}
        demo.robot = mock.Mock(default_ik_config=-1)
        demo.robot.inverse_kin_joints_deg.side_effect = lambda pose, config: (
            0, [10.0 if pose[0] > 0 else 0.0] * 6
        )
        demo._pose_ik_ok = mock.Mock(return_value=True)
        demo._roufa_pose_from_frame = mock.Mock(return_value=[0.0] * 6)
        demo._pose_from_frame_offset = mock.Mock(
            side_effect=lambda frame, _offset: [
                10.0 * frame["index"], 0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        )

        result = demo._validate_roufa_reachability(
            [{"index": 0}, {"index": 1}], RouFaConfig()
        )

        self.assertFalse(result)
        self.assertIn("细分后关节跳变仍为 10.0°", demo.last_action_report["error"])

    def test_roufa_transit_refines_joint_step_and_checks_midpoint_clearance(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.massage_target = "back"
        demo.hover_height_mm = 20.0
        demo.robot = mock.Mock(default_ik_config=6)
        demo.robot.inverse_kin_joints_deg.side_effect = lambda pose, config: (
            0, [1.04 * pose[0], 0, 0, 0, 0, 0]
        )
        start = [0.0] * 6
        end = [5.0, 0, 0, 0, 0, 0]
        midpoint = [2.5, 0, 0, 0, 0, 0]
        frames = [{"point_mm": [0.0] * 3}]
        demo._roufa_tip_clearance_mm = mock.Mock(return_value=25.0)

        demo._check_roufa_transit_route(start, [end], frames, RouFaConfig(), "转场")
        demo.robot.inverse_kin_joints_deg.assert_has_calls([
            mock.call(start, config=6), mock.call(end, config=6),
        ])
        self.assertEqual(demo.robot.inverse_kin_joints_deg.call_count, 2)

        demo.robot.inverse_kin_joints_deg.reset_mock()
        config = RouFaConfig(transit_joint_step_deg=5.0)
        demo._check_roufa_transit_route(start, [end], frames, config, "转场")
        demo.robot.inverse_kin_joints_deg.assert_has_calls([
            mock.call(start, config=6), mock.call(end, config=6), mock.call(midpoint, config=6),
        ])
        demo._roufa_tip_clearance_mm.assert_called_with(midpoint, frames)

        demo._roufa_tip_clearance_mm.side_effect = [25.0, 19.9]
        with self.assertRaisesRegex(ValueError, "细分中点.*悬空要求"):
            demo._check_roufa_transit_route(start, [end], frames, config, "转场")

    def test_roufa_preflight_checks_multi_leg_route_beyond_old_total_limit(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo.last_action_report = {"status": "running"}
        demo.robot = mock.Mock(default_ik_config=6)
        demo.robot.inverse_kin_joints_deg.side_effect = lambda pose, config: (
            0, [pose[0] / 20.0] * 6
        )
        demo._pose_ik_ok = mock.Mock(return_value=True)
        demo._roufa_pose_from_frame = mock.Mock(return_value=[0.0] * 6)
        demo._pose_from_frame_offset = mock.Mock(
            side_effect=lambda frame, _offset: [
                300.0 * frame["index"], 0.0, 0.0,
                120.0 * frame["index"], 0.0, 0.0,
            ]
        )

        result = demo._validate_roufa_reachability(
            [{"index": 0}, {"index": 1}], RouFaConfig()
        )

        self.assertTrue(result)
        start = [0.0] * 6
        target = [300.0, 0, 0, 120.0, 0, 0]
        legs = demo._roufa_high_transit_targets(start, target, RouFaConfig())
        self.assertEqual(len(legs), 3)
        self.assertEqual(legs[-1], target)
        for endpoint in legs:
            demo.robot.inverse_kin_joints_deg.assert_any_call(endpoint, config=6)
            self.assertLessEqual(abs(endpoint[0] - start[0]), 130.0)
            self.assertLessEqual(abs(endpoint[3] - start[3]), 50.0)
            start = endpoint

    def test_roufa_preflight_splits_moderate_high_transit(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo.last_action_report = {"status": "running"}
        demo.robot = mock.Mock(default_ik_config=-1)
        demo.robot.inverse_kin_joints_deg.side_effect = lambda pose, config: (
            0, [float(pose[0]) / 20.0] * 6
        )
        demo._pose_ik_ok = mock.Mock(return_value=True)
        demo._roufa_pose_from_frame = mock.Mock(return_value=[0.0] * 6)
        demo._pose_from_frame_offset = mock.Mock(
            side_effect=lambda frame, _offset: [
                138.6 * frame["index"], 0.0, 0.0,
                58.4 * frame["index"], 0.0, 0.0,
            ]
        )

        self.assertTrue(demo._validate_roufa_reachability(
            [{"index": 0}, {"index": 1}], RouFaConfig()
        ))
        legs = demo._roufa_high_transit_targets(
            [0.0] * 6, [138.6, 0.0, 0.0, 58.4, 0.0, 0.0], RouFaConfig()
        )
        self.assertEqual(len(legs), 2)
        self.assertAlmostEqual(legs[0][0], 69.3)

    def test_roufa_tool_tip_clearance_uses_body_segment_not_only_points(self):
        frames = [
            {"point_mm": [-10.0, 0.0, 0.0]},
            {"point_mm": [10.0, 0.0, 0.0]},
        ]
        clearance = ft_agent_api.AgentFTMassageDemo._roufa_tip_clearance_mm(
            [0.0, 0.0, -95.0, 0.0, 0.0, 0.0], frames
        )
        self.assertAlmostEqual(clearance, 15.0)

    def test_roufa_preflight_refuses_to_cross_missing_back_points(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.massage_target = "back"
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo.last_action_report = {"status": "running"}
        demo.robot = mock.Mock(default_ik_config=6)
        demo.robot.inverse_kin_joints_deg.return_value = (0, [0.0] * 6)
        demo._pose_ik_ok = mock.Mock(return_value=True)
        demo._roufa_tip_clearance_mm = mock.Mock(return_value=25.0)
        demo._roufa_pose_from_frame = mock.Mock(return_value=[0.0] * 6)
        demo._pose_from_frame_offset = mock.Mock(
            side_effect=lambda frame, _offset: [
                float(frame["point_mm"][0]), 0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        )

        frames = [
            {"index": 0, "point_mm": [0.0, 0.0, 0.0]},
            {"index": 2, "point_mm": [97.0, 0.0, 0.0]},
        ]
        self.assertTrue(demo._validate_roufa_reachability(frames, RouFaConfig()))
        self.assertFalse(demo._validate_roufa_reachability(frames, RouFaConfig(back_point_gap_limit_mm=80.0)))
        self.assertIn("超过 80mm", demo.last_action_report["error"])

        frames[-1]["point_mm"][0] = 100.1
        self.assertFalse(demo._validate_roufa_reachability(frames, RouFaConfig()))
        self.assertIn("超过 100mm，拒绝跨越缺失点", demo.last_action_report["error"])

    def test_roufa_large_high_turn_is_split_by_distance_and_angle(self):
        config = RouFaConfig()
        start = [0.0] * 6
        target = [118.8, 0.0, 0.0, 43.8, 0.0, 0.0]
        waypoints = ft_agent_api.AgentFTMassageDemo._roufa_motion_waypoints(
            start, target, config, high_transit=True
        )

        self.assertEqual(waypoints[-1], target)
        previous = start
        for waypoint in waypoints:
            distance_mm, orientation_deg = ft_agent_api.ft._servo_interpolation_metrics(
                previous, waypoint
            )
            self.assertLessEqual(distance_mm, config.motion_step_mm + 1e-6)
            self.assertLessEqual(orientation_deg, config.transit_orientation_step_deg + 1e-6)
            previous = waypoint

    def test_point_hold_uses_point_motion_path(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo.force_controller = mock.Mock(_monitor_period=0.0)
        demo._agent_control_checkpoint = mock.Mock(return_value=None)
        demo._current_force_target_n = mock.Mock(return_value=10.0)
        demo._read_force_axis = mock.Mock(return_value=(0.0, [0.0] * 6))
        demo._pose_from_frame_offset = mock.Mock(return_value=[0.0] * 6)
        demo._move_force_pose_checked = mock.Mock(return_value=True)
        demo._move_roufa_pose_checked = mock.Mock()

        with mock.patch.object(ft_agent_api.time, "time", side_effect=[0.0, 0.0, 0.0, 1.0]), mock.patch.object(
            ft_agent_api.time, "sleep"
        ):
            offset, ok = demo._hold_target_force({"index": 0}, 0.0, 0.0, 0.1, "点筋测试")

        self.assertTrue(ok)
        self.assertGreater(offset, 0.0)
        demo._move_force_pose_checked.assert_called_once()
        demo._move_roufa_pose_checked.assert_not_called()

    def test_roufa_refuses_unavailable_interpolation_without_move_cart_fallback(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.robot = mock.Mock()
        demo.robot.get_actual_tcp_pose.return_value = [0.0] * 6
        demo.robot.get_controller_tcp_pose.return_value = [0.0] * 6
        demo.robot._servo_interpolation_available = False
        demo.force_controller = mock.Mock()

        with self.assertRaisesRegex(RuntimeError, "平滑插值不可用"):
            demo._move_roufa_pose_checked(
                [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "揉法测试",
                RouFaConfig(),
                max_distance_mm=8.0,
            )

        demo.robot.MoveCartInterpolated.assert_not_called()
        demo.robot.MoveCart.assert_not_called()

    def test_roufa_guarded_move_splits_and_limits_speed(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.robot = mock.Mock()
        demo.robot.get_actual_tcp_pose.return_value = [0.0] * 6
        demo.robot.get_controller_tcp_pose.return_value = [0.0] * 6
        demo.robot._servo_interpolation_available = True
        demo.robot.MoveCartInterpolated.return_value = 0
        demo.force_controller = mock.Mock()
        demo._agent_control_checkpoint = mock.Mock(return_value=None)
        config = RouFaConfig()

        result = demo._move_roufa_pose_checked(
            [12.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "揉法高位转场",
            config,
            max_distance_mm=70.0,
        )

        self.assertTrue(result)
        self.assertEqual(demo.robot.MoveCartInterpolated.call_count, 3)
        self.assertTrue(all(
            call.kwargs["vel"] == config.motion_speed_percent
            for call in demo.robot.MoveCartInterpolated.call_args_list
        ))
        self.assertTrue(all(
            call.kwargs["controller_feedback"] is True
            for call in demo.robot.MoveCartInterpolated.call_args_list
        ))

    def test_roufa_high_transit_stops_if_contact_is_detected(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.robot = mock.Mock()
        demo.robot.get_actual_tcp_pose.return_value = [0.0] * 6
        demo.robot.get_controller_tcp_pose.return_value = [0.0] * 6
        demo.robot._servo_interpolation_available = True
        demo.force_controller = mock.Mock()
        demo.force_controller.config.software_force_limit = 90.0
        demo.force_controller.tangential_force_limit = 12.0
        demo._pose_ik_ok = mock.Mock(return_value=True)
        demo._agent_control_checkpoint = mock.Mock(return_value=None)
        demo.force_controller.check_limits.return_value = [5.1, 0.0, 0.0, 0.0, 0.0, 0.0]

        with mock.patch.object(ft_agent_api.ft, "FORCE_RELEASE_TIMEOUT_S", 0), self.assertRaisesRegex(
            RuntimeError, "高位转场检测到残余接触力"
        ):
            demo._move_roufa_pose_checked(
                [71.1, 0.0, 0.0, 9.0, 0.0, 0.0],
                "揉法高位转场",
                RouFaConfig(),
                max_distance_mm=80.0,
                max_orientation_deg=15.0,
                require_unloaded=True,
            )

        demo.robot.MoveCartInterpolated.assert_not_called()

    def test_roufa_already_at_hover_skips_zero_length_servo(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.robot = mock.Mock()
        demo.robot.get_actual_tcp_pose.return_value = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
        demo.robot.get_controller_tcp_pose.return_value = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]
        demo.robot._servo_interpolation_available = True
        demo.force_controller = mock.Mock()

        self.assertTrue(demo._move_roufa_pose_checked(
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
            "揉法悬空位", RouFaConfig(), max_distance_mm=70.0,
        ))
        demo.force_controller.check_limits.assert_called_once()
        demo.robot.MoveCartInterpolated.assert_not_called()

    def test_roufa_uses_post_approach_feedback_for_contact_step(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.robot = mock.Mock()
        demo.robot.get_actual_tcp_pose.return_value = [0.0] * 6  # stale hover
        demo.robot.get_controller_tcp_pose.return_value = [41.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        demo.robot._servo_interpolation_available = True
        demo.robot.MoveCartInterpolated.return_value = 0
        demo.force_controller = mock.Mock()
        demo._agent_control_checkpoint = mock.Mock(return_value=None)

        self.assertTrue(demo._move_roufa_pose_checked(
            [42.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "揉法接触第一段", RouFaConfig(), max_distance_mm=8.0,
        ))
        demo.robot.get_controller_tcp_pose.assert_called_once_with()
        demo.robot.MoveCartInterpolated.assert_called_once()

        demo.robot.MoveCartInterpolated.reset_mock()
        demo.robot.get_controller_tcp_pose.return_value = [float("nan")] + [0.0] * 5
        with self.assertRaisesRegex(RuntimeError, "无法读取机械臂当前位置"):
            demo._move_roufa_pose_checked(
                [42.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "揉法接触第一段", RouFaConfig(), max_distance_mm=8.0,
            )
        demo.robot.MoveCartInterpolated.assert_not_called()

    def test_roufa_waypoints_keep_equivalent_euler_branch(self):
        config = RouFaConfig()
        start = [0.0, 0.0, 0.0, 33.0, -82.0, 145.0]
        target = [10.0, 0.0, 0.0, -145.0, -98.0, -33.0]

        waypoints = ft_agent_api.AgentFTMassageDemo._roufa_motion_waypoints(
            start, target, config
        )

        self.assertEqual(len(waypoints), 2)
        self.assertAlmostEqual(waypoints[-1][3], 35.0)
        self.assertAlmostEqual(waypoints[-1][4], -82.0)
        self.assertAlmostEqual(waypoints[-1][5], 147.0)
        self.assertLess(max(abs(waypoints[0][axis] - start[axis]) for axis in range(3, 6)), 2.0)

    def test_roufa_contact_offset_uses_measured_tcp(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.robot = mock.Mock()
        demo.robot.get_controller_tcp_pose.return_value = [0.0, 0.0, 5.5, 0.0, 0.0, 0.0]
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo._motion_axes_from_frame = mock.Mock(return_value=([0, 0, 1], [1, 0, 0]))
        frame = {"point_mm": [0.0, 0.0, 110.0]}

        measured = demo._roufa_sync_contact_offset(frame, 5.0, RouFaConfig(), "揉法贴近")

        self.assertAlmostEqual(measured, 5.5)
        demo.robot.get_controller_tcp_pose.return_value = [6.0, 0.0, 5.5, 0.0, 0.0, 0.0]
        with self.assertRaisesRegex(RuntimeError, "横向偏差=6.0mm"):
            demo._roufa_sync_contact_offset(frame, 5.0, RouFaConfig(), "揉法贴近")

    def test_continuous_roufa_bounds_normal_correction_to_five_mm(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.force_controller = mock.Mock()
        demo.force_controller.continuous_roufa.return_value = {
            "normal_correction_mm": 0.0,
            "elapsed_s": 3.5,
            "force": [0.0, 0.0, -10.0, 0.0, 0.0, 0.0],
        }
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo._motion_axes_from_frame = mock.Mock(return_value=([0, 0, 1], [1, 0, 0]))
        demo._roufa_sync_contact_offset = mock.Mock(return_value=27.0)

        self.assertEqual(demo._run_roufa_continuous_circle(
            {"index": 0}, 27.0, RouFaConfig(), "揉法测试"
        ), 27.0)
        args = demo.force_controller.continuous_roufa.call_args.args
        self.assertEqual(args[5:8], (-5.0, 5.0, "揉法测试"))
        demo.force_controller.check_limits.assert_called_once_with("揉法测试 结束检查")

    def test_roufa_high_transit_uses_configured_speed(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.robot = mock.Mock()
        demo.robot.get_actual_tcp_pose.return_value = [0.0] * 6
        demo.robot.get_controller_tcp_pose.return_value = [0.0] * 6
        demo.robot._servo_interpolation_available = True
        demo.robot.MoveCartInterpolated.return_value = 0
        demo.force_controller = mock.Mock()
        demo.force_controller.config.software_force_limit = 90.0
        demo.force_controller.tangential_force_limit = 12.0
        demo._agent_control_checkpoint = mock.Mock(return_value=None)
        demo.force_controller.check_limits.return_value = [4.0, 4.0, 0.0, 0.0, 0.0, 0.0]
        demo._pose_ik_ok = mock.Mock(return_value=True)
        config = RouFaConfig()

        result = demo._move_roufa_pose_checked(
            [12.0, 0.0, 0.0, 4.0, 0.0, 0.0],
            "揉法高位转场",
            config,
            max_distance_mm=config.transit_max_distance_mm,
            max_orientation_deg=config.transit_max_orientation_deg,
            require_unloaded=True,
        )

        self.assertTrue(result)
        demo.robot.MoveCartInterpolated.assert_called_once_with(
            desc_pos=[12.0, 0.0, 0.0, 4.0, 0.0, 0.0],
            vel=config.transit_speed_percent,
            controller_feedback=True,
            retract_force_limits=(90.0, 12.0, ft_agent_api.ft.FORCE_SOFTWARE_TORQUE_LIMIT_NM),
            unloaded_transit=True,
        )
        self.assertEqual(demo._pose_ik_ok.call_count, 3)

    def test_roufa_interpolation_error_does_not_fall_back_to_move_cart(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.robot = mock.Mock()
        demo.robot.get_actual_tcp_pose.return_value = [0.0] * 6
        demo.robot.get_controller_tcp_pose.return_value = [0.0] * 6
        demo.robot._servo_interpolation_available = True
        demo.robot.MoveCartInterpolated.return_value = -1
        demo.force_controller = mock.Mock()
        demo._agent_control_checkpoint = mock.Mock(return_value=None)

        with self.assertRaisesRegex(RuntimeError, "拒绝 MoveCart 回退"):
            demo._move_roufa_pose_checked(
                [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "揉法测试",
                RouFaConfig(),
                max_distance_mm=8.0,
            )

        demo.robot.MoveCart.assert_not_called()

    def test_gui_voice_point_action_uses_continuous_small_sweep(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo._agent_control_point_index = 0
        demo._pose_from_frame_offset = mock.Mock(return_value=[0.0] * 6)
        demo._set_agent_control_context = mock.Mock()
        demo.update_preview_status = mock.Mock()
        demo._move_to_hover_for_force = mock.Mock(return_value=True)
        demo._approach_to_target_force = mock.Mock(return_value=(-5.0, True))
        demo._agent_control_checkpoint = mock.Mock(return_value=None)
        demo._continuous_fen_round = mock.Mock(return_value=(-5.0, True))
        demo._move_force_pose_checked = mock.Mock(return_value=True)
        demo._hold_target_force = mock.Mock(return_value=(-5.0, True))
        demo._next_resume_after_repeat = mock.Mock(
            return_value=("point_actions", "fen_jin", 0, 0, 0)
        )
        demo._retract_to_hover = mock.Mock(return_value=True)

        with mock.patch.object(ft_agent_api.ft, "LASTTIME_ROS2_FORCE", True), mock.patch.object(
            ft_agent_api.ft,
            "DIAN_JIN_MODE",
            "small_fen",
        ), mock.patch.object(ft_agent_api.ft, "DIAN_JIN_REPEAT_COUNT", 2), mock.patch.object(
            ft_agent_api.ft,
            "DIAN_AS_SMALL_FEN_LATERAL_MM",
            3.0,
        ):
            result = demo.execute_dian_jin({"index": 0})

        self.assertTrue(result)
        self.assertEqual(demo._continuous_fen_round.call_count, 2)
        for call in demo._continuous_fen_round.call_args_list:
            self.assertEqual(call.args[3], 1)
            self.assertEqual(call.kwargs["amplitude_mm"], 3.0)
        demo._move_force_pose_checked.assert_not_called()
        demo._hold_target_force.assert_not_called()
        self.assertEqual(demo._retract_to_hover.call_count, 2)

    def test_roufa_retracts_and_skips_only_contact_miss(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.force_target_n = 5.0
        demo.massage_frames = [{"index": 0}]
        demo._set_agent_control_context = mock.Mock()
        demo.update_preview_status = mock.Mock()
        demo._move_to_roufa_hover_for_force = mock.Mock(return_value=True)
        demo._approach_to_target_force = mock.Mock(return_value=(35.0, False))
        demo._roufa_sync_contact_offset = mock.Mock(return_value=34.9)
        demo._retract_to_hover = mock.Mock(return_value=True)

        with mock.patch.object(ft_agent_api.ft, "LASTTIME_ROS2_FORCE", True), mock.patch.object(
            ft_agent_api.ft, "FT_CONTINUE_ON_POINT_ERROR", True
        ):
            result = demo.execute_rou_fa(config=RouFaConfig())

        self.assertTrue(result)
        self.assertEqual(demo._roufa_skipped_points, [1])
        demo._roufa_sync_contact_offset.assert_called_once_with(
            demo.massage_frames[0], 35.0, RouFaConfig(), "揉法贴近中心 点1",
        )
        demo._retract_to_hover.assert_called_once()

        demo._roufa_sync_contact_offset.side_effect = RuntimeError("贴近后位姿与报告不一致")
        self.assertFalse(demo.execute_rou_fa(config=RouFaConfig()))
        self.assertEqual(demo._roufa_skipped_points, [])
        self.assertEqual(demo._retract_to_hover.call_count, 2)

    def test_roufa_runs_standard_two_circles_without_restarting_servo(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.massage_frames = [{"index": 0, "back_local_recheck": True}]
        demo._set_agent_control_context = mock.Mock()
        demo.update_preview_status = mock.Mock()
        demo._move_to_roufa_hover_for_force = mock.Mock(return_value=True)
        demo._resolve_local_back_point = mock.Mock()
        demo._approach_to_target_force = mock.Mock(return_value=(5.0, True))
        demo._roufa_sync_contact_offset = mock.Mock(return_value=5.0)
        demo._agent_control_checkpoint = mock.Mock(return_value=None)
        demo._run_roufa_continuous_circle = mock.Mock(return_value=5.0)
        demo._roufa_sync_contact_offset = mock.Mock(return_value=5.0)
        demo._retract_to_hover = mock.Mock(return_value=True)
        config = RouFaConfig(circles_per_point=2)

        with mock.patch.object(ft_agent_api.ft, "LASTTIME_ROS2_FORCE", True), mock.patch.dict(
            "os.environ", {}, clear=True
        ):
            result = demo.execute_rou_fa(config=config)

        self.assertTrue(result)
        demo._resolve_local_back_point.assert_not_called()
        demo._run_roufa_continuous_circle.assert_called_once()
        self.assertEqual(demo._run_roufa_continuous_circle.call_args.kwargs["circle_count"], 2)
        self.assertEqual(demo._run_roufa_continuous_circle.call_args_list[0].args[1], 5.0)

    @mock.patch.dict("os.environ", {"FT_BACK_VISUAL_RECHECK": "1"})
    def test_roufa_retries_recoverable_contact_faults_only_after_retracting(self):
        for outcomes, expected_calls, expected_retractions, expected_ok in (
            ([ft_agent_api.ft.RouFaContactLost("失去接触"), 5.0], 2, 2, True),
            ([RuntimeError("切向力超限")], 1, 1, False),
            ([ft_agent_api.ft.RouFaStopUnconfirmed("停机未确认")], 1, 0, False),
        ):
            with self.subTest(outcomes=outcomes):
                demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
                demo.hover_height_mm = 20.0
                demo.last_trajectory_path = "locked.json"
                frame = {"index": 0}
                demo._set_agent_control_context = mock.Mock()
                demo._agent_control_checkpoint = mock.Mock(return_value="continue")
                demo.update_preview_status = mock.Mock()
                demo._move_to_roufa_hover_for_force = mock.Mock(return_value=True)
                demo._approach_to_target_force = mock.Mock(return_value=(5.0, True))
                demo._roufa_sync_contact_offset = mock.Mock(return_value=5.0)
                demo._run_roufa_continuous_circle = mock.Mock(side_effect=outcomes)
                demo._retract_to_hover = mock.Mock(return_value=True)
                demo._report_back_contact_recheck = mock.Mock()
                def verify_after_unloading(*_):
                    demo._retract_to_hover.assert_called_once()
                    return frame
                demo._resolve_local_back_point = mock.Mock(side_effect=verify_after_unloading)

                with mock.patch.object(ft_agent_api.ft, "LASTTIME_ROS2_FORCE", True):
                    result = demo.execute_rou_fa(frames=[frame], config=RouFaConfig())

                self.assertEqual(result, expected_ok)
                self.assertEqual(demo._run_roufa_continuous_circle.call_count, expected_calls)
                self.assertEqual(demo._resolve_local_back_point.call_count, expected_calls - 1)
                self.assertEqual(demo._approach_to_target_force.call_count, expected_calls)
                self.assertEqual(demo._retract_to_hover.call_count, expected_retractions)

    def test_roufa_controller_distinguishes_unconfirmed_stop_from_force_limit_faults(self):
        ft = ft_agent_api.ft
        robot = mock.Mock()
        controller = ft.Ros2ForceController(robot, target_force_n=10)
        for code, error_type in (
            (-2408, ft.RouFaStopUnconfirmed),
            (-2401, RuntimeError),
            (-2402, RuntimeError),
        ):
            with self.subTest(code=code):
                robot._call.return_value = (code, f"{code},-1,0,1.0,0,0,-15,0,0,0")
                with self.assertRaises(RuntimeError) as raised:
                    controller.continuous_roufa(
                        [1, 0, 0], [0, 0, 1], 3, 2, 1.8, -5, 5, "点1"
                    )
                self.assertIs(type(raised.exception), error_type)

    def test_roufa_retracts_axially_in_one_guarded_move(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.robot = mock.Mock()
        demo.robot.get_controller_tcp_pose.return_value = [0.0, 0.0, 33.0, 0.0, 0.0, 0.0]
        demo.robot.MoveCartInterpolated.return_value = 0
        demo.force_controller = mock.Mock()
        demo.force_controller.config.software_force_limit = 90.0
        demo.force_controller.tangential_force_limit = 90.0
        demo._motion_axes_from_frame = mock.Mock(return_value=([0, 0, 1], [1, 0, 0]))
        demo._move_roufa_pose_checked = mock.Mock()
        target = [0.0, 0.0, -20.0, 0.0, 0.0, 0.0]

        self.assertTrue(demo._move_roufa_retract({}, target, "退离", RouFaConfig()))
        demo.robot.MoveCartInterpolated.assert_called_once_with(
            desc_pos=target, vel=3.5, controller_feedback=True,
            retract_force_limits=(90.0, 90.0, ft_agent_api.ft.FORCE_SOFTWARE_TORQUE_LIMIT_NM),
        )
        demo._move_roufa_pose_checked.assert_not_called()

        demo.robot.MoveCartInterpolated.return_value = -2402
        with self.assertRaisesRegex(RuntimeError, "连续退离失败"):
            demo._move_roufa_retract({}, target, "退离", RouFaConfig())
        demo._move_roufa_pose_checked.assert_not_called()

    def test_roufa_force_fault_stops_even_with_point_skip_enabled(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.massage_frames = [{"index": 0}]
        demo._set_agent_control_context = mock.Mock()
        demo.update_preview_status = mock.Mock()
        demo._move_to_roufa_hover_for_force = mock.Mock(return_value=True)
        demo._approach_to_target_force = mock.Mock(return_value=(5.0, True))
        demo._roufa_sync_contact_offset = mock.Mock(return_value=5.0)
        demo._agent_control_checkpoint = mock.Mock(return_value=None)
        demo._run_roufa_continuous_circle = mock.Mock(side_effect=RuntimeError("切向力超限"))
        demo._retract_to_hover = mock.Mock(return_value=True)

        with mock.patch.object(ft_agent_api.ft, "LASTTIME_ROS2_FORCE", True), mock.patch.object(
            ft_agent_api.ft, "FT_CONTINUE_ON_POINT_ERROR", True
        ):
            result = demo.execute_rou_fa(config=RouFaConfig())

        self.assertFalse(result)
        self.assertEqual(demo._roufa_skipped_points, [])
        demo._retract_to_hover.assert_called_once()


if __name__ == "__main__":
    unittest.main()
