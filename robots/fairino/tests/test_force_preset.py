import unittest
from unittest import mock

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
            self.assertEqual(config_from_environment().force_target_n, 10.0)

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
        demo.robot.inverse_kin_joints_deg.side_effect = [
            (0, [0.0] * 6),
            (0, [10.0] * 6),
        ]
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
        self.assertIn("关节跳变", demo.last_action_report["error"])

    def test_roufa_preflight_reports_excessive_transit_span(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.force_approach_max_offset_mm = 35.0
        demo.last_action_report = {"status": "running"}
        demo._pose_ik_ok = mock.Mock(return_value=True)
        demo._roufa_pose_from_frame = mock.Mock(return_value=[0.0] * 6)
        demo._pose_from_frame_offset = mock.Mock(
            side_effect=lambda frame, _offset: [
                181.0 * frame["index"], 0.0, 0.0,
                71.0 * frame["index"], 0.0, 0.0,
            ]
        )

        result = demo._validate_roufa_reachability(
            [{"index": 0}, {"index": 1}], RouFaConfig()
        )

        self.assertFalse(result)
        self.assertEqual(demo.last_action_report["status"], "error")
        self.assertIn("点2点间转场跨度异常", demo.last_action_report["error"])
        self.assertIn("181.0mm / 71.0°", demo.last_action_report["error"])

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
        demo._pose_ik_ok = mock.Mock(return_value=True)
        demo._roufa_pose_from_frame = mock.Mock(return_value=[0.0] * 6)
        demo._pose_from_frame_offset = mock.Mock(
            side_effect=lambda frame, _offset: [
                float(frame["point_mm"][0]), 0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        )

        result = demo._validate_roufa_reachability([
            {"index": 0, "point_mm": [0.0, 0.0, 0.0]},
            {"index": 2, "point_mm": [100.0, 0.0, 0.0]},
        ], RouFaConfig())

        self.assertFalse(result)
        self.assertIn("拒绝跨越缺失点", demo.last_action_report["error"])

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
        demo._check_roufa_tangential_force = mock.Mock(return_value=(0.0, False))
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
        demo._agent_control_checkpoint = mock.Mock(return_value=None)
        demo._read_force_axis = mock.Mock(return_value=(4.0, [0.0, 0.0, 4.0, 0.0, 0.0, 0.0]))

        with self.assertRaisesRegex(RuntimeError, "高位转场检测到接触力"):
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
        demo._check_roufa_tangential_force = mock.Mock(return_value=(0.0, False))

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
        demo._check_roufa_tangential_force = mock.Mock(return_value=(0.0, False))

        self.assertEqual(demo._run_roufa_continuous_circle(
            {"index": 0}, 27.0, RouFaConfig(), "揉法测试"
        ), 27.0)
        args = demo.force_controller.continuous_roufa.call_args.args
        self.assertEqual(args[5:8], (-5.0, 5.0, 12.0))

    def test_roufa_high_transit_uses_configured_speed(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.robot = mock.Mock()
        demo.robot.get_actual_tcp_pose.return_value = [0.0] * 6
        demo.robot.get_controller_tcp_pose.return_value = [0.0] * 6
        demo.robot._servo_interpolation_available = True
        demo.robot.MoveCartInterpolated.return_value = 0
        demo.force_controller = mock.Mock()
        demo._agent_control_checkpoint = mock.Mock(return_value=None)
        demo._read_force_axis = mock.Mock(return_value=(0.0, [0.0] * 6))
        demo._pose_ik_ok = mock.Mock(return_value=True)
        config = RouFaConfig()

        result = demo._move_roufa_pose_checked(
            [12.0, 0.0, 0.0, 9.0, 0.0, 0.0],
            "揉法高位转场",
            config,
            max_distance_mm=config.transit_max_distance_mm,
            max_orientation_deg=config.transit_max_orientation_deg,
            require_unloaded=True,
        )

        self.assertTrue(result)
        self.assertEqual(demo.robot.MoveCartInterpolated.call_count, 5)
        self.assertTrue(all(
            call.kwargs["vel"] == config.transit_speed_percent
            for call in demo.robot.MoveCartInterpolated.call_args_list
        ))
        self.assertTrue(all(
            call.kwargs["controller_feedback"] is True
            for call in demo.robot.MoveCartInterpolated.call_args_list
        ))
        self.assertEqual(demo._pose_ik_ok.call_count, 5)

    def test_roufa_interpolation_error_does_not_fall_back_to_move_cart(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.robot = mock.Mock()
        demo.robot.get_actual_tcp_pose.return_value = [0.0] * 6
        demo.robot.get_controller_tcp_pose.return_value = [0.0] * 6
        demo.robot._servo_interpolation_available = True
        demo.robot.MoveCartInterpolated.return_value = -1
        demo.force_controller = mock.Mock()
        demo._agent_control_checkpoint = mock.Mock(return_value=None)
        demo._check_roufa_tangential_force = mock.Mock(return_value=(0.0, False))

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
        demo._retract_to_hover = mock.Mock(return_value=True)

        with mock.patch.object(ft_agent_api.ft, "LASTTIME_ROS2_FORCE", True), mock.patch.object(
            ft_agent_api.ft, "FT_CONTINUE_ON_POINT_ERROR", True
        ):
            result = demo.execute_rou_fa(config=RouFaConfig())

        self.assertTrue(result)
        self.assertEqual(demo._roufa_skipped_points, [1])
        demo._retract_to_hover.assert_called_once()

    def test_roufa_runs_standard_two_circles_without_restarting_servo(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.hover_height_mm = 20.0
        demo.massage_frames = [{"index": 0}]
        demo._set_agent_control_context = mock.Mock()
        demo.update_preview_status = mock.Mock()
        demo._move_to_roufa_hover_for_force = mock.Mock(return_value=True)
        demo._approach_to_target_force = mock.Mock(return_value=(5.0, True))
        demo._roufa_sync_contact_offset = mock.Mock(return_value=5.0)
        demo._agent_control_checkpoint = mock.Mock(return_value=None)
        demo._run_roufa_continuous_circle = mock.Mock(return_value=5.0)
        demo._roufa_sync_contact_offset = mock.Mock(return_value=5.0)
        demo._retract_to_hover = mock.Mock(return_value=True)
        config = RouFaConfig(circles_per_point=2)

        with mock.patch.object(ft_agent_api.ft, "LASTTIME_ROS2_FORCE", True):
            result = demo.execute_rou_fa(config=config)

        self.assertTrue(result)
        demo._run_roufa_continuous_circle.assert_called_once()
        self.assertEqual(demo._run_roufa_continuous_circle.call_args.kwargs["circle_count"], 2)
        self.assertEqual(demo._run_roufa_continuous_circle.call_args_list[0].args[1], 5.0)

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
            desc_pos=target, vel=3.0, controller_feedback=True,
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
