import argparse
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pyrealsense2 as rs

import detection_viewer
import ft_agent_api
from back_label_check import BackLabelDetector, CumulativeErrorAverage, match_label_strips, measure_label_error_cm
from back_label_panel import BackLabelPanel, PANEL_WIDTH, POINT_BGR
from depth_exposure import DepthExposure, meter_back
from thigh_outerline_confirm import PoseSelection, RealSenseReader, keypoint_indices


class DetectionViewerTargetTests(unittest.TestCase):
    def test_public_targets_and_aliases(self):
        expected = {
            "back": "back",
            "spine": "back",
            "thigh": "leg",
            "outer": "leg",
            "leg": "leg",
            "thigh-inner": "leg_inner",
            "inner": "leg_inner",
            "inner_thigh": "leg_inner",
        }
        for value, target in expected.items():
            with self.subTest(value=value):
                self.assertEqual(detection_viewer.normalize_view_target(value), target)

    def test_unknown_target_is_rejected(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            detection_viewer.normalize_view_target("shoulder")

    def test_vision_demo_does_not_load_motion_posture_seeds(self):
        seen = {}

        def build_demo(massage_target):
            seen["target"] = massage_target
            seen["inner_seed"] = detection_viewer.ft.THIGH_INNER_POSTURE_SEED_ENABLE
            seen["back_seed"] = detection_viewer.ft.BACK_POSTURE_SEED_ENABLE
            return object()

        with mock.patch.object(
            detection_viewer.ft,
            "THIGH_INNER_POSTURE_SEED_ENABLE",
            True,
        ), mock.patch.object(
            detection_viewer.ft,
            "BACK_POSTURE_SEED_ENABLE",
            True,
        ), mock.patch.object(
            detection_viewer.ft,
            "LastTimeRos2Demo",
            side_effect=build_demo,
        ):
            demo = detection_viewer._create_vision_only_demo("leg_inner")

        self.assertIsNotNone(demo)
        self.assertEqual(seen["target"], "leg_inner")
        self.assertFalse(seen["inner_seed"])
        self.assertFalse(seen["back_seed"])


class BackSamplePreviewTests(unittest.TestCase):
    def test_sample_colors_ignore_short_depth_changes_while_readiness_stays_live(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        demo = object.__new__(detection_viewer.ft.LastTimeRos2Demo)
        demo.massage_target = "back"
        demo.massage_pixels = []
        demo.frame_idx = 0
        demo.detector = mock.Mock(align=None)
        sensor = demo.detector.profile.get_device.return_value.first_depth_sensor.return_value
        sensor.is_roi_sensor.return_value = False
        frames = demo.detector.pipeline.wait_for_frames.return_value
        frames.get_color_frame.return_value.get_data.return_value = image
        depth_frame = frames.get_depth_frame.return_value
        depth_frame.get_width.return_value = image.shape[1]
        depth_frame.get_height.return_value = image.shape[0]
        depths = (1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0)
        depth_frame.get_distance.side_effect = [
            depth for depth in depths for _ in range(detection_viewer.ft.SAMPLE_POINTS)
        ]

        def analysis_at(y):
            return {
                "back_lines_canonical": True,
                "back_line_meta": {"line_length_px": 400.0},
                "outer_meridian_lines": (((100, y), (500, y)), ((100, y + 140), (500, y + 140))),
                "visual_status": "stable",
                "visual_motion_ready": True,
            }

        demo._analyze_visual_frame = mock.Mock(
            side_effect=[analysis_at(130)] * (len(depths) - 1) + [analysis_at(155)],
        )
        demo._draw_command_banner = mock.Mock()
        with (
            mock.patch.object(detection_viewer, "_init_back_vision_only"),
            mock.patch.object(detection_viewer, "_open_window"),
            mock.patch.object(detection_viewer, "_show_frame", return_value=True) as show_frame,
            mock.patch.object(detection_viewer.ft, "_depth_patch_stats_from_realsense", return_value=None),
        ):
            detection_viewer.run_back_viewer(demo, max_frames=len(depths))

        green, red = (0, 255, 0), (0, 0, 255)
        views = [call.args[1] for call in show_frame.call_args_list]
        self.assertEqual(
            [tuple(view[130, 100]) for view in views[:-1]],
            [green] * 5 + [red] * 5 + [green],
        )
        self.assertEqual(tuple(views[-1][155, 100]), red)
        banners = [call.args[1][0] for call in demo._draw_command_banner.call_args_list]
        self.assertIn("status=DEPTH | stable=0", banners[1])
        self.assertIn("status=READY | stable=1", banners[6])

    def test_nearby_depth_requires_enough_samples_on_one_depth_surface(self):
        analysis = {
            "back_sample_pixels": [(100, 100), (200, 100), (300, 100), (400, 100)],
            "back_sample_depths": [0.9, None, None, None],
        }
        patches = [
            {"valid_count": 8, "min_m": 0.900, "max_m": 0.915},
            {"valid_count": 7, "min_m": 0.900, "max_m": 0.915},
            {"valid_count": 10, "min_m": 0.900, "max_m": 1.000},
        ]
        depth_frame = mock.Mock()
        with mock.patch.object(
            detection_viewer.ft, "_depth_patch_stats_from_realsense", side_effect=patches,
        ):
            self.assertEqual(detection_viewer._back_sample_colors(analysis, depth_frame), [
                detection_viewer.BACK_SAMPLE_MEASURED,
                detection_viewer.BACK_SAMPLE_NEARBY,
                detection_viewer.BACK_SAMPLE_MISSING,
                detection_viewer.BACK_SAMPLE_MISSING,
            ])

    def test_metering_follows_back_and_restores_previous_region_on_loss(self):
        intrinsics = rs.intrinsics()
        intrinsics.width, intrinsics.height = 640, 480
        intrinsics.fx = intrinsics.fy = 500
        intrinsics.ppx, intrinsics.ppy = 320, 240
        intrinsics.model = rs.distortion.none
        transform = rs.extrinsics()
        transform.rotation = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        profile = mock.Mock()
        profile.get_intrinsics.return_value = intrinsics
        profile.get_extrinsics_to.return_value = transform
        sensor = mock.Mock()
        exposure = DepthExposure(sensor, profile, profile)
        analysis = {"back_sample_pixels": [(100, 150), (500, 150)], "back_sample_depths": [0.9, 0.9]}

        self.assertTrue(meter_back(exposure, "stable", analysis, 0.0))
        region = sensor.set_region_of_interest.call_args.args[0]
        self.assertAlmostEqual(region.min_x, 88, delta=1)
        self.assertAlmostEqual(region.max_x, 512, delta=1)
        self.assertAlmostEqual(region.min_y, 130, delta=1)
        self.assertAlmostEqual(region.max_y, 170, delta=1)
        self.assertFalse(meter_back(exposure, "stable", analysis, 0.6))
        meter_back(exposure, "hold", {}, 1.2)
        sensor.set_region_of_interest.assert_called_once()
        meter_back(exposure, "search", {}, 1.8)
        self.assertIs(sensor.set_region_of_interest.call_args.args[0], exposure.original)


class TrajectoryExposureTests(unittest.TestCase):
    def test_back_detection_starts_depth_window_after_exposure_has_settled(self):
        demo = object.__new__(ft_agent_api.AgentFTMassageDemo)
        demo.detector = mock.Mock()
        demo.frame_idx = 0
        frames = demo.detector.align.process.return_value
        window = ft_agent_api.BACK_DEPTH_WINDOW
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        depth = np.ones((32, 32), dtype=np.uint16)
        frames.get_color_frame.return_value.get_data.return_value = image
        frames.get_depth_frame.return_value.get_data.return_value = depth
        frames.get_depth_frame.return_value.get_timestamp.side_effect = range(2, 2 + window)
        demo.detector.pipeline.wait_for_frames.return_value.get_depth_frame.return_value.get_data.return_value = depth
        analysis = {
            "visual_status": "stable",
            "visual_motion_ready": True,
            "back_sample_pixels": [(8, 8), (24, 8)],
            "back_sample_depths": [0.9, 0.9],
        }
        demo._analyze_visual_frame = mock.Mock(return_value=analysis)
        demo._attach_back_depth_samples = mock.Mock(return_value=analysis)
        demo._set_preview_tracking_state = mock.Mock()
        demo._check_back_capture = mock.Mock(return_value=True)
        exposure = mock.Mock()
        exposure.settling.side_effect = [True] + [False] * window
        with mock.patch.object(DepthExposure, "from_profile", return_value=exposure):
            self.assertTrue(demo.capture_back_trajectory(stable_frames=1))

        self.assertEqual(demo.frame_idx, window + 1)
        self.assertEqual(demo._set_preview_tracking_state.call_args_list[0].kwargs["tracking_label"], "EXPOSURE")
        self.assertEqual(len(demo._check_back_capture.call_args.args[2]), window)
        exposure.restore.assert_called_once_with()

    def test_thigh_metering_uses_each_selected_side_and_its_offset_line(self):
        reader = RealSenseReader(640, 480, 30, adaptive_exposure=True)
        for side in ("left", "right"):
            with self.subTest(side=side):
                exposure = reader.depth_exposure = mock.Mock()
                exposure.settling.return_value = True
                keypoints = np.zeros((17, 2))
                hip, knee, _, _ = keypoint_indices(side)
                keypoints[[hip, knee]] = ((250, 130), (250, 350))
                selection = PoseSelection(True, "ok", keypoints=keypoints, side=side, mean_depth_m=0.9)

                self.assertTrue(reader.meter_thigh(selection))
                np.testing.assert_array_equal(exposure.update.call_args.args[0], keypoints[[hip, knee]])
                line = [(280, 150), (280, 250), (280, 350)]
                reader.meter_thigh(selection, line, [0.9, None, 0.91])
                self.assertEqual(exposure.update.call_args.args[0], line)
                reader.meter_thigh(PoseSelection(False, "missing"))
                exposure.target_lost.assert_called_once()


class BackLabelCheckTests(unittest.TestCase):
    def setUp(self):
        intrinsics = rs.intrinsics()
        intrinsics.width = 640
        intrinsics.height = 480
        intrinsics.fx = intrinsics.fy = 500.0
        intrinsics.ppx = 320.0
        intrinsics.ppy = 240.0
        intrinsics.model = rs.distortion.none
        self.depth_frame = mock.Mock()
        self.detector = mock.Mock(intrinsics=intrinsics)
        self.detector.get_stable_depth.return_value = 1.0

    def test_detects_four_strips_and_updates_each_error_as_they_move(self):
        lines = tuple(((100, y), (500, y)) for y in (190, 240, 150, 280))
        colors = ((0, 0, 255), (240, 240, 240), (245, 95, 0), (0, 255, 0))
        label_detector = BackLabelDetector()
        for motion in (0, 6):
            image = np.full((480, 640, 3), (105, 140, 170), dtype=np.uint8)
            for idx, (((_, y), _), color) in enumerate(zip(lines, colors)):
                center_y = y + motion + (idx + 1) * 4
                cv2.rectangle(image, (145, center_y - 4), (435, center_y + 4), color, -1)
            strips = label_detector.update(image, lines)
            self.assertEqual(len(strips), 4)
            matched = match_label_strips(lines, strips)
            for idx, (label, line) in enumerate(zip(matched, lines)):
                pixels = motion + (idx + 1) * 4
                mean, maximum = measure_label_error_cm(self.detector, self.depth_frame, label, line)
                self.assertAlmostEqual(mean, pixels / 5.0, places=5)
                self.assertAlmostEqual(maximum, pixels / 5.0, places=5)

    def test_partial_matches_do_not_reuse_a_strip(self):
        lines = tuple(((80, y), (510, y)) for y in (160, 210, 125, 255))
        strips = [np.array([[180, 212], [330, 212]]),
                  np.array([[180, 124], [330, 124]])]
        matched = match_label_strips(lines, strips)
        self.assertIsNone(matched[0])
        self.assertIs(matched[1], strips[0])
        self.assertIs(matched[2], strips[1])
        self.assertIsNone(matched[3])

    def test_depth_scales_error_and_missing_depth_suppresses_it(self):
        points = np.array([[200, 210], [300, 210]])
        detected = ((100, 200), (400, 200))
        self.detector.get_stable_depth.return_value = 0.5
        mean, _ = measure_label_error_cm(self.detector, self.depth_frame, points, detected)
        self.assertAlmostEqual(mean, 1.0, places=5)
        self.detector.get_stable_depth.return_value = 0.0
        self.assertIsNone(measure_label_error_cm(self.detector, self.depth_frame, points, detected))

    def test_uses_depth_at_each_corresponding_pixel(self):
        points = np.array([[320, 250]])
        detected = ((100, 240), (400, 240))
        self.detector.get_stable_depth.side_effect = [1.0, 1.03]
        mean, maximum = measure_label_error_cm(self.detector, self.depth_frame, points, detected)
        self.assertAlmostEqual(mean, np.hypot(2.0, 3.0), places=5)
        self.assertEqual(mean, maximum)

    def test_held_detection_does_not_report_error(self):
        lines = detection_viewer._current_back_lines(
            {"back_lines_canonical": True, "visual_status": "hold"},
        )
        self.assertEqual(lines, ())
        panel = mock.Mock()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        averages = CumulativeErrorAverage(4)
        detection_viewer._draw_label_frame(image, lines, self.detector, self.depth_frame, [], panel, averages, 10.0)
        self.assertEqual(panel.draw.call_args.args[1:], ((), (None,) * 4, 0, False))
        self.detector.get_stable_depth.assert_not_called()

    def test_panel_displays_four_rows_and_top_line_has_ten_dots(self):
        lines = tuple(((100, y), (500, y)) for y in (170, 250, 130, 290))
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        panel = BackLabelPanel()
        averages = CumulativeErrorAverage(4)
        waiting = detection_viewer._draw_label_frame(
            image, lines, self.detector, self.depth_frame, [], panel, averages, 10.0,
        )
        strips = [np.array([[200, y + 5], [400, y + 5]]) for (_, y), _ in lines]
        live = detection_viewer._draw_label_frame(
            image, lines, self.detector, self.depth_frame, strips, panel, averages, 15.0,
        )
        complete = detection_viewer._draw_label_frame(
            image, lines, self.detector, self.depth_frame, strips, panel, averages, 20.0,
        )
        self.assertEqual(live.shape, (480, 640 + PANEL_WIDTH, 3))
        dot_mask = cv2.inRange(live[:, :640], POINT_BGR, POINT_BGR)
        self.assertEqual(cv2.connectedComponents(dot_mask)[0] - 1, 10)
        for y in (135, 193, 251, 309):
            self.assertFalse(np.array_equal(live[y:y + 49, 640:946], waiting[y:y + 49, 640:946]))
            self.assertFalse(np.array_equal(live[y:y + 49, 946:], complete[y:y + 49, 946:]))

    def test_back_viewer_saves_one_tab_delimited_row_per_update(self):
        lines = tuple(((100, y), (500, y)) for y in (170, 250, 130, 290))
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        strips = [np.array([[200, y + 5], [400, y + 5]]) for (_, y), _ in lines[:3]]
        frames = self.detector.pipeline.wait_for_frames.return_value
        frames.get_color_frame.return_value.get_data.return_value = image
        frames.get_depth_frame.return_value = self.depth_frame
        self.detector.align = None
        demo = mock.Mock(detector=self.detector, frame_idx=0)
        demo._analyze_visual_frame.return_value = {
            "back_lines_canonical": True, "visual_status": "stable",
            "meridian_lines": lines[:2], "outer_meridian_lines": lines[2:],
        }
        args = argparse.Namespace(target="back", max_frames=5, show_bladder_error=True)

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(detection_viewer, "BLADDER_ERROR_DIR", Path(directory)),
            mock.patch.object(detection_viewer, "_create_vision_only_demo", return_value=demo),
            mock.patch.object(detection_viewer, "_init_back_vision_only"),
            mock.patch.object(detection_viewer, "_open_window"),
            mock.patch.object(detection_viewer, "_show_frame", return_value=True),
            mock.patch.object(detection_viewer.cv2, "resizeWindow"),
            mock.patch.object(detection_viewer.cv2, "destroyAllWindows"),
            mock.patch.object(BackLabelDetector, "update", return_value=strips),
            mock.patch.object(detection_viewer.time, "monotonic", side_effect=[100, 102, 105, 109, 110]),
        ):
            self.assertEqual(detection_viewer.run(args), 0)
            log_path, = Path(directory).glob("*.txt")
            self.assertEqual(log_path.read_text(encoding="utf-8"), (
                "测量时间(s)\t左内侧(cm)\t右内侧(cm)\t左外侧(cm)\t右外侧(cm)\n"
                "5\t1.00\t1.00\t1.00\tN/A\n"
                "10\t1.00\t1.00\t1.00\tN/A\n"
            ))


class CumulativeErrorAverageTests(unittest.TestCase):
    def test_publishes_cumulative_average_every_five_seconds(self):
        averages = CumulativeErrorAverage(2)
        self.assertEqual(averages.update(95.0, ()), (None, None))
        self.assertEqual(averages.update(100.0, ((1.0, 10.0), None)), (None, None))
        self.assertEqual(averages.update(104.9, ((3.0, 11.0), (6.0, 15.0))), (None, None))
        self.assertEqual(averages.update(105.0, ()), (2.0, 6.0))
        self.assertEqual(averages.update(106.0, ((10.0, 12.0), None)), (2.0, 6.0))
        self.assertEqual(averages.update(109.9, ((2.0, 12.0), None)), (2.0, 6.0))
        self.assertEqual(averages.update(110.0, ()), (4.0, 6.0))
        self.assertEqual(averages.update(115.0, ()), (4.0, 6.0))

    def test_keeps_cumulative_samples_after_a_gap(self):
        on_publish = mock.Mock()
        averages = CumulativeErrorAverage(1, on_publish=on_publish)
        averages.update(10.0, ((1.0, 2.0),))
        self.assertEqual(averages.update(23.0, ((4.0, 5.0),)), (1.0,))
        self.assertEqual(averages.update(24.0, ((7.0, 8.0),)), (1.0,))
        self.assertEqual(averages.update(25.0, ()), (4.0,))
        self.assertEqual(on_publish.call_args_list, [
            mock.call(5, (1.0,)), mock.call(10, (1.0,)), mock.call(15, (4.0,)),
        ])


if __name__ == "__main__":
    unittest.main()
