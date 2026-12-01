import os
import unittest
from unittest import mock

from massage_methods.roufa import RouFaConfig, config_from_environment, ellipse_offsets


class RouFaPlannerTests(unittest.TestCase):
    def test_ellipse_is_closed_and_within_configured_radii(self):
        offsets = ellipse_offsets(RouFaConfig(radius_long_mm=3.0, radius_short_mm=2.0, segments_per_circle=16))
        self.assertEqual(len(offsets), 17)
        self.assertEqual(offsets[0], offsets[-1])
        self.assertLessEqual(max(abs(item[0]) for item in offsets), 3.0)
        self.assertLessEqual(max(abs(item[1]) for item in offsets), 2.0)

    def test_invalid_config_is_rejected(self):
        with self.assertRaises(ValueError):
            ellipse_offsets(RouFaConfig(radius_long_mm=7.0))

    def test_default_force_is_ten_newtons(self):
        self.assertEqual(RouFaConfig().force_target_n, 10.0)

    def test_environment_config_uses_the_same_narrow_bounds(self):
        with mock.patch.dict(
            os.environ,
            {
                "FT_ROU_FA_RADIUS_LONG_MM": "3.5",
                "FT_ROU_FA_RADIUS_SHORT_MM": "1.5",
                "FT_ROU_FA_SEGMENTS_PER_CIRCLE": "20",
                "FT_ROU_FA_CIRCLES_PER_POINT": "2",
                "FT_ROU_FA_FORCE_N": "8",
                "FT_ROU_FA_TANGENTIAL_WARN_N": "7",
                "FT_ROU_FA_TANGENTIAL_RELEASE_N": "11",
            },
            clear=False,
        ):
            config = config_from_environment()

        self.assertEqual(config.radius_long_mm, 3.5)
        self.assertEqual(config.radius_short_mm, 1.5)
        self.assertEqual(config.segments_per_circle, 20)
        self.assertEqual(config.circles_per_point, 2)
        self.assertEqual(config.force_target_n, 8.0)
        self.assertEqual(config.tangent_warn_n, 7.0)
        self.assertEqual(config.tangent_release_n, 11.0)

    def test_invalid_environment_config_is_rejected_before_motion(self):
        with mock.patch.dict(
            os.environ,
            {"FT_ROU_FA_RADIUS_LONG_MM": "99"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                config_from_environment()

    def test_release_threshold_cannot_be_lower_than_warning(self):
        with self.assertRaises(ValueError):
            RouFaConfig(tangent_warn_n=9.0, tangent_release_n=8.0).validate()


if __name__ == "__main__":
    unittest.main()
