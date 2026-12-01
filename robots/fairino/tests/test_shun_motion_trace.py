import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import ft
from ft_agent_api import AgentFTMassageDemo


class ShunMotionTraceTests(unittest.TestCase):
    def test_segment_records_force_and_actual_tcp_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            demo = object.__new__(AgentFTMassageDemo)
            demo._agent_control = types.SimpleNamespace(
                execution_id="trace-test-1",
                state_path=Path(directory) / "current_session.json",
            )
            demo._shun_segment_trace = None
            target = [680.0, -420.0, 120.0, -145.0, -78.0, -33.0]
            actual = [675.0, -425.0, 121.0, -144.0, -77.0, -33.0]

            demo._begin_shun_segment_trace(2, 1, 2, target, 14.9)
            demo._record_shun_segment_sample(
                [5.0, 6.0, -10.0, 0.0, 0.0, 0.0], actual, "state"
            )
            demo._finish_shun_segment_trace(True, 7.81)

            path = Path(directory) / "diagnostics" / "trace-test-1-shun.jsonl"
            self.assertFalse(path.exists())
            demo._flush_shun_segment_traces()
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual((record["point"], record["substep"]), (2, 1))
            self.assertEqual(record["target_pose"], target)
            self.assertEqual(record["samples"][0]["tcp_pose"], actual)
            self.assertEqual(record["samples"][0]["force"][:3], [5.0, 6.0, -10.0])
            self.assertAlmostEqual(record["samples"][0]["tangential_n"], 7.81, places=2)
            self.assertAlmostEqual(record["tangential_after_n"], 7.81)

    def test_existing_state_subscription_captures_motion_samples(self):
        demo = object.__new__(AgentFTMassageDemo)
        demo._agent_control = types.SimpleNamespace(execution_id="trace-test-2")
        demo._shun_segment_trace = None
        demo._shun_trace_pending = []
        demo._agent_force_state_subscription = None
        demo._publish_force_telemetry = mock.Mock()
        state = types.SimpleNamespace(
            ft_fx_data=5.0, ft_fy_data=6.0, ft_fz_data=-10.0,
            ft_tx_data=0.0, ft_ty_data=0.0, ft_tz_data=0.0,
            cart_x_cur_pos=675.0, cart_y_cur_pos=-425.0, cart_z_cur_pos=121.0,
            cart_a_cur_pos=-144.0, cart_b_cur_pos=-77.0, cart_c_cur_pos=-33.0,
        )
        node = mock.Mock()
        demo.robot = types.SimpleNamespace(node=node, latest_state=state)
        demo.force_controller = types.SimpleNamespace(read=mock.Mock(return_value=[5, 6, -10, 0, 0, 0]))

        with mock.patch.object(ft.LastTimeRos2Demo, "init_force_controller", return_value=True):
            demo.init_force_controller()
        callback = node.create_subscription.call_args.args[2]
        demo._begin_shun_segment_trace(2, 1, 2, [680, -420, 120, -145, -78, -33], 14.9)
        callback(state)
        demo.force_controller.read()

        sources = [sample["source"] for sample in demo._shun_segment_trace["samples"]]
        self.assertEqual(sources, ["state", "controller_read"])
        self.assertEqual(demo._shun_segment_trace["samples"][0]["tcp_pose"][:3], [675.0, -425.0, 121.0])


if __name__ == "__main__":
    unittest.main()
