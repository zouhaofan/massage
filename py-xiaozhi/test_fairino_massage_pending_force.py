import asyncio
import fcntl
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.mcp.mcp_server import Property, PropertyList, PropertyType
from src.mcp.tools.fairino_massage.manager import FairinoMassageToolsManager
from src.mcp.tools.fairino_massage import runtime as runtime_module
from src.mcp.tools.fairino_massage.runtime import FairinoMassageRuntime


class _NoopThread:
    def __init__(self, target=None, args=(), **_kwargs):
        self.target = target
        self.args = args
        self.started = False

    def start(self):
        self.started = True

    def is_alive(self):
        return False


class PendingForceRuntimeTests(unittest.TestCase):
    def test_trial_interface_uses_separate_state_control_results_and_logs(self):
        normal_path = self.root / "current_session.json"
        trial_path = self.root / "trial" / "current_session.json"
        with mock.patch.multiple(runtime_module, STATE_PATH=normal_path, TRIAL_STATE_PATH=trial_path):
            with mock.patch.dict("os.environ", {"MASSAGE_TRIAL_MODE": "0"}):
                normal = FairinoMassageRuntime()
                normal._update_state(force_target_n=20.0)
            with mock.patch.dict("os.environ", {"MASSAGE_TRIAL_MODE": "1"}):
                trial = FairinoMassageRuntime()
                self.assertIsNone(trial._state["force_target_n"])
                trial._update_state(force_target_n=10.0, actions=["dummy_limit_pilot"])

        self.assertEqual(json.loads(normal_path.read_text())["force_target_n"], 20.0)
        self.assertEqual(trial.control_path, trial_path.with_name("current_control.json"))
        self.assertEqual(trial._execution_artifact_paths("trial"), (
            trial_path.parent / "results" / "trial.json", trial_path.parent / "logs" / "trial.log"
        ))

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.state_path = self.root / "current_session.json"
        self.trajectory_path = self.root / "trajectory.json"
        self.trajectory_path.write_text(
            json.dumps({"target": "back", "frames": [{"index": 0}]}),
            encoding="utf-8",
        )
        self.runtime = FairinoMassageRuntime(self.state_path)
        self.runtime.control_path = self.root / "current_control.json"
        self.runtime._state.update(
            status="detected",
            target="back",
            target_label="背部膀胱经",
            trajectory_path=str(self.trajectory_path),
            default_force_target_n=10.0,
            force_target_n=10.0,
        )
        self.runtime._save_state_unlocked()
        self.recommendation_store = mock.Mock()
        self.recommendation_store.consume.return_value = None
        self.recommendation_store_patcher = mock.patch(
            "src.mcp.tools.fairino_massage.runtime.MassageRecommendationStore",
            return_value=self.recommendation_store,
        )
        self.recommendation_store_patcher.start()

    def tearDown(self):
        self.recommendation_store_patcher.stop()
        self.temp_dir.cleanup()

    def test_health_stop_ignores_a_newer_massage_session(self):
        self.runtime._state.update(session_id="session-new", status="running")
        self.runtime._save_state_unlocked()
        with mock.patch.object(self.runtime, "_write_control_unlocked") as write_control:
            result = asyncio.run(self.runtime.stop(
                control_source="health_alert:spo2_urgent",
                expected_session_id="session-old",
            ))
        self.assertFalse(result["success"])
        write_control.assert_not_called()
        self.assertEqual(json.loads(self.state_path.read_text(encoding="utf-8"))["status"], "running")

    def test_health_stop_writes_stop_control_for_the_active_session(self):
        async def inline_to_thread(callback, *args):
            return callback(*args)

        self.runtime._state.update(session_id="session-active", status="running")
        self.runtime._save_state_unlocked()
        with mock.patch.object(self.runtime, "_is_worker_alive_unlocked", return_value=True), \
             mock.patch.object(self.runtime, "_wait_worker_stopped", return_value=True), \
             mock.patch.object(self.runtime, "_return_robot_home", return_value={"ok": True}), \
             mock.patch.object(runtime_module.asyncio, "to_thread", side_effect=inline_to_thread):
            result = asyncio.run(self.runtime.stop(
                control_source="health_alert:spo2_urgent",
                expected_session_id="session-active",
            ))
        control = json.loads(self.runtime.control_path.read_text(encoding="utf-8"))
        self.assertTrue(result["success"])
        self.assertEqual(control["request"], "stop")
        self.assertEqual(control["source"], "health_alert:spo2_urgent")
        self.assertEqual(result["state"]["status"], "stopped")

    def test_exact_fractional_force_updates_gui_state_immediately(self):
        result = asyncio.run(
            self.runtime.set_pending_force(
                target_force_n=1.5,
                target="back",
                actions="shun_jin",
            )
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["direction"], "softer")
        self.assertEqual(result["force_target_n"], 1.5)
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.assertEqual(state["force_target_n"], 1.5)
        self.assertEqual(state["pending_force_preset"]["force_target_n"], 1.5)

    def test_matching_start_consumes_and_locks_confirmed_preset(self):
        asyncio.run(
            self.runtime.set_pending_force(
                target_force_n=1.5,
                target="back",
                actions="shun_jin",
            )
        )

        with mock.patch(
            "src.mcp.tools.fairino_massage.runtime.threading.Thread",
            _NoopThread,
        ):
            result = asyncio.run(
                self.runtime.start(actions="shun_jin", target="back")
            )

        self.assertTrue(result["success"])
        self.assertTrue(result["pending_force_applied"])
        self.assertEqual(result["force_target_n"], 1.5)
        self.assertIsNone(result["state"]["pending_force_preset"])
        self.assertTrue(result["state"]["session_force_override_active"])
        self.assertEqual(
            result["state"]["last_pending_force_preset"]["status"], "applied"
        )
        self.assertTrue(self.runtime._worker_thread.args[5])

    def test_start_without_confirmation_uses_default_not_stale_force(self):
        self.runtime._state.update(force_target_n=1.5, pending_force_preset=None)
        self.runtime._save_state_unlocked()

        with mock.patch(
            "src.mcp.tools.fairino_massage.runtime.threading.Thread",
            _NoopThread,
        ):
            result = asyncio.run(self.runtime.start(actions="all", target="back"))

        self.assertTrue(result["success"])
        self.assertFalse(result["pending_force_applied"])
        self.assertEqual(result["force_target_n"], 10.0)
        self.assertFalse(result["state"]["session_force_override_active"])
        self.assertFalse(self.runtime._worker_thread.args[5])

    def test_confirmed_bmi_recommendation_applies_once_when_no_manual_preset(self):
        recommendation = {
            "factor": 1.10,
            "requested_force_n": 11.0,
            "category": "肥胖",
        }
        store = mock.Mock()
        store.consume.return_value = recommendation
        with mock.patch(
            "src.mcp.tools.fairino_massage.runtime.MassageRecommendationStore",
            return_value=store,
        ), mock.patch(
            "src.mcp.tools.fairino_massage.runtime.threading.Thread",
            _NoopThread,
        ):
            result = asyncio.run(self.runtime.start(actions="all", target="back"))

        self.assertTrue(result["success"])
        self.assertEqual(result["force_target_n"], 11.0)
        self.assertTrue(result["state"]["session_force_override_active"])
        self.assertIn("BMI 建议", result["message"])
        store.consume.assert_called_once_with(10.0)

    def test_confirmed_bmi_multiplies_matching_manual_preset_baseline(self):
        asyncio.run(
            self.runtime.set_pending_force(
                target_force_n=5.0,
                target="back",
                actions="all",
            )
        )
        recommendation = {
            "factor": 1.05,
            "requested_force_n": 5.25,
            "category": "超重",
        }
        store = mock.Mock()
        store.consume.return_value = recommendation
        with mock.patch(
            "src.mcp.tools.fairino_massage.runtime.MassageRecommendationStore",
            return_value=store,
        ), mock.patch(
            "src.mcp.tools.fairino_massage.runtime.threading.Thread",
            _NoopThread,
        ):
            result = asyncio.run(self.runtime.start(actions="all", target="back"))

        self.assertTrue(result["success"])
        self.assertTrue(result["pending_force_applied"])
        self.assertEqual(result["force_target_n"], 5.25)
        self.assertIn("BMI 建议", result["message"])
        self.assertIn("基准 5 牛", result["message"])
        store.consume.assert_called_once_with(5.0)
        self.assertTrue(self.runtime._worker_thread.args[5])

    def test_bmi_recommendation_follows_current_existing_baseline(self):
        # `force_target_n` may still contain an old, manually selected value.
        # A new massage must instead use the baseline resolved by the existing
        # runtime logic (`default_force_target_n` here), then apply BMI factor.
        self.runtime._state.update(
            default_force_target_n=14.0,
            force_target_n=5.0,
            pending_force_preset=None,
        )
        self.runtime._save_state_unlocked()
        recommendation = {
            "factor": 1.05,
            "requested_force_n": 14.7,
            "category": "超重",
        }
        store = mock.Mock()
        store.consume.return_value = recommendation

        with mock.patch(
            "src.mcp.tools.fairino_massage.runtime.MassageRecommendationStore",
            return_value=store,
        ), mock.patch(
            "src.mcp.tools.fairino_massage.runtime.threading.Thread",
            _NoopThread,
        ):
            result = asyncio.run(self.runtime.start(actions="all", target="back"))

        self.assertTrue(result["success"])
        self.assertEqual(result["force_target_n"], 14.7)
        store.consume.assert_called_once_with(14.0)

    def test_mismatched_preset_is_discarded_instead_of_applied_later(self):
        asyncio.run(
            self.runtime.set_pending_force(
                target_force_n=1.5,
                target="back",
                actions="shun_jin",
            )
        )

        with mock.patch(
            "src.mcp.tools.fairino_massage.runtime.threading.Thread",
            _NoopThread,
        ):
            result = asyncio.run(self.runtime.start(actions="all", target="back"))

        self.assertTrue(result["pending_force_discarded"])
        self.assertEqual(result["force_target_n"], 10.0)
        self.assertIsNone(result["state"]["pending_force_preset"])
        self.assertEqual(
            result["state"]["last_pending_force_preset"]["status"], "discarded"
        )

    def test_qualitative_softer_preference_uses_default_step(self):
        result = asyncio.run(
            self.runtime.set_pending_force(
                direction="softer",
                target="back",
                actions="all",
            )
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["direction"], "softer")
        self.assertEqual(result["force_target_n"], 5.0)

    def test_missing_force_and_direction_does_not_create_a_preset(self):
        result = asyncio.run(self.runtime.set_pending_force())

        self.assertFalse(result["success"])
        self.assertEqual(result["state"]["force_target_n"], 10.0)
        self.assertIsNone(result["state"]["pending_force_preset"])

    def test_fresh_start_after_stop_gets_new_session_and_execution_artifacts(self):
        self.runtime._state.update(status="stopped", session_id="old-session")
        self.runtime._save_state_unlocked()

        with mock.patch(
            "src.mcp.tools.fairino_massage.runtime.threading.Thread",
            _NoopThread,
        ), mock.patch.object(
            runtime_module,
            "_new_session_id",
            return_value="new-session",
        ), mock.patch.object(
            runtime_module,
            "_new_execution_id",
            return_value="new-execution",
        ):
            result = asyncio.run(self.runtime.start(actions="all", target="back"))

        self.assertTrue(result["success"])
        self.assertEqual(result["state"]["session_id"], "new-session")
        self.assertEqual(result["state"]["execution_id"], "new-execution")
        self.assertTrue(result["state"]["worker_log_path"].endswith("new-execution.log"))
        self.assertTrue(result["state"]["worker_result_path"].endswith("new-execution.json"))

    def test_cross_process_execution_lock_is_detected(self):
        lock_path = self.root / "massage_execution.lock"
        with mock.patch.object(runtime_module, "EXECUTION_LOCK_PATH", lock_path):
            with lock_path.open("a+", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertTrue(runtime_module._execution_lock_held())
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            self.assertFalse(runtime_module._execution_lock_held())

    def test_worker_reports_partial_rubbing_without_an_error_or_extra_home_move(self):
        session_id, execution_id = "session", "execution"
        self.runtime._state.update(session_id=session_id, execution_id=execution_id, status="running")
        self.runtime._save_state_unlocked()
        result_path = self.root / "worker.json"
        proc = mock.Mock()
        worker_result = {
            "ok": False,
            "execute": {"report": {
                "status": "partial",
                "point_failures": [{"point": 7, "stage": "揉法接触不足"}],
            }},
        }

        def finish_worker():
            result_path.write_text(json.dumps(worker_result), encoding="utf-8")
            return 0

        proc.wait.side_effect = finish_worker
        with mock.patch.object(
            self.runtime, "_execution_artifact_paths", return_value=(result_path, self.root / "worker.log")
        ), mock.patch.object(
            runtime_module.subprocess, "Popen", return_value=proc
        ), mock.patch.object(self.runtime, "_return_robot_home") as home:
            self.runtime._run_actions_worker(
                session_id, "back", str(self.trajectory_path), ["rou_fa"], 5.0,
                True, "rou_fa", 0, "", 0, 0, execution_id,
            )

        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.assertEqual(state["status"], "stopped")
        self.assertIn("第7点揉法接触不足", state["message"])
        self.assertIn("部分完成", runtime_module._status_summary(state))
        home.assert_not_called()

    def test_timeout_termination_signals_the_worker_process_group(self):
        proc = mock.Mock()
        proc.wait.return_value = 0
        with mock.patch.object(self.runtime, "_signal_worker_group") as signal_group, mock.patch.object(
            self.runtime,
            "_worker_target_alive",
            return_value=False,
        ), mock.patch.object(runtime_module.os, "getpgid", return_value=22345):
            self.runtime._terminate_worker_group(proc, 12345)

        signal_group.assert_called_once_with(
            12345,
            runtime_module.signal.SIGTERM,
            pgid=22345,
        )


class NumberPropertyTests(unittest.TestCase):
    def test_rou_fa_is_explicit_optional_action_not_part_of_all(self):
        self.assertEqual(runtime_module._normalize_massage_actions("rou_fa"), ["rou_fa"])
        self.assertNotIn("rou_fa", runtime_module._normalize_massage_actions("all"))

    def test_rou_fa_uses_its_own_baseline_before_bmi_is_applied(self):
        baseline = runtime_module._default_force_target_n(
            {"target": "back", "default_force_target_n": 42.0},
            "back",
            ["rou_fa"],
        )

        self.assertEqual(baseline, runtime_module.ROU_FA_FORCE_N)

    def test_number_property_preserves_fractional_force(self):
        properties = PropertyList([Property("target_force_n", PropertyType.NUMBER)])

        parsed = properties.parse_arguments({"target_force_n": 1.5})

        self.assertEqual(parsed["target_force_n"], 1.5)
        self.assertEqual(properties.to_json()["target_force_n"]["type"], "number")

    def test_pending_force_tool_is_registered_with_fractional_target(self):
        registered = []
        manager = FairinoMassageToolsManager()

        manager.init_tools(
            registered.append,
            PropertyList,
            Property,
            PropertyType,
        )

        tool = next(
            item
            for item in registered
            if item[0] == "self.fairino_massage.set_pending_force"
        )
        self.assertEqual(
            tool[2].to_json()["target_force_n"]["type"],
            "number",
        )
        self.assertIn("明确同意后才调用", tool[1])


if __name__ == "__main__":
    unittest.main()
