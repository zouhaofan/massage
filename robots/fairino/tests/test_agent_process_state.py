import json
import tempfile
import unittest
from pathlib import Path

import ft_agent_process


class AgentProcessStateIsolationTests(unittest.TestCase):
    def test_preflight_pause_saves_newly_detected_trajectory_for_resume(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "current_session.json"
            control_path = Path(temp_dir) / "control.json"
            state_path.write_text(json.dumps({"trajectory_path": "old.json"}), encoding="utf-8")
            control_path.write_text(json.dumps({"request": "pause"}), encoding="utf-8")
            control = ft_agent_process.FileExecutionControl(
                "session", "execution", state_path, control_path
            )

            request = control.checkpoint({
                "stage": "shun_jin", "current_action": "prepare", "trajectory_path": "new.json",
            })

            self.assertEqual(request, "pause")
            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(state["trajectory_path"], "new.json")
            self.assertEqual(state["resume_action"], "prepare")

    def test_stale_session_cannot_overwrite_current_state(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "current_session.json"
            state_path.write_text(
                json.dumps(
                    {
                        "session_id": "new-session",
                        "execution_id": "new-execution",
                        "status": "running",
                    }
                ),
                encoding="utf-8",
            )

            ft_agent_process._update_state(
                state_path,
                "old-session",
                execution_id="old-execution",
                status="paused",
            )

            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(state["session_id"], "new-session")
            self.assertEqual(state["execution_id"], "new-execution")
            self.assertEqual(state["status"], "running")

    def test_stale_execution_cannot_overwrite_same_session(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "current_session.json"
            state_path.write_text(
                json.dumps(
                    {
                        "session_id": "same-session",
                        "execution_id": "new-execution",
                        "status": "running",
                    }
                ),
                encoding="utf-8",
            )

            ft_agent_process._update_state(
                state_path,
                "same-session",
                execution_id="old-execution",
                status="paused",
            )

            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertEqual(state["execution_id"], "new-execution")
            self.assertEqual(state["status"], "running")


if __name__ == "__main__":
    unittest.main()
