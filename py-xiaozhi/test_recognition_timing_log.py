import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src.application import Application


class VoiceTimingLogTests(unittest.TestCase):
    def test_stt_result_appends_one_line(self):
        with tempfile.TemporaryDirectory() as temp_dir, mock.patch.dict(
            "os.environ", {"MASSAGE_TIMING_LOG_DIR": temp_dir}
        ):
            app = object.__new__(Application)
            app.voice_test_only = True
            app.voice_test_timing = True
            app._voice_test_stopped_at = time.monotonic() - 0.1
            app.plugins = SimpleNamespace(notify_incoming_json=mock.AsyncMock())
            forwarded = []

            def spawn(coroutine, _name):
                forwarded.append(coroutine)
                coroutine.close()

            app.spawn = spawn
            app._on_incoming_json({"type": "stt", "text": "测试 语音"})

            lines = (Path(temp_dir) / "voice.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn("识别结果=测试 语音 识别等待耗时=", lines[0])
            self.assertEqual(len(forwarded), 1)


if __name__ == "__main__":
    unittest.main()
