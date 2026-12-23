import unittest
from unittest.mock import MagicMock, patch
import sys
import os
os.environ.setdefault("KAIA_CAPABILITY_TOKEN_SECRET", "test_signing_secret_key_2026")
import json

# Add parent directory and core directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))

from kaia_cli import KaiaCLI, submit_approved_intent, validate_command_intent
from core.gate_client import GateOutcomeUnknown

class TestKaiaCLI(unittest.TestCase):
    def setUp(self):
        self.cli = KaiaCLI()

    @patch('psutil.cpu_percent')
    @patch('psutil.virtual_memory')
    def test_get_system_status_structure(self, mock_memory, mock_cpu):
        # Mock psutil returns
        mock_cpu.return_value = 10.5
        mock_mem = MagicMock()
        mock_mem.total = 16 * 1024**3
        mock_mem.available = 8 * 1024**3
        mock_mem.percent = 50.0
        mock_mem.used = 8 * 1024**3
        mock_memory.return_value = mock_mem

        status = self.cli.get_system_status()
        
        self.assertIn('timestamp', status)
        self.assertIn('cpu_info', status)
        self.assertIn('memory_info', status)
        self.assertIn('temperatures', status)
        self.assertIn('network_io', status)
        
        self.assertEqual(status['cpu_info']['usage'], 10.5)

    @patch('requests.post')
    def test_generate_command_safe(self, mock_post):
        # Mock LLM response for a safe diagnostics intent
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "message": {
                "content": '{"action": "diagnostics", "query_type": "ss", "args": ["-t", "-a"], "justification": "Check active tcp connections", "session_id": "test_session"}'
            }
        }
        mock_post.return_value = mock_response

        # Mock availability check to always return success
        with patch('utils.check_ollama_model_availability', return_value=('mistral', None)):
            command_json, error = self.cli.generate_command("show active tcp sockets")
            self.assertIsNone(error)
            parsed = json.loads(command_json)
            self.assertEqual(parsed["action"], "diagnostics")
            self.assertEqual(parsed["query_type"], "ss")
            
            # Stricter Pydantic schema validation as required by coding spec #4
            from security.schemas import DiagnosticsRequest
            try:
                req = DiagnosticsRequest(**parsed)
            except Exception as e:
                self.fail(f"Pydantic validation failed for generated command schema: {e}")

    @patch('requests.post')
    def test_generate_command_invalid_json(self, mock_post):
        # Mock LLM response returning invalid JSON
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "message": {
                "content": "Not a JSON response"
            }
        }
        mock_post.return_value = mock_response

        with patch('utils.check_ollama_model_availability', return_value=('mistral', None)):
            command, error = self.cli.generate_command("something")
            self.assertEqual(command, "")
            self.assertIn("Failed to generate structured intent", error)

    def test_invalid_proposals_never_reach_the_confirmation_prompt(self):
        for item in (None, [], 1, "foo", {}, {"action": ["diagnostics"]},
                     {"action": "unknown"}, {"action": "block_ip", "target_ip": "192.0.2.1"},
                     {"action": "run_script", "script_name": "*", "justification": "test"}):
            with self.subTest(item=item), self.assertRaises(ValueError):
                validate_command_intent(item)

    def test_proposal_drops_model_supplied_token_and_session(self):
        proposal = validate_command_intent({
            "action": "block_ip", "target_ip": "192.0.2.1", "justification": "test",
            "session_id": "fake", "capability_token": "untrusted",
        })
        self.assertNotIn("capability_token", proposal)
        self.assertNotEqual(proposal["session_id"], "fake")
        self.assertEqual(proposal["protocol"], "all")

    @patch("utils.send_to_policy_gate")
    def test_script_output_does_not_turn_an_error_into_success(self, send):
        send.return_value = {"status": "error", "stdout": "started", "stderr": "failed to complete"}
        result = submit_approved_intent({"action": "run_script", "script_name": "demo.sh", "session_id": "s"})
        self.assertIn("failed to complete", result)
        self.assertNotIn("success", result)

    @patch("security.db.log_security_event")
    @patch("utils.send_to_policy_gate", side_effect=GateOutcomeUnknown())
    def test_lost_reply_is_not_reported_as_blocked(self, send, log):
        payload = {"action": "unblock_ip", "target_ip": "192.0.2.1", "session_id": "s"}
        result = submit_approved_intent(payload)
        self.assertIn("unknown", result)
        self.assertEqual(log.call_args.kwargs["disposition"], "unknown")
        self.assertEqual(json.loads(send.call_args.args[0]["capability_token"])["target"], payload["target_ip"])
        self.assertNotIn("capability_token", payload)


if __name__ == '__main__':
    unittest.main()
