"""Credential-free behavior tests for the protected Colab command."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).parent
ADC = json.dumps(dict(type="authorized_user", refresh_token="test-only", client_id="test", client_secret="test"))

# Fake only the external Colab boundary; never use real credentials or allocate hardware.
FAKE = """#!/usr/bin/env python3
import json, os, pathlib, sys
args = sys.argv[1:]
command = args[args.index('--config') + 2]
with open(os.environ['CALLS'], 'a') as f:
    f.write(command + (' ' + args[-1] if command == 'stop' else '') + '\\n')
case = os.environ['CASE']
if command == 'whoami' and case == 'bad-auth':
    print('PRIVATE-TEST-TOKEN')
    sys.exit(1)
if command == 'usage' and case == 'bad-usage':
    sys.exit(1)
if command == 'run':
    if case == 'bounded-request':
        expected = {'COLAB_CLI_REQUEST_TIMEOUT': '600', 'COLAB_CLI_ASSIGN_RETRIES': '0', 'COLAB_CLI_RETRY_BACKOFF': '0'}
        if any(os.getenv(k) != v for k, v in expected.items()):
            sys.exit(4)
        if args[args.index('--tpu') + 1] != 'v5e1':
            sys.exit(5)
    session = args[args.index('-s') + 1]
    pathlib.Path(os.environ['RUN_STARTED']).touch()
    if case in ('no-receipt', 'no-receipt-empty'):
        print('[colab] Allocation request for TPU V6E1 timed out.')
        print('PRIVATE-TEST-TOKEN')
        sys.exit(1)
    history = pathlib.Path.home() / '.config/colab-cli/history'
    history.mkdir(parents=True, exist_ok=True)
    (history / (session + '.jsonl')).write_text(json.dumps({'event_type': 'session_created', 'endpoint': 'test-endpoint'}) + '\\n')
    if case == 'ambiguous-receipt':
        with (history / (session + '.jsonl')).open('a') as f:
            f.write(json.dumps({'event_type': 'session_created', 'endpoint': 'other-endpoint'}) + '\\n')
        sys.exit(1)
    if case == 'run-failed':
        print('[colab] Session READY (private-session). Executing test.py...')
        print('TPU_PROBE_STAGE=remote_started')
        print('TPU_PROBE_STAGE=PRIVATE-TEST-TOKEN')
        sys.exit(7)
    print('TPU_PROBE_OK')
if command == 'stop':
    if case == 'orphan':
        sys.exit(1)
    pathlib.Path(os.environ['STOPPED']).touch()
if command == 'sessions':
    print('[colab] No active sessions found on server.')
"""


class ProtectedCommandTests(unittest.TestCase):
    def run_case(self, mode, case="ok", adc=ADC, allow="false"):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            bin_dir = work / "bin"
            bin_dir.mkdir()
            cli = bin_dir / "colab"
            cli.write_text(FAKE)
            cli.chmod(0o755)
            package = work / "colab_cli"
            package.mkdir()
            (package / "__init__.py").touch()
            (package / "auth.py").write_text("class AuthProvider:\n    ADC = 'adc'\n")
            (package / "common.py").write_text(
                "import os, pathlib, types\n"
                "def list_assignments():\n"
                "    case = os.environ['CASE']\n"
                "    started = pathlib.Path(os.environ['RUN_STARTED']).exists()\n"
                "    if case == 'baseline-failed' or (case == 'list-failed' and started): raise RuntimeError('PRIVATE-TEST-TOKEN')\n"
                "    if case == 'active-existing': return [types.SimpleNamespace(endpoint='unrelated-endpoint')]\n"
                "    if not started or case == 'no-receipt-empty' or pathlib.Path(os.environ['STOPPED']).exists(): return []\n"
                "    return [types.SimpleNamespace(endpoint='test-endpoint')]\n"
                "state = types.SimpleNamespace(client=types.SimpleNamespace(list_assignments=list_assignments))\n"
            )
            calls = work / "calls"
            env = dict(
                os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                PYTHONPATH=str(work), RUNNER_TEMP=tmp, HOME=tmp,
                MODE=mode, CASE=case, CALLS=str(calls), STOPPED=str(work / "stopped"),
                RUN_STARTED=str(work / "run-started"),
                COLAB_ADC_JSON=adc, COLAB_ALLOW_TPU=allow,
                COLAB_CLI_REQUEST_TIMEOUT="30", COLAB_CLI_ASSIGN_RETRIES="9", COLAB_CLI_RETRY_BACKOFF="99",
                REQUIREMENTS_SHA="test-hash", GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="1",
            )
            script = ROOT / "colab-ci.sh"
            if script.exists():
                command = ["bash", str(script)]
            else:
                # Exercise the previous inline implementation for the red test.
                import textwrap
                workflow = (ROOT.parent / ".github/workflows/fork-colab-qualification.yml").read_text()
                body = workflow.split("name: Authenticate and optionally run a bounded native TPU probe", 1)[1]
                command = ["bash", "-c", textwrap.dedent(body.split("        run: |\n", 1)[1])]
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=15)
            self.last_output = result.stdout + result.stderr
            self.assertNotIn("PRIVATE-TEST-TOKEN", self.last_output)
            self.assertNotIn("test-endpoint", self.last_output)
            self.assertNotIn("unrelated-endpoint", self.last_output)
            self.assertNotIn("test-only", result.stdout + result.stderr)
            # Exercise the same always-run fallback as GitHub Actions.
            for private in work.glob("colab.*"):
                self.assertFalse((private / "adc.json").exists(), "ADC survived primary failure")
            cleanup = subprocess.run(
                ["bash", str(ROOT / "colab-ci.sh"), "cleanup"],
                env=env, capture_output=True, text=True, timeout=15,
            )
            self.assertNotIn("test-only", cleanup.stdout + cleanup.stderr)
            self.assertNotIn("PRIVATE-TEST-TOKEN", cleanup.stdout + cleanup.stderr)
            self.assertNotIn("test-endpoint", cleanup.stdout + cleanup.stderr)
            self.assertFalse(list(work.glob("colab.*")), "private temp directory not removed")
            if result.returncode == 0:
                self.assertEqual(cleanup.returncode, 0)
            return result.returncode, calls.read_text().splitlines() if calls.exists() else []

    def test_empty_credentials_fail_before_cli(self):
        rc, calls = self.run_case("auth", adc="")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, [])

    def test_malformed_credentials_fail_before_cli(self):
        rc, calls = self.run_case("auth", adc="not-json")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, [])

    def test_no_tpu_without_cost_opt_in(self):
        rc, calls = self.run_case("v6e1")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, [])

    def test_bad_auth_cannot_be_hidden_by_empty_sessions(self):
        rc, calls = self.run_case("auth", case="bad-auth")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, ["whoami"])

    def test_usage_api_failure_fails_auth(self):
        rc, calls = self.run_case("auth", case="bad-usage")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage"])

    def test_auth_does_not_allocate(self):
        rc, calls = self.run_case("auth")
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage"])

    def test_read_only_auth_reports_server_inventory(self):
        rc, calls = self.run_case("auth", case="active-existing")
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage"])
        self.assertIn("Active Colab runtimes=1", self.last_output)

    def test_inventory_api_failure_blocks_hardware(self):
        rc, calls = self.run_case("v6e1", case="baseline-failed", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage"])

    def test_existing_remote_runtime_blocks_new_allocation(self):
        rc, calls = self.run_case("v6e1", case="active-existing", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage"])

    def test_missing_receipt_reports_new_runtime_without_stopping_it(self):
        rc, calls = self.run_case("v6e1", case="no-receipt", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage", "run"])
        self.assertIn("Colab probe exit=1", self.last_output)
        self.assertIn("Colab diagnostic=allocation_timeout", self.last_output)
        self.assertIn("New active runtimes observed=1", self.last_output)

    def test_empty_inventory_does_not_turn_unknown_allocation_into_success(self):
        rc, calls = self.run_case("v6e1", case="no-receipt-empty", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage", "run"])
        self.assertIn("New active runtimes observed=0", self.last_output)
        self.assertIn("Allocation endpoint unknown", self.last_output)

    def test_ambiguous_receipt_never_stops_any_runtime(self):
        rc, calls = self.run_case("v6e1", case="ambiguous-receipt", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage", "run"])
        self.assertIn("New active runtimes observed=1", self.last_output)

    def test_v5e1_overrides_inherited_retry_policy_and_keeps_single_request(self):
        rc, calls = self.run_case("v5e1", case="bounded-request", allow="true")
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage", "run", "stop test-endpoint"])
        self.assertIn("Colab allocation policy: HTTP timeout=600s, assignment retries=0", self.last_output)

    def test_native_probe_and_exact_endpoint_cleanup(self):
        rc, calls = self.run_case("v6e1", allow="true")
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage", "run", "stop test-endpoint"])

    def test_failed_run_still_cleans_up(self):
        rc, calls = self.run_case("v5e1", case="run-failed", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertIn("stop test-endpoint", calls)
        self.assertIn("Colab probe exit=7", self.last_output)
        self.assertIn("Colab diagnostic=session_ready", self.last_output)
        self.assertIn("TPU_PROBE_STAGE=remote_started", self.last_output)

    def test_orphan_is_failure_even_if_session_list_looks_empty(self):
        rc, calls = self.run_case("v6e1", case="orphan", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertIn("stop test-endpoint", calls)

    def test_cleanup_api_failure_fails_closed(self):
        rc, calls = self.run_case("v6e1", case="list-failed", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertIn("stop test-endpoint", calls)


if __name__ == "__main__":
    unittest.main()
