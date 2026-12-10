"""Credential-free behavior tests for the protected Colab command."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import runpy

ROOT = Path(__file__).parent
ADC = json.dumps(
    dict(
        type="authorized_user",
        refresh_token="test-only",
        client_id="test",
        client_secret="test",
    )
)

# Fake only the external Colab boundary; never use real credentials or allocate hardware.
FAKE = """#!/usr/bin/env python3
import json, os, pathlib, sys
args = sys.argv[1:]
command = args[args.index('--config') + 2]
with open(os.environ['CALLS'], 'a') as f:
    f.write(command + (' ' + args[-1] if command == 'stop' else '') + '\\n')
case = os.environ['CASE']
def comparison_lines():
    records = [dict(protocol='serialized_rng_v1', phase=phase, device='tpu',
                    losses=[1.0, 1.0], resumed_losses=[1.0, 1.0],
                    max_parameter_delta=0.0, max_loss_delta=0.0, batch_parity=True,
                    device_rng_restored=True, adapter_restored=True if phase == 'lora' else None)
               for phase in ('lora', 'full')]
    defect = case.split('-', 1)[1]
    changes = {
        'nonfinite': ('max_loss_delta', float('nan')),
        'negative': ('max_parameter_delta', -1.0),
        'oversized-number': ('max_parameter_delta', 1000001.0),
        'boolean-number': ('max_parameter_delta', True),
        'numeric-rng': ('device_rng_restored', 1),
        'numeric-adapter': ('adapter_restored', 1),
        'numeric-batch': ('batch_parity', 1),
        'unexpected-key': ('PRIVATE-TEST-TOKEN', True),
        'contradiction-batch': ('batch_parity', False),
        'contradiction-loss': ('losses', [2.0, 1.0]),
        'contradiction-resumed': ('resumed_losses', [2.0, 1.0]),
        'contradiction-parameter': ('max_parameter_delta', 0.25),
        'contradiction-loss-delta': ('max_loss_delta', 0.25),
    }
    if defect in changes:
        key, value = changes[defect]
        records[0][key] = value
    if defect == 'missing-proof':
        del records[0]['device_rng_restored']
    if defect == 'full-adapter':
        records[1]['adapter_restored'] = True
    if defect == 'duplicate-phase':
        records[1] = records[0].copy()
    if defect == 'partial':
        records[0].update(max_parameter_delta=0.25, batch_parity=False)
    if defect in ('partial', 'one-comparison'):
        records = records[:1]
    if defect == 'no-comparison':
        records = []
    lines = ['TINY_LFM3_COMPARISON ' + json.dumps(record) for record in records]
    if defect == 'malformed':
        lines[-1] = 'TINY_LFM3_COMPARISON {PRIVATE-TEST-TOKEN'
    if defect == 'oversized':
        lines[-1] = 'TINY_LFM3_COMPARISON ' + ' ' * 4097 + json.dumps(records[-1])
    if defect == 'too-many':
        lines += lines[:1]
    return lines

if command == 'whoami' and case == 'bad-auth':
    print('PRIVATE-TEST-TOKEN')
    sys.exit(1)
if command == 'whoami':
    print('Email: PRIVATE-TEST-TOKEN')
    print('Scopes:')
    print('  - https://www.googleapis.com/auth/userinfo.email')
    if case == 'api-scope-missing':
        pass
    elif case == 'api-readonly':
        print('  - https://www.googleapis.com/auth/colaboratory.readonly')
    else:
        print('  - https://www.googleapis.com/auth/colaboratory')
if command == 'usage':
    started = pathlib.Path(os.environ['RUN_STARTED']).exists()
    if case == 'bad-usage' or (case == 'usage-after-failed' and started):
        print('PRIVATE-TEST-TOKEN')
        sys.exit(1)
    balance = '97.65' if started else '98.76'
    rate = '0.00'
    assignments = '0'
    if case == 'usage-empty' and not started:
        balance = '0.00'
    if case == 'usage-malformed' and not started:
        balance = 'NaN'
    if case == 'usage-busy' and not started:
        rate = '2.00'
    if case == 'usage-active' and not started:
        assignments = '1'
    if case == 'usage-after-busy' and started:
        rate = '1.00'
    if case == 'usage-after-topup' and started:
        balance = '101.00'
    print(f'Current balance: {balance} compute units')
    print(f'Usage rate: {rate}/hr')
    print(f'Active assignments: {assignments}')
    if case == 'usage-duplicate':
        print(f'Current balance: {balance} compute units')
if command == 'test-public-api':
    print('PRIVATE-TEST-TOKEN')
    print('Public API (colaboratory.googleapis.com): ' + ('FAILED' if case == 'api-denied' else 'OK'))
    print('Tunnel API (colab.research.google.com):   OK')
    if case == 'api-malformed':
        print('Public API (colaboratory.googleapis.com): FAILED')
        print('Tunnel API (colab.research.google.com):   PRIVATE-TEST-TOKEN')
    if case == 'api-error':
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
    if os.environ['MODE'] == 'v5e1':
        payload = pathlib.Path(args[args.index('--timeout') + 2]).read_text()
        compile(payload, '<colab-payload>', 'exec')
        if 'liquid-launcher-admission.py' not in payload:
            sys.exit(6)
        if case.startswith('admission-relay-'):
            import contextlib, hashlib, io, subprocess, tempfile
            source = pathlib.Path('fork-qualification/liquid-launcher-admission.py').read_text()
            stub = source.split('\\nif __name__ == "__main__":', 1)[0]
            stub += '\\nif __name__ == "__main__":\\n    print("PRIVATE-TEST-TOKEN")\\n    print("LIQUID_ADMISSION=tpu_gpu_gate_reproduced")\\n'
            if case == 'admission-relay-failure':
                stub += '    raise SystemExit(7)\\n'
            tail = payload[payload.index('# Liquid launcher admission:'):]
            with tempfile.TemporaryDirectory() as tmp:
                script = pathlib.Path(tmp) / 'liquid-launcher-admission.py'
                script.write_text(stub)
                overlay = pathlib.Path(tmp) / 'liquid-source-requirements.txt'
                overlay.write_bytes(pathlib.Path('fork-qualification/liquid-source-requirements.txt').read_bytes())
                tail = tail.replace('/content/liquid-launcher-admission.py', str(script))
                tail = tail.replace('/content/liquid-source-requirements.txt', str(overlay))
                capture = io.StringIO()
                with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
                    try:
                        exec(tail, {'pathlib': pathlib, 'hashlib': hashlib, 'subprocess': subprocess,
                                    'python': sys.executable, 'uv': [sys.executable, '-c', 'pass']})
                    except SystemExit:
                        pass  # Reproduce a notebook caller returning zero despite child failure.
                output = capture.getvalue()
                if 'PRIVATE-TEST-TOKEN' in output or tmp in output:
                    sys.exit(9)
                print(output, end='', flush=True)
            sys.exit(0)
        print('LIQUID_ADMISSION_STAGE=source')
        print('LIQUID_ADMISSION_STAGE=PRIVATE-TEST-TOKEN')
        if case != 'admission-missing':
            print('LIQUID_ADMISSION=tpu_gpu_gate_reproduced')
        if case == 'admission-duplicate':
            print('LIQUID_ADMISSION=tpu_gpu_gate_reproduced')
        if case == 'admission-forged-failure':
            sys.exit(7)
    if case.startswith('relay-'):
        import contextlib, io, subprocess, tempfile

        payload = pathlib.Path(args[args.index('--timeout') + 2]).read_text()
        compile(payload, '<colab-payload>', 'exec')
        # Skip the genuine hardware setup. Execute the actual generated training
        # tail with a tiny child, keeping the production receipt validator/relay.
        tail = payload[payload.index("print('TPU_PROBE_STAGE=training_started'"):]
        source = pathlib.Path('fork-qualification/tiny-lfm3-control.py').read_text()
        body = [
            "print('TINY_LFM3_STAGE=setup', flush=True)",
            "print('TINY_LFM3_STAGE=imports', file=sys.stderr, flush=True)",
            "print('TINY_LFM3_RNG=tpu_serialized_replay_passed', flush=True)",
            "print('PRIVATE-TEST-TOKEN', flush=True)",
            "print('TINY_LFM3_ERROR=RuntimeError: PRIVATE-TEST-TOKEN', file=sys.stderr, flush=True)",
        ]
        if case == 'relay-failure':
            body += [
                "print('TINY_LFM3_ERROR=NotImplementedError', file=sys.stderr, flush=True)",
                "print('TINY_LFM3_ERROR_CATEGORY=unsupported_operation', flush=True)",
                "print('TINY_LFM3_LINE=123', flush=True)",
                "raise SystemExit(7)",
            ]
        elif case == 'relay-safetensor':
            body += [
                "class SafetensorError(Exception): pass",
                "try:",
                "    raise SafetensorError('Error while deserializing header: device tpu:0 is invalid')",
                "except SafetensorError as error:",
                "    report_failure(error)",
                "raise SystemExit(1)",
            ]
        elif case == 'relay-signal':
            body += ["import signal", "os.kill(os.getpid(), signal.SIGTERM)"]
        elif case == 'relay-partial':
            body += ["print(" + repr(line) + ", flush=True)" for line in comparison_lines()]
            body += ["raise SystemExit(7)"]
        else:
            result = {
                'protocol': 'serialized_rng_v1',
                'model_revision': 'ee037c801258b00ba28d9af237839e33443137f9',
                'data_sha256': 'db00326eab65285fe6885ebb90b615102431603feea437e6ad9e6bf898720aca',
                'device': 'tpu', 'dtype': 'float32',
            }
            for name in ('lora', 'full'):
                result[name] = {'losses': [1.0] * 5, 'resumed_losses': [1.0] * 2,
                                'steps': 5, 'resume_start': 3, 'resumed_steps': [4, 5],
                                'finite_gradients': True, 'checkpoint_reload': True,
                                'optimizer_restored': True, 'scheduler_restored': True,
                                'device_rng_restored': True, 'batch_parity': True,
                                'adapter_restored': True if name == 'lora' else None,
                                'weight_updates': True, 'resume_weight_updates': True,
                                'resume_max_abs_delta': 0.0}
            if case == 'relay-invalid':
                result['device'] = 'PRIVATE-TEST-TOKEN'
            if case in ('relay-optimizer-unrestored', 'relay-scheduler-unrestored',
                        'relay-device_rng-unrestored', 'relay-adapter-unrestored'):
                result['lora'][case.split('-')[1] + '_restored'] = False
            body += ["print(" + repr(line) + ", flush=True)" for line in comparison_lines()]
            line = "TINY_LFM3_RECEIPT " + json.dumps(result)
            body += ["print(" + repr(line) + ", flush=True)"]
            if case == 'relay-duplicate':
                body += ["print(" + repr(line) + ", flush=True)"]
            if case == 'relay-forged-failure':
                body += ["raise SystemExit(7)"]
            if case == 'relay-forged-signal':
                body += ["import signal", "os.kill(os.getpid(), signal.SIGTERM)"]
        # Keep the exact production standard-library helpers, but replace the
        # training entrypoint with a deterministic non-ML subprocess.
        stub = (source.split('\\nif __name__ == "__main__":', 1)[0]
                + '\\nif __name__ == "__main__":\\n    '
                + '\\n    '.join(body) + '\\n')
        # In the parent, Python's stdout is a Jupyter-like stream; inherited OS
        # stdout/stderr bypass it. Hide those FDs to reproduce the lost markers.
        with tempfile.TemporaryDirectory() as tmp:
            script = str(pathlib.Path(tmp) / 'control.py')
            work = str(pathlib.Path(tmp) / 'work')
            tail = tail.replace(repr(source), repr(stub), 1)
            tail = tail.replace("'/content/tiny-lfm3-control.py'", repr(script))
            tail = tail.replace("'/content/tiny-lfm3-control'", repr(work))
            assert repr(stub) in tail
            capture = io.StringIO()
            sys.stdout.flush()
            sys.stderr.flush()
            saved = [os.dup(1), os.dup(2)]
            rc = 0
            try:
                with open(os.devnull, 'w') as sink:
                    os.dup2(sink.fileno(), 1)
                    os.dup2(sink.fileno(), 2)
                    with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
                        try:
                            exec(tail, {'pathlib': pathlib, 'subprocess': subprocess,
                                        'python': str(pathlib.Path(tmp) / 'missing-python')
                                        if case == 'relay-launch' else sys.executable})
                        except SystemExit as e:
                            rc = e.code if isinstance(e.code, int) else 1
                        except Exception:
                            rc = 1
            finally:
                for fd, original in zip((1, 2), saved):
                    os.dup2(original, fd)
                    os.close(original)
            output = capture.getvalue()
            # Assert safety at the remote kernel boundary, not just after grep.
            if 'PRIVATE-TEST-TOKEN' in output or tmp in output:
                sys.exit(9)
            print(output, end='', flush=True)
            sys.exit(rc)
    if case == 'training-error':
        print('[colab] Session READY (private-session). Executing test.py...')
        print('TPU_PROBE_STAGE=training_started')
        print('TINY_LFM3_STAGE=imports')
        print('TINY_LFM3_STAGE=lora_fresh_train')
        print('TINY_LFM3_ERROR=NotImplementedError')
        print('TINY_LFM3_ERROR_CATEGORY=unsupported_operation')
        print('TINY_LFM3_LINE=123')
        print('TINY_LFM3_STAGE=PRIVATE-TEST-TOKEN')
        print('TINY_LFM3_ERROR=RuntimeError: PRIVATE-TEST-TOKEN')
        print('TINY_LFM3_ERROR_CATEGORY=PRIVATE-TEST-TOKEN')
        print('TINY_LFM3_LINE=123 PRIVATE-TEST-TOKEN')
        sys.exit(1)
    if case.startswith('training-'):
        i = args.index('--timeout')
        payload = pathlib.Path(args[i + 2]).read_text()
        compile(payload, '<colab-payload>', 'exec')
        if args[args.index('--tpu') + 1] != 'v5e1' or 'tiny-lfm3-control.py' not in payload:
            sys.exit(6)
        if case != 'training-smoke-only':
            print('TPU_PROBE_STAGE=training_started')
            print('TPU_PROBE_STAGE=training_passed')
            print('TINY_LFM3_RNG=tpu_serialized_replay_passed')
            for line in comparison_lines():
                print(line)
            if case == 'training-partial':
                sys.exit(7)
            result = {
                'protocol': 'serialized_rng_v1',
                'model_revision': 'ee037c801258b00ba28d9af237839e33443137f9',
                'data_sha256': 'db00326eab65285fe6885ebb90b615102431603feea437e6ad9e6bf898720aca',
                'device': 'tpu', 'dtype': 'float32',
            }
            for name in ('lora', 'full'):
                result[name] = {'losses': [1.0] * 5, 'resumed_losses': [1.0] * 2,
                                'steps': 5, 'resume_start': 3, 'resumed_steps': [4, 5],
                                'finite_gradients': True, 'checkpoint_reload': True,
                                'optimizer_restored': True, 'scheduler_restored': True,
                                'device_rng_restored': True, 'batch_parity': True,
                                'adapter_restored': True if name == 'lora' else None,
                                'weight_updates': True, 'resume_weight_updates': True,
                                'resume_max_abs_delta': 0.0}
            if case == 'training-bad-receipt':
                result['device'] = 'PRIVATE-TEST-TOKEN'
            print('TINY_LFM3_RECEIPT ' + json.dumps(result))
            if case != 'training-child-exit-missing':
                print('TINY_LFM3_CHILD_EXIT=' + ('7' if case == 'training-child-exit-nonzero' else '0'))
            if case == 'training-child-exit-duplicate':
                print('TINY_LFM3_CHILD_EXIT=0')
            sys.stdout.flush()
            if case == 'training-forged-failure':
                sys.exit(7)
            if case == 'training-forged-signal':
                import signal
                os.kill(os.getpid(), signal.SIGTERM)
if command == 'stop':
    if case == 'orphan':
        sys.exit(1)
    pathlib.Path(os.environ['STOPPED']).touch()
if command == 'sessions':
    print('[colab] No active sessions found on server.')
"""


class ProtectedCommandTests(unittest.TestCase):
    def comparison_records(self):
        return [
            json.loads(line.split(" ", 1)[1])
            for line in self.last_output.splitlines()
            if line.startswith("TINY_LFM3_COMPARISON ")
        ]

    def run_case(self, mode, case="ok", adc=ADC, allow="false", attempt="1"):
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
                "    if case.startswith('release-'):\n"
                "        if case == 'release-multiple': return [types.SimpleNamespace(endpoint=e) for e in ('test-endpoint', 'unrelated-endpoint')]\n"
                "        if case == 'release-empty': return []\n"
                "        counter = pathlib.Path(os.environ['CALLS'] + '.inventory')\n"
                "        n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
                "        counter.write_text(str(n))\n"
                "        if case == 'release-changed' and n > 1: return [types.SimpleNamespace(endpoint='unrelated-endpoint')]\n"
                "        if pathlib.Path(os.environ['STOPPED']).exists():\n"
                "            if case == 'release-list-failed': raise RuntimeError('PRIVATE-TEST-TOKEN')\n"
                "            return []\n"
                "        return [types.SimpleNamespace(endpoint='test-endpoint')]\n"
                "    if not started or case == 'no-receipt-empty' or pathlib.Path(os.environ['STOPPED']).exists(): return []\n"
                "    return [types.SimpleNamespace(endpoint='test-endpoint')]\n"
                "def unassign(endpoint):\n"
                "    with open(os.environ['CALLS'], 'a') as f: f.write('unassign ' + endpoint + '\\n')\n"
                "    if os.environ['CASE'] == 'release-failed': raise RuntimeError('PRIVATE-TEST-TOKEN')\n"
                "    pathlib.Path(os.environ['STOPPED']).touch()\n"
                "def public_specs(url, *, timeout, allow_redirects):\n"
                "    assert url == 'https://colaboratory.googleapis.com/v1beta/runtimespecs' and timeout == 20 and not allow_redirects\n"
                "    case = os.environ['CASE']\n"
                "    with open(os.environ['CALLS'], 'a') as f: f.write('public-specs-get\\n')\n"
                "    if case == 'api-transport': raise RuntimeError('PRIVATE-TEST-TOKEN')\n"
                "    reasons = {'api-scope-missing': 'ACCESS_TOKEN_SCOPE_INSUFFICIENT', 'api-disabled': 'SERVICE_DISABLED', 'api-unrecognized': 'PRIVATE-TEST-TOKEN'}\n"
                "    if case in reasons: return types.SimpleNamespace(status_code=403, json=lambda: {'error': {'details': [{'@type': 'type.googleapis.com/google.rpc.ErrorInfo', 'domain': 'googleapis.com', 'reason': reasons[case], 'metadata': {'consumer': 'PRIVATE-TEST-TOKEN'}}]}})\n"
                "    if case == 'api-bad-response': return types.SimpleNamespace(status_code=200, json=lambda: {'runtimeSpecs': 'PRIVATE-TEST-TOKEN'})\n"
                "    specs = [] if case == 'api-unlisted' else [{'key': {'variant': 'VARIANT_TPU', 'accelerator': 'V5E1', 'shape': 'SHAPE_STANDARD'}, 'eligible': case != 'api-ineligible'}]\n"
                "    if case != 'api-unlisted':\n"
                "        specs.append({'key': {'variant': 'VARIANT_TPU', 'accelerator': 'V6E1', 'shape': 'SHAPE_STANDARD'}, 'eligible': case != 'api-v6e1-ineligible'})\n"
                "        t4 = {'key': {'variant': 'VARIANT_GPU', 'accelerator': 'T4', 'shape': 'SHAPE_HIGHMEM' if case == 'api-t4-wrong-shape' else 'SHAPE_STANDARD'}, 'eligible': case != 'api-t4-ineligible'}\n"
                "        specs.append(t4)\n"
                "        if case == 'api-t4-duplicate': specs.append(t4.copy())\n"
                "        for accelerator in ('A100', 'L4'):\n"
                "            specs.append({'key': {'variant': 'VARIANT_GPU', 'accelerator': accelerator, 'shape': 'SHAPE_STANDARD'}, 'eligible': case != 'api-' + accelerator.lower() + '-ineligible'})\n"
                "    return types.SimpleNamespace(status_code=200, json=lambda: {'runtimeSpecs': specs})\n"
                "def public_inventory(method, url, *, timeout, allow_redirects):\n"
                "    assert method == 'GET' and url == 'https://colaboratory.googleapis.com/v1beta/runtimes' and timeout == 10 and not allow_redirects\n"
                "    case = os.environ['CASE']\n"
                "    with open(os.environ['CALLS'], 'a') as f: f.write('public-inventory-get\\n')\n"
                "    if case == 'api-public-transport': raise RuntimeError('PRIVATE-TEST-TOKEN')\n"
                "    if case == 'api-public-denied': return types.SimpleNamespace(status_code=403, json=lambda: {'error': 'PRIVATE-TEST-TOKEN'})\n"
                "    if case == 'api-public-malformed': return types.SimpleNamespace(status_code=200, json=lambda: {'runtimes': 'PRIVATE-TEST-TOKEN'})\n"
                "    if case == 'api-public-paginated': return types.SimpleNamespace(status_code=200, json=lambda: {'runtimes': [], 'nextPageToken': 'PRIVATE-TEST-TOKEN'})\n"
                "    return types.SimpleNamespace(status_code=200, json=lambda: {'runtimes': [{'name': 'PRIVATE-TEST-TOKEN'}] if case == 'api-public-active' else []})\n"
                "session = types.SimpleNamespace(get=public_specs, request=public_inventory, credentials=types.SimpleNamespace(quota_project_id=None if os.environ['CASE'] == 'api-scope-missing' else 'PRIVATE-TEST-TOKEN'))\n"
                "state = types.SimpleNamespace(client=types.SimpleNamespace(list_assignments=list_assignments, unassign=unassign, session=session))\n"
            )
            calls = work / "calls"
            env = dict(
                os.environ,
                PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                PYTHONPATH=str(work),
                RUNNER_TEMP=tmp,
                HOME=tmp,
                MODE=mode,
                CASE=case,
                CALLS=str(calls),
                STOPPED=str(work / "stopped"),
                RUN_STARTED=str(work / "run-started"),
                COLAB_ADC_JSON=adc,
                COLAB_ALLOW_TPU=allow,
                COLAB_CLI_REQUEST_TIMEOUT="30",
                COLAB_CLI_ASSIGN_RETRIES="9",
                COLAB_CLI_RETRY_BACKOFF="99",
                REQUIREMENTS_SHA="test-hash",
                GITHUB_RUN_ID="123",
                GITHUB_RUN_ATTEMPT=attempt,
            )
            script = ROOT / "colab-ci.sh"
            if script.exists():
                command = ["bash", str(script)]
            else:
                # Exercise the previous inline implementation for the red test.
                import textwrap

                workflow = (
                    ROOT.parent / ".github/workflows/fork-colab-qualification.yml"
                ).read_text()
                body = workflow.split(
                    "name: Authenticate and optionally run a bounded native TPU probe",
                    1,
                )[1]
                command = [
                    "bash",
                    "-c",
                    textwrap.dedent(body.split("        run: |\n", 1)[1]),
                ]
            result = subprocess.run(
                command, env=env, capture_output=True, text=True, timeout=15
            )
            self.last_output = result.stdout + result.stderr
            self.assertNotIn("PRIVATE-TEST-TOKEN", self.last_output)
            self.assertNotIn("test-endpoint", self.last_output)
            self.assertNotIn("unrelated-endpoint", self.last_output)
            self.assertNotIn("test-only", result.stdout + result.stderr)
            # Exercise the same always-run fallback as GitHub Actions.
            for private in work.glob("colab.*"):
                self.assertFalse(
                    (private / "adc.json").exists(), "ADC survived primary failure"
                )
            cleanup = subprocess.run(
                ["bash", str(ROOT / "colab-ci.sh"), "cleanup"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotIn("test-only", cleanup.stdout + cleanup.stderr)
            self.assertNotIn("PRIVATE-TEST-TOKEN", cleanup.stdout + cleanup.stderr)
            self.assertNotIn("test-endpoint", cleanup.stdout + cleanup.stderr)
            self.last_output += cleanup.stdout + cleanup.stderr
            for raw_balance in ("98.76", "97.65", "101.00", "Current balance:"):
                self.assertNotIn(raw_balance, self.last_output)
            self.assertFalse(
                list(work.glob("colab.*")), "private temp directory not removed"
            )
            if result.returncode == 0:
                self.assertEqual(cleanup.returncode, 0)
            return (
                result.returncode,
                calls.read_text().splitlines() if calls.exists() else [],
            )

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

    def test_resource_profiles_preserve_cost_and_first_attempt_gates(self):
        lifecycle = runpy.run_path(str(ROOT / "public-v5e1-lifecycle.py"))
        for mode in (*lifecycle["RESOURCE_MODES"], lifecycle["R_MODE"]):
            with self.subTest(mode=mode):
                rc, calls = self.run_case(mode)
                self.assertNotEqual(rc, 0)
                self.assertEqual(calls, [])
                rc, calls = self.run_case(mode, allow="true", attempt="2")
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
        self.assertEqual(
            calls,
            [
                "whoami",
                "usage",
                "test-public-api",
                "public-specs-get",
                "public-inventory-get",
            ],
        )
        self.assertIn("Colab public API access=ok", self.last_output)
        self.assertIn("Colab tunnel API access=ok", self.last_output)

    def test_auth_reports_only_allowlisted_api_access(self):
        for case, public, tunnel in (
            ("api-denied", "failed", "ok"),
            ("api-malformed", "unknown", "unknown"),
            ("api-error", "unknown", "unknown"),
        ):
            with self.subTest(case=case):
                rc, calls = self.run_case("auth", case=case)
                self.assertEqual(rc, 0)
                self.assertEqual(
                    calls,
                    [
                        "whoami",
                        "usage",
                        "test-public-api",
                        "public-specs-get",
                        "public-inventory-get",
                    ],
                )
                self.assertIn(f"Colab public API access={public}", self.last_output)
                self.assertIn(f"Colab tunnel API access={tunnel}", self.last_output)
                self.assertNotIn("PRIVATE-TEST-TOKEN", self.last_output)

    def test_auth_reports_only_bounded_scope_quota_and_runtime_spec_status(self):
        for case, scope, quota, http, reason, eligibility in (
            ("ok", "full", "present", "200", "none", "eligible"),
            ("api-readonly", "readonly", "present", "200", "none", "eligible"),
            (
                "api-scope-missing",
                "missing",
                "absent",
                "403",
                "ACCESS_TOKEN_SCOPE_INSUFFICIENT",
                "unknown",
            ),
            ("api-disabled", "full", "present", "403", "SERVICE_DISABLED", "unknown"),
            ("api-unrecognized", "full", "present", "403", "unknown", "unknown"),
            ("api-bad-response", "full", "present", "200", "none", "unknown"),
            ("api-ineligible", "full", "present", "200", "none", "ineligible"),
            ("api-unlisted", "full", "present", "200", "none", "not_listed"),
            ("api-transport", "full", "present", "unknown", "unknown", "unknown"),
        ):
            with self.subTest(case=case):
                rc, calls = self.run_case("auth", case=case)
                self.assertEqual(rc, 0)
                self.assertEqual(
                    calls,
                    [
                        "whoami",
                        "usage",
                        "test-public-api",
                        "public-specs-get",
                        "public-inventory-get",
                    ],
                )
                for field, value in (
                    ("Colab granted scope", scope),
                    ("Colab quota project", quota),
                    ("Colab runtime specs HTTP", http),
                    ("Colab runtime specs reason", reason),
                    ("Colab v5e1 standard eligibility", eligibility),
                ):
                    self.assertIn(f"{field}={value}", self.last_output)
                self.assertNotIn("PRIVATE-TEST-TOKEN", self.last_output)

    def test_auth_reports_public_inventory_and_t4_eligibility(self):
        for case, inventory_status, t4_status in (
            ("ok", "empty", "eligible"),
            ("api-public-active", "nonempty", "eligible"),
            ("api-public-denied", "unknown", "eligible"),
            ("api-public-malformed", "unknown", "eligible"),
            ("api-public-paginated", "unknown", "eligible"),
            ("api-public-transport", "unknown", "eligible"),
            ("api-t4-ineligible", "empty", "ineligible"),
            ("api-t4-duplicate", "empty", "unknown"),
            ("api-t4-wrong-shape", "empty", "not_listed"),
            ("api-unlisted", "empty", "not_listed"),
            ("api-bad-response", "empty", "unknown"),
            ("api-transport", "empty", "unknown"),
        ):
            with self.subTest(case=case):
                rc, calls = self.run_case("auth", case=case)
                self.assertEqual(rc, 0)
                self.assertEqual(
                    calls,
                    [
                        "whoami",
                        "usage",
                        "test-public-api",
                        "public-specs-get",
                        "public-inventory-get",
                    ],
                )
                self.assertIn(
                    f"Colab public inventory={inventory_status}", self.last_output
                )
                self.assertIn(
                    f"Colab t4 standard eligibility={t4_status}", self.last_output
                )
                self.assertNotIn("PRIVATE-TEST-TOKEN", self.last_output)

    def test_auth_reports_alternative_gpu_eligibility_without_allocation(self):
        for case, a100, l4 in (
            ("ok", "eligible", "eligible"),
            ("api-a100-ineligible", "ineligible", "eligible"),
            ("api-l4-ineligible", "eligible", "ineligible"),
            ("api-unlisted", "not_listed", "not_listed"),
            ("api-transport", "unknown", "unknown"),
        ):
            with self.subTest(case=case):
                rc, calls = self.run_case("auth", case=case)
                self.assertEqual(rc, 0)
                self.assertEqual(
                    calls,
                    [
                        "whoami",
                        "usage",
                        "test-public-api",
                        "public-specs-get",
                        "public-inventory-get",
                    ],
                )
                self.assertIn(
                    f"Colab a100 standard eligibility={a100}", self.last_output
                )
                self.assertIn(f"Colab l4 standard eligibility={l4}", self.last_output)
                self.assertNotIn("PRIVATE-TEST-TOKEN", self.last_output)

    def test_auth_reports_v6e1_eligibility_without_allocation(self):
        for case, status in (
            ("ok", "eligible"),
            ("api-v6e1-ineligible", "ineligible"),
            ("api-unlisted", "not_listed"),
            ("api-transport", "unknown"),
        ):
            with self.subTest(case=case):
                rc, calls = self.run_case("auth", case=case)
                self.assertEqual(rc, 0)
                self.assertEqual(
                    calls,
                    [
                        "whoami",
                        "usage",
                        "test-public-api",
                        "public-specs-get",
                        "public-inventory-get",
                    ],
                )
                self.assertIn(
                    f"Colab v6e1 standard eligibility={status}", self.last_output
                )
                self.assertNotIn("PRIVATE-TEST-TOKEN", self.last_output)

    def test_explicit_profiles_keep_existing_protected_gates(self):
        workflow = (
            ROOT.parent / ".github/workflows/fork-colab-qualification.yml"
        ).read_text()
        for mode in (
            "cpu-highmem-r-qualification",
            "a100-public-smoke",
            "g4-public-smoke",
            "l4-public-smoke",
            "v6e1-public-smoke",
        ):
            with self.subTest(mode=mode):
                self.assertIn(mode, workflow)
                rc, calls = self.run_case(mode, allow="false")
                self.assertNotEqual(rc, 0)
                self.assertEqual(calls, [])
                self.assertIn("owner approval required", self.last_output)
                rc, calls = self.run_case(mode, allow="true", attempt="2")
                self.assertNotEqual(rc, 0)
                self.assertEqual(calls, [])
                self.assertIn("cannot be rerun", self.last_output)
                rc, calls = self.run_case(mode, case="usage-empty", allow="true")
                self.assertNotEqual(rc, 0)
                self.assertEqual(calls, ["whoami", "usage"])
                self.assertIn(
                    "Colab compute-unit budget gate not met", self.last_output
                )
                rc, calls = self.run_case(mode, case="active-existing", allow="true")
                self.assertNotEqual(rc, 0)
                self.assertEqual(calls, ["whoami", "usage"])

    def test_read_only_auth_reports_server_inventory(self):
        rc, calls = self.run_case("auth", case="active-existing")
        self.assertEqual(rc, 0)
        self.assertEqual(
            calls,
            [
                "whoami",
                "usage",
                "test-public-api",
                "public-specs-get",
                "public-inventory-get",
            ],
        )
        self.assertIn("Active Colab runtimes=1", self.last_output)

    def test_auth_reports_private_budget_availability_without_allocating(self):
        rc, calls = self.run_case("auth")
        self.assertEqual(rc, 0)
        self.assertIn("Colab compute units balance before=positive", self.last_output)
        self.assertIn("Colab usage rate before=idle", self.last_output)
        self.assertIn("Colab usage assignments before=empty", self.last_output)
        self.assertNotIn("Colab account net debit=", self.last_output)
        self.assertNotIn("run", calls)

    def test_budget_guard_refuses_hardware_on_zero_unknown_or_busy_usage(self):
        for case in (
            "usage-empty",
            "usage-malformed",
            "usage-busy",
            "usage-active",
            "usage-duplicate",
        ):
            with self.subTest(case=case):
                rc, calls = self.run_case("v5e1-train", case=case, allow="true")
                self.assertNotEqual(rc, 0)
                self.assertEqual(calls, ["whoami", "usage"])
                self.assertIn(
                    "Colab compute-unit budget gate not met", self.last_output
                )

    def test_attempted_allocation_has_net_debit_receipt_even_after_failure(self):
        for case in ("training-ok", "run-failed", "no-receipt-empty"):
            with self.subTest(case=case):
                rc, calls = self.run_case("v5e1-train", case=case, allow="true")
                self.assertEqual(calls.count("run"), 1)
                self.assertEqual(calls.count("usage"), 2)
                self.assertIn("Colab account net debit=1.11", self.last_output)
                if case == "training-ok":
                    self.assertEqual(rc, 0)
                else:
                    self.assertNotEqual(rc, 0)

    def test_invalid_or_busy_after_snapshot_does_not_hide_cleanup(self):
        for case, debit in (
            ("usage-after-failed", "unknown"),
            ("usage-after-busy", "unknown"),
            ("usage-after-topup", "-2.24"),
        ):
            with self.subTest(case=case):
                rc, calls = self.run_case("v5e1", case=case, allow="true")
                self.assertEqual(rc, 0)
                self.assertIn("stop test-endpoint", calls)
                self.assertIn("Colab allocation release verified.", self.last_output)
                self.assertIn(f"Colab account net debit={debit}", self.last_output)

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
        self.assertEqual(calls, ["whoami", "usage", "run", "usage"])
        self.assertIn("Colab probe exit=1", self.last_output)
        self.assertIn("Colab diagnostic=allocation_timeout", self.last_output)
        self.assertIn("New active runtimes observed=1", self.last_output)

    def test_empty_inventory_does_not_turn_unknown_allocation_into_success(self):
        rc, calls = self.run_case("v6e1", case="no-receipt-empty", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage", "run", "usage"])
        self.assertIn("New active runtimes observed=0", self.last_output)
        self.assertIn("Allocation endpoint unknown", self.last_output)

    def test_ambiguous_receipt_never_stops_any_runtime(self):
        rc, calls = self.run_case("v6e1", case="ambiguous-receipt", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage", "run", "usage"])
        self.assertIn("New active runtimes observed=1", self.last_output)

    def test_v5e1_overrides_inherited_retry_policy_and_keeps_single_request(self):
        rc, calls = self.run_case("v5e1", case="bounded-request", allow="true")
        self.assertEqual(rc, 0)
        self.assertEqual(
            calls, ["whoami", "usage", "run", "stop test-endpoint", "usage"]
        )
        self.assertIn(
            "Colab allocation policy: HTTP timeout=600s, assignment retries=0",
            self.last_output,
        )

    def test_remote_training_relay_preserves_valid_receipt_and_child_markers(self):
        rc, calls = self.run_case("v5e1-train", case="relay-success", allow="true")
        self.assertEqual(rc, 0)
        self.assertEqual(
            calls, ["whoami", "usage", "run", "stop test-endpoint", "usage"]
        )
        for marker in (
            "TINY_LFM3_CHILD=script_written",
            "TINY_LFM3_CHILD=launched",
            "TINY_LFM3_STAGE=setup",
            "TINY_LFM3_STAGE=imports",
            "TINY_LFM3_CHILD_EXIT=0",
            "TINY_LFM3_RECEIPT ",
            "TPU_PROBE_STAGE=training_passed",
        ):
            self.assertIn(marker, self.last_output)
        self.assertEqual(
            [x["phase"] for x in self.comparison_records()], ["lora", "full"]
        )

    def test_native_liquid_admission_requires_one_proof_and_successful_child(self):
        for case in (
            "ok",
            "admission-missing",
            "admission-duplicate",
            "admission-forged-failure",
        ):
            with self.subTest(case=case):
                rc, calls = self.run_case("v5e1", case=case, allow="true")
                self.assertEqual(rc == 0, case == "ok")
                self.assertIn("stop test-endpoint", calls)
                self.assertEqual(calls.count("run"), 1)
                self.assertIn("LIQUID_ADMISSION_STAGE=source", self.last_output)
                self.assertEqual(
                    "LIQUID_ADMISSION=tpu_gpu_gate_reproduced" in self.last_output,
                    case == "ok",
                )
                self.assertNotIn("TINY_LFM3_RECEIPT", self.last_output)

    def test_generated_admission_tail_preserves_failure_through_notebook_exit(self):
        for case in ("admission-relay-success", "admission-relay-failure"):
            with self.subTest(case=case):
                rc, calls = self.run_case("v5e1", case=case, allow="true")
                self.assertEqual(rc == 0, case == "admission-relay-success")
                self.assertIn("stop test-endpoint", calls)
                self.assertEqual(calls.count("run"), 1)

    def test_admission_relay_rejects_false_proof_and_captures_private_output(self):
        relay = runpy.run_path(str(ROOT / "liquid-launcher-admission.py"))["relay"]
        marker = "LIQUID_ADMISSION=tpu_gpu_gate_reproduced"
        for lines, code, passes in (
            ([marker], 0, True),
            ([marker], 7, False),
            ([marker, marker], 0, False),
            (["LIQUID_ADMISSION=cpu_gpu_gate_reproduced"], 0, False),
            ([], 0, False),
        ):
            body = "import sys\nprint('PRIVATE-TEST-TOKEN')\nprint('PRIVATE-TEST-TOKEN', file=sys.stderr)\n"
            body += "\n".join(f"print({line!r})" for line in lines)
            body += f"\nraise SystemExit({code})\n"
            output = io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                if passes:
                    relay([sys.executable, "-c", body], "tpu")
                else:
                    with self.assertRaises(AssertionError):
                        relay([sys.executable, "-c", body], "tpu")
            self.assertNotIn("PRIVATE-TEST-TOKEN", output.getvalue())
            self.assertEqual(marker in output.getvalue(), passes)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            with self.assertRaises(subprocess.TimeoutExpired):
                relay(
                    [sys.executable, "-c", "import time\ntime.sleep(10)"],
                    "tpu",
                    timeout=0.05,
                )
        self.assertEqual(output.getvalue(), "")

    def test_remote_training_relay_reports_failure_exit_and_stderr(self):
        rc, calls = self.run_case("v5e1-train", case="relay-failure", allow="true")
        self.assertEqual(rc, 7)
        self.assertIn("stop test-endpoint", calls)
        for marker in (
            "TINY_LFM3_STAGE=setup",
            "TINY_LFM3_STAGE=imports",
            "TINY_LFM3_ERROR=NotImplementedError",
            "TINY_LFM3_ERROR_CATEGORY=unsupported_operation",
            "TINY_LFM3_LINE=123",
            "TINY_LFM3_CHILD_EXIT=7",
        ):
            self.assertIn(marker, self.last_output)
        self.assertNotIn("TPU_PROBE_STAGE=training_passed", self.last_output)

    def test_remote_training_relay_identifies_safetensors_device_rejection(self):
        rc, calls = self.run_case("v5e1-train", case="relay-safetensor", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertIn("stop test-endpoint", calls)
        self.assertIn("TINY_LFM3_ERROR=SafetensorError", self.last_output)
        self.assertIn(
            "TINY_LFM3_ERROR_CATEGORY=adapter_device_unsupported", self.last_output
        )
        self.assertNotIn("device tpu:0 is invalid", self.last_output)

    def test_remote_training_relay_reports_launch_and_signal_failures(self):
        for case, marker in (
            ("relay-launch", "TINY_LFM3_CHILD=launch_failed"),
            ("relay-signal", "TINY_LFM3_CHILD_EXIT=-15"),
        ):
            with self.subTest(case=case):
                rc, calls = self.run_case("v5e1-train", case=case, allow="true")
                self.assertNotEqual(rc, 0)
                self.assertIn("stop test-endpoint", calls)
                self.assertIn(marker, self.last_output)
                self.assertNotIn("TPU_PROBE_STAGE=training_passed", self.last_output)

    def test_remote_training_relay_rejects_invalid_or_duplicate_receipts(self):
        for case in ("relay-invalid", "relay-duplicate"):
            with self.subTest(case=case):
                rc, calls = self.run_case("v5e1-train", case=case, allow="true")
                self.assertNotEqual(rc, 0)
                self.assertIn("stop test-endpoint", calls)
                self.assertIn("TINY_LFM3_CHILD=receipt_invalid", self.last_output)
                self.assertNotIn("TINY_LFM3_RECEIPT ", self.last_output)
                self.assertNotIn("TPU_PROBE_STAGE=training_passed", self.last_output)

    def test_remote_training_rejects_missing_restore_evidence(self):
        for case in (
            "relay-optimizer-unrestored",
            "relay-scheduler-unrestored",
            "relay-device_rng-unrestored",
            "relay-adapter-unrestored",
        ):
            with self.subTest(case=case):
                rc, calls = self.run_case("v5e1-train", case=case, allow="true")
                self.assertNotEqual(rc, 0)
                self.assertIn("stop test-endpoint", calls)
                self.assertIn("TINY_LFM3_CHILD=receipt_invalid", self.last_output)
                self.assertNotIn("TINY_LFM3_RECEIPT ", self.last_output)
                self.assertNotIn("TPU_PROBE_STAGE=training_passed", self.last_output)

    def test_partial_training_failure_preserves_comparison_and_rng_proof(self):
        for boundary in ("relay", "training"):
            with self.subTest(boundary=boundary):
                rc, calls = self.run_case(
                    "v5e1-train", case=boundary + "-partial", allow="true"
                )
                self.assertEqual(rc, 7)
                self.assertIn("stop test-endpoint", calls)
                records = self.comparison_records()
                self.assertEqual([x["phase"] for x in records], ["lora"])
                self.assertEqual(records[0]["max_parameter_delta"], 0.25)
                self.assertIs(records[0]["batch_parity"], False)
                self.assertIn(
                    "TINY_LFM3_RNG=tpu_serialized_replay_passed", self.last_output
                )
                self.assertNotIn("TINY_LFM3_RECEIPT ", self.last_output)
                self.assertNotIn("TPU_PROBE_STAGE=training_passed", self.last_output)

    def test_training_rejects_all_partial_output_for_invalid_comparison_sets(self):
        for boundary in ("relay", "training"):
            for defect in (
                "malformed",
                "nonfinite",
                "oversized",
                "duplicate-phase",
                "too-many",
                "missing-proof",
                "numeric-rng",
                "numeric-adapter",
                "numeric-batch",
                "full-adapter",
                "negative",
                "oversized-number",
                "boolean-number",
                "unexpected-key",
            ):
                with self.subTest(boundary=boundary, defect=defect):
                    rc, calls = self.run_case(
                        "v5e1-train", case=boundary + "-" + defect, allow="true"
                    )
                    self.assertNotEqual(rc, 0)
                    self.assertIn("stop test-endpoint", calls)
                    self.assertEqual(self.comparison_records(), [])
                    self.assertNotIn("TINY_LFM3_RECEIPT ", self.last_output)
                    self.assertNotIn(
                        "TPU_PROBE_STAGE=training_passed", self.last_output
                    )

    def test_training_success_requires_consistent_complete_proof_and_exit(self):
        for boundary in ("relay", "training"):
            defects = [
                ("no-comparison", 0),
                ("one-comparison", 1),
                ("contradiction-batch", 2),
                ("contradiction-loss", 2),
                ("contradiction-resumed", 2),
                ("contradiction-parameter", 2),
                ("contradiction-loss-delta", 2),
                ("forged-failure", 2),
                ("forged-signal", 2),
            ]
            if boundary == "training":
                defects += [
                    (f"child-exit-{kind}", 2)
                    for kind in ("nonzero", "missing", "duplicate")
                ]
            for defect, expected in defects:
                with self.subTest(boundary=boundary, defect=defect):
                    rc, calls = self.run_case(
                        "v5e1-train", case=boundary + "-" + defect, allow="true"
                    )
                    self.assertNotEqual(rc, 0)
                    self.assertIn("stop test-endpoint", calls)
                    self.assertEqual(len(self.comparison_records()), expected)
                    self.assertNotIn("TINY_LFM3_RECEIPT ", self.last_output)
                    self.assertNotIn(
                        "TPU_PROBE_STAGE=training_passed", self.last_output
                    )

    def test_training_failure_reports_only_safe_diagnostics(self):
        rc, calls = self.run_case("v5e1-train", case="training-error", allow="true")
        self.assertNotEqual(rc, 0)
        self.assertIn("stop test-endpoint", calls)
        for marker in (
            "TINY_LFM3_STAGE=imports",
            "TINY_LFM3_STAGE=lora_fresh_train",
            "TINY_LFM3_ERROR=NotImplementedError",
            "TINY_LFM3_ERROR_CATEGORY=unsupported_operation",
            "TINY_LFM3_LINE=123",
        ):
            self.assertIn(marker, self.last_output)

    def test_control_emits_failure_receipt_without_importing_ml_stack(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, str(ROOT / "tiny-lfm3-control.py"), "invalid", tmp],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("TINY_LFM3_ERROR=AssertionError", result.stdout)
            self.assertRegex(result.stdout, r"(?m)^TINY_LFM3_LINE=[0-9]+$")
            self.assertNotIn("Traceback", result.stdout)
            self.assertNotIn(tmp, result.stdout)

    def test_quota_project_is_mapped_only_to_protected_commands(self):
        workflow = (
            ROOT.parent / ".github/workflows/fork-colab-qualification.yml"
        ).read_text()
        preflight, protected = workflow.split("\n  colab:\n", 1)
        mapping = "GOOGLE_CLOUD_QUOTA_PROJECT: ${{ secrets.COLAB_QUOTA_PROJECT }}"
        self.assertNotIn("COLAB_QUOTA_PROJECT", preflight)
        self.assertIn("environment: colab-tpu", protected)
        main, cleanup = protected.split("name: Always retry cleanup", 1)
        self.assertEqual(main.count(mapping), 1)
        self.assertEqual(cleanup.count(mapping), 1)

    def test_hardware_rerun_refuses_before_credentials(self):
        for mode in (
            "v5e1",
            "v6e1",
            "v5e1-train",
            "v5e1-public",
            "cpu-public-smoke",
            "t4-public-smoke",
            "v5e1-public-smoke",
        ):
            with self.subTest(mode=mode):
                rc, calls = self.run_case(mode, allow="true", attempt="2")
                self.assertNotEqual(rc, 0)
                self.assertEqual(calls, [])

    def test_training_mode_still_requires_spend_opt_in(self):
        rc, calls = self.run_case("v5e1-train")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, [])

    def test_training_mode_uses_one_v5e1_and_accepts_valid_receipt(self):
        rc, calls = self.run_case("v5e1-train", case="training-ok", allow="true")
        self.assertEqual(rc, 0)
        self.assertEqual(
            calls, ["whoami", "usage", "run", "stop test-endpoint", "usage"]
        )
        self.assertIn("TINY_LFM3_RECEIPT ", self.last_output)
        self.assertIn("TPU_PROBE_STAGE=training_passed", self.last_output)
        self.assertEqual(
            [x["phase"] for x in self.comparison_records()], ["lora", "full"]
        )

    def test_training_mode_rejects_smoke_only_and_still_releases(self):
        rc, calls = self.run_case(
            "v5e1-train", case="training-smoke-only", allow="true"
        )
        self.assertNotEqual(rc, 0)
        self.assertIn("stop test-endpoint", calls)

    def test_training_mode_rejects_invalid_receipt_without_printing_it(self):
        rc, calls = self.run_case(
            "v5e1-train", case="training-bad-receipt", allow="true"
        )
        self.assertNotEqual(rc, 0)
        self.assertIn("stop test-endpoint", calls)
        self.assertNotIn("TINY_LFM3_RECEIPT ", self.last_output)

    def test_release_one_stops_only_verified_endpoint_without_allocating(self):
        rc, calls = self.run_case("release-one", case="release-ok")
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage", "unassign test-endpoint"])
        self.assertIn("Single Colab runtime release verified.", self.last_output)
        self.assertIn("Active Colab runtimes after release=0", self.last_output)

    def test_release_one_never_stops_multiple_or_changed_inventory(self):
        for case in ("release-multiple", "release-changed"):
            with self.subTest(case=case):
                rc, calls = self.run_case("release-one", case=case)
                self.assertNotEqual(rc, 0)
                self.assertEqual(calls, ["whoami", "usage"])

    def test_release_one_empty_inventory_does_not_stop_anything(self):
        rc, calls = self.run_case("release-one", case="release-empty")
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["whoami", "usage"])
        self.assertIn("No active runtime; nothing terminated.", self.last_output)
        self.assertNotIn("Single Colab runtime release verified.", self.last_output)

    def test_release_one_failure_or_missing_verification_never_retries(self):
        for case in ("release-failed", "release-list-failed"):
            with self.subTest(case=case):
                rc, calls = self.run_case("release-one", case=case)
                self.assertNotEqual(rc, 0)
                self.assertEqual(calls, ["whoami", "usage", "unassign test-endpoint"])
                self.assertNotIn(
                    "Single Colab runtime release verified.", self.last_output
                )

    def test_release_one_rerun_cannot_stop_any_runtime(self):
        rc, calls = self.run_case("release-one", case="release-ok", attempt="2")
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, [])

    def test_native_probe_and_exact_endpoint_cleanup(self):
        rc, calls = self.run_case("v6e1", allow="true")
        self.assertEqual(rc, 0)
        self.assertEqual(
            calls, ["whoami", "usage", "run", "stop test-endpoint", "usage"]
        )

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
