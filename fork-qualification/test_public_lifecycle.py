"""Credential-free lifecycle contract tests; fake only Google's HTTP boundary."""

import contextlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch
import uuid

api = runpy.run_path(str(Path(__file__).with_name("public-v5e1-lifecycle.py")))
SPEC = {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"}
NAME = "runtimes/r-lft-123-1"
OP = "operations/test-op"
PRIVATE = "PRIVATE-TEST-TOKEN"


class Response:
    def __init__(self, status, body=None):
        self.status_code = status
        self.body = body

    def json(self):
        return self.body

    @property
    def text(self):
        return json.dumps(self.body)


class Server:
    def __init__(self, case="ok", spec=SPEC):
        self.case = case
        self.spec = spec
        self.calls = []
        self.runtime = False
        self.created = False
        self.polls = 0

    def request(self, method, url, *, timeout, allow_redirects, **kwargs):
        assert url.startswith(api["BASE"]) and not allow_redirects and 0 < timeout <= 60
        path = url.removeprefix(api["BASE"])
        self.calls.append((method, path))
        if path == "/v1beta/runtimespecs":
            return Response(
                200,
                {
                    "runtimeSpecs": [
                        {"key": self.spec, "eligible": self.case != "ineligible"}
                    ]
                },
            )
        if path == "/v1beta/runtimes" and method == "GET":
            if self.case == "bad-list":
                return Response(200, {"runtimes": PRIVATE})
            return Response(
                200,
                {
                    "runtimes": [{"name": "runtimes/unrelated"}]
                    if self.case == "active"
                    else [{"name": NAME, "runtimeSpec": self.spec}]
                    if self.runtime
                    else []
                },
            )
        if path == "/v1beta/" + NAME and method == "GET":
            if self.case == "preexisting" or self.runtime:
                spec = (
                    dict(self.spec, accelerator="V6E1")
                    if self.case == "wrong-get"
                    else self.spec
                )
                return Response(
                    200,
                    {
                        "name": NAME,
                        "runtimeSpec": spec,
                        "connectionInfo": {"token": PRIVATE},
                    },
                )
            return Response(404, {"error": {"message": PRIVATE}})
        if method == "POST" and path == "/v1beta/runtimes":
            assert kwargs["params"]["runtimeId"] == NAME.split("/")[1]
            assert uuid.UUID(kwargs["params"]["requestId"]).version == 4
            assert kwargs["json"] == {"runtimeSpec": self.spec}
            assert not self.created
            self.created = True
            if self.case == "timeout":
                raise TimeoutError(PRIVATE)
            if self.case == "http403":
                return Response(
                    403,
                    {
                        "error": {
                            "details": [
                                {
                                    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                                    "domain": "googleapis.com",
                                    "reason": "SERVICE_DISABLED",
                                    "metadata": {"secret": PRIVATE},
                                }
                            ]
                        }
                    },
                )
            if self.case == "collision":
                self.runtime = True
                return Response(
                    200,
                    {
                        "name": OP,
                        "done": True,
                        "error": {"code": 6, "message": PRIVATE},
                    },
                )
            if self.case == "refused":
                return Response(
                    200,
                    {
                        "name": OP,
                        "done": True,
                        "error": {"code": 9, "message": PRIVATE},
                    },
                )
            if self.case == "invalid-op":
                return Response(200, {"name": "operations/../" + PRIVATE})
            return Response(200, {"name": OP})
        if method == "GET" and path == "/v1/" + OP:
            self.polls += 1
            if self.case == "pending":
                return Response(200, {"name": OP})
            if self.case == "wrong-response":
                return Response(
                    200,
                    {
                        "name": OP,
                        "done": True,
                        "response": {
                            "name": "runtimes/unrelated",
                            "runtimeSpec": self.spec,
                        },
                    },
                )
            self.runtime = True
            return Response(
                200,
                {
                    "name": OP,
                    "done": True,
                    "response": {"name": NAME, "runtimeSpec": self.spec},
                },
            )
        if method == "DELETE" and path == "/v1beta/" + NAME:
            assert kwargs["params"] == {"allowMissing": "true"}
            if self.case == "delete-failed":
                return Response(503, {"error": {"message": PRIVATE}})
            if self.case != "release-not-verified":
                self.runtime = False
            return Response(200, {})
        raise AssertionError("Unexpected request")


class LifecycleTests(unittest.TestCase):
    def exercise(self, case, *, expect_probe, expect_cleanup, expect_delete):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            server = Server(case)
            journal = Path(tmp) / "journal.json"
            probe = api["probe"](server, journal, "123", "1", polls=2, delay=0)
            self.assertEqual(probe, expect_probe)
            cleanup = (
                api["cleanup"](server, journal, "123", "1", polls=1, delay=0)
                if journal.exists()
                else None
            )
            self.assertEqual(cleanup, expect_cleanup)
            posts = [c for c in server.calls if c[0] == "POST"]
            deletes = [c for c in server.calls if c[0] == "DELETE"]
            self.assertLessEqual(len(posts), 1)
            self.assertEqual(len(deletes), expect_delete)
            self.assertNotIn(PRIVATE, out.getvalue())
            self.assertNotIn(NAME, out.getvalue())
            self.assertNotIn(OP, out.getvalue())
            return out.getvalue()

    def test_exact_create_poll_get_delete_and_verify(self):
        out = self.exercise(
            "ok", expect_probe=True, expect_cleanup=True, expect_delete=1
        )
        self.assertIn("PUBLIC_LIFECYCLE=runtime_verified", out)
        self.assertIn("PUBLIC_LIFECYCLE=public_release_verified", out)

    def test_preconditions_never_create(self):
        for case in ("active", "bad-list", "ineligible", "preexisting"):
            with self.subTest(case=case):
                out = self.exercise(
                    case, expect_probe=False, expect_cleanup=None, expect_delete=0
                )
                self.assertNotIn("PUBLIC_LIFECYCLE=create_requested", out)

    def test_terminal_refusal_never_claims_release(self):
        for case in ("refused", "http403"):
            with self.subTest(case=case):
                out = self.exercise(
                    case, expect_probe=False, expect_cleanup=True, expect_delete=0
                )
                self.assertNotIn("PUBLIC_LIFECYCLE=public_release_verified", out)

    def test_refusal_structured_reason_is_bounded_and_private(self):
        def detail(domain, reason):
            return {
                "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                "domain": domain,
                "reason": reason,
                "metadata": {"private": PRIVATE},
            }

        cases = (
            (
                [detail("colaboratory.googleapis.com", "QUOTA_EXCEEDED")],
                "colab",
                "recognized",
                "QUOTA_EXCEEDED",
                "quota",
            ),
            (
                [detail("colaboratory.googleapis.com", "NO_ACCELERATOR_CAPACITY")],
                "colab",
                "unrecognized",
                "unknown",
                "capacity",
            ),
            (
                [detail("colaboratory.googleapis.com", "TOO_MANY_ACTIVE_RUNTIMES")],
                "colab",
                "unrecognized",
                "unknown",
                "runtime_limit",
            ),
            (
                [detail("colaboratory.googleapis.com", "PRIVATE_TEST_TOKEN")],
                "colab",
                "unrecognized",
                "unknown",
                "unknown",
            ),
            (
                [detail("googleapis.com", "SERVICE_DISABLED")],
                "googleapis",
                "recognized",
                "SERVICE_DISABLED",
                "unknown",
            ),
            (
                [detail("untrusted.example", "QUOTA_EXCEEDED")],
                "other",
                "unrecognized",
                "unknown",
                "unknown",
            ),
            (
                [detail("colaboratory.googleapis.com", "CAPACITY QUOTA")],
                "colab",
                "malformed",
                "unknown",
                "unknown",
            ),
            (
                [detail("colaboratory.googleapis.com", "CAPACITY_QUOTA")],
                "colab",
                "unrecognized",
                "unknown",
                "ambiguous",
            ),
            (
                [
                    detail("colaboratory.googleapis.com", "QUOTA_EXCEEDED"),
                    detail("googleapis.com", "SERVICE_DISABLED"),
                ],
                "unknown",
                "ambiguous",
                "unknown",
                "unknown",
            ),
            (
                [detail("colaboratory.googleapis.com", "NO_RUNTIMES")],
                "colab",
                "recognized",
                "NO_RUNTIMES",
                "unknown",
            ),
            (
                [detail("googleapis.com", "NO_RUNTIMES")],
                "googleapis",
                "unrecognized",
                "unknown",
                "unknown",
            ),
            ([], "unknown", "missing", "unknown", "unknown"),
            (PRIVATE, "unknown", "malformed", "unknown", "unknown"),
        )
        for details, domain, status, reason, hint in cases:
            with (
                self.subTest(status=status, domain=domain, hint=hint),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                api["error_reason"]({"code": 9, "message": PRIVATE, "details": details})
                self.assertEqual(
                    set(out.getvalue().splitlines()),
                    {
                        f"PUBLIC_LIFECYCLE_ERROR_DOMAIN={domain}",
                        f"PUBLIC_LIFECYCLE_ERROR_INFO={status}",
                        f"PUBLIC_LIFECYCLE_REASON={reason}",
                        f"PUBLIC_LIFECYCLE_REASON_HINT={hint}",
                    },
                )
                self.assertNotIn(PRIVATE, out.getvalue())
                self.assertNotIn("PRIVATE_TEST_TOKEN", out.getvalue())

    def test_public_reason_relay_does_not_drop_safe_markers_or_publish_unknown_codes(
        self,
    ):
        import subprocess

        shell = Path(__file__).with_name("colab-ci.sh").read_text()
        relay = next(
            line
            for line in shell.splitlines()
            if line.strip().startswith("grep -Ex 'PUBLIC_LIFECYCLE=")
        )
        pattern = relay.split("'")[1]
        safe = [
            "PUBLIC_LIFECYCLE_RPC=9",
            "PUBLIC_LIFECYCLE_ERROR_DOMAIN=colab",
            "PUBLIC_LIFECYCLE_ERROR_INFO=unrecognized",
            "PUBLIC_LIFECYCLE_REASON=unknown",
            "PUBLIC_LIFECYCLE_REASON=NO_RUNTIMES",
            "PUBLIC_LIFECYCLE_REASON_HINT=capacity",
            "PUBLIC_LIFECYCLE=a100_eligible",
            "PUBLIC_LIFECYCLE=a100_smoke_passed",
            "PUBLIC_LIFECYCLE=l4_eligible",
            "PUBLIC_LIFECYCLE=l4_smoke_passed",
            "PUBLIC_LIFECYCLE=v6e1_eligible",
            "PUBLIC_LIFECYCLE=v6e1_smoke_passed",
        ]
        unsafe = [
            "PUBLIC_LIFECYCLE_REASON=PRIVATE_TEST_TOKEN",
            "PUBLIC_LIFECYCLE_ERROR_DOMAIN=PRIVATE_TEST_TOKEN",
            "PUBLIC_LIFECYCLE_REASON_HINT=capacity " + PRIVATE,
            PRIVATE,
        ]
        result = subprocess.run(
            ["grep", "-Ex", pattern],
            input="\n".join(safe + unsafe) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(result.stdout.splitlines(), safe)

    def test_ambiguous_or_conflicting_identity_never_deletes(self):
        for case in (
            "timeout",
            "pending",
            "collision",
            "wrong-response",
            "wrong-get",
            "invalid-op",
        ):
            with self.subTest(case=case):
                out = self.exercise(
                    case, expect_probe=False, expect_cleanup=False, expect_delete=0
                )
                self.assertNotIn("PUBLIC_LIFECYCLE=public_release_verified", out)

    def test_failed_delete_or_server_verification_fails_closed(self):
        for case in ("delete-failed", "release-not-verified"):
            with self.subTest(case=case):
                self.exercise(
                    case, expect_probe=True, expect_cleanup=False, expect_delete=1
                )

    def test_serial_target_contract_and_cleanup_after_workload(self):
        for target, spec in (
            (
                "cpu",
                {
                    "variant": "VARIANT_CPU",
                    "accelerator": "NONE",
                    "shape": "SHAPE_STANDARD",
                },
            ),
            (
                "t4",
                {
                    "variant": "VARIANT_GPU",
                    "accelerator": "T4",
                    "shape": "SHAPE_STANDARD",
                },
            ),
            (
                "a100",
                {
                    "variant": "VARIANT_GPU",
                    "accelerator": "A100",
                    "shape": "SHAPE_STANDARD",
                },
            ),
            (
                "l4",
                {
                    "variant": "VARIANT_GPU",
                    "accelerator": "L4",
                    "shape": "SHAPE_STANDARD",
                },
            ),
            (
                "g4",
                {
                    "variant": "VARIANT_GPU",
                    "accelerator": "G4",
                    "shape": "SHAPE_STANDARD",
                },
            ),
            ("v5e1", SPEC),
            ("v6e1", dict(SPEC, accelerator="V6E1")),
        ):
            with (
                self.subTest(target=target),
                tempfile.TemporaryDirectory() as tmp,
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(api["MODES"][target + "-public-smoke"], (target, True))
                server = Server(spec=spec)
                journal = Path(tmp) / "journal.json"
                observed = []

                def workload(runtime, selected):
                    self.assertEqual(runtime["name"], NAME)
                    self.assertEqual(selected, target)
                    observed.append(selected)
                    return False  # failed remote workload must still allow release

                self.assertFalse(
                    api["probe"](
                        server,
                        journal,
                        "123",
                        "1",
                        target=target,
                        workload=workload,
                        polls=2,
                        delay=0,
                    )
                )
                self.assertEqual(observed, [target])
                self.assertTrue(
                    api["cleanup"](server, journal, "123", "1", polls=1, delay=0)
                )
                self.assertEqual(sum(method == "POST" for method, _ in server.calls), 1)
                self.assertEqual(
                    sum(method == "DELETE" for method, _ in server.calls), 1
                )
                self.assertNotIn(PRIVATE, out.getvalue())

    def test_workload_checks_host_and_exact_receipt_without_raw_output(self):
        class Kernel:
            def __init__(self, url, token):
                self.url, self.token = url, token
                created.append(self)

            def execute_code(self, code, **kwargs):
                self.code = code
                self.kwargs = kwargs
                return outputs

            def stop(self, shutdown_kernel=False):
                self.closed = shutdown_kernel

        runtime = {
            "name": NAME,
            "runtimeSpec": {
                "variant": "VARIANT_CPU",
                "accelerator": "NONE",
                "shape": "SHAPE_STANDARD",
            },
            "connectionInfo": {"url": "https://vm-test.colab.dev/", "token": PRIVATE},
        }
        created = []
        outputs = [
            {
                "output_type": "stream",
                "name": "stdout",
                "text": "COLAB_DEVICE_SMOKE_OK\n" + PRIVATE,
            }
        ]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(api["run_workload"](runtime, "cpu", "", factory=Kernel))
            self.assertTrue(created[0].closed)
            self.assertIn("device='cpu'", created[0].code)
            self.assertNotIn(PRIVATE, created[0].code)
            self.assertNotIn(PRIVATE, out.getvalue())
        for target in ("t4", "a100", "l4", "g4"):
            with self.subTest(target=target), contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(
                    api["run_workload"](runtime, target, "", factory=Kernel)
                )
                self.assertIn("device='cuda'", created[-1].code)
                self.assertIn(
                    "RTX PRO 6000" if target == "g4" else target.upper(),
                    created[-1].code,
                )
                self.assertIn("torch.cuda.get_device_name(0)", created[-1].code)
                self.assertTrue(created[-1].closed)
        for bad in (
            "http://vm-test.colab.dev/",
            "https://vm-test.colab.dev.evil.example/",
            "https://user@vm-test.colab.dev/",
            "https://vm-test.colab.dev/?token=bad",
        ):
            with self.subTest(url=bad), contextlib.redirect_stdout(io.StringIO()):
                runtime["connectionInfo"]["url"] = bad
                self.assertFalse(
                    api["run_workload"](runtime, "cpu", "", factory=Kernel)
                )
        self.assertEqual(len(created), 5)
        runtime["connectionInfo"]["url"] = "https://vm-test.colab.dev/"
        outputs.append({"output_type": "error", "evalue": PRIVATE})
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertFalse(api["run_workload"](runtime, "cpu", "", factory=Kernel))
            self.assertTrue(created[-1].closed)
            self.assertNotIn(PRIVATE, out.getvalue())

    def test_native_public_smoke_reuses_exact_probe_and_selected_device(self):
        class Kernel:
            def __init__(self, url, token):
                created.append(self)

            def execute_code(self, code, **kwargs):
                self.code = code
                self.kwargs = kwargs
                return [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": "TPU_PROBE_OK\n" + PRIVATE,
                    }
                ]

            def stop(self, shutdown_kernel=False):
                self.closed = shutdown_kernel

        created = []
        sha = "a" * 64
        native = Path(__file__).with_name("colab-native-probe.py").read_text()
        for target in ("v5e1", "v6e1"):
            runtime = {
                "name": NAME,
                "runtimeSpec": dict(SPEC, accelerator=target.upper()),
                "connectionInfo": {
                    "url": "https://vm-test.colab.dev/",
                    "token": PRIVATE,
                },
            }
            with (
                self.subTest(target=target),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                self.assertFalse(
                    api["run_workload"](runtime, target, "bad", factory=Kernel)
                )
                self.assertTrue(
                    api["run_workload"](runtime, target, sha, factory=Kernel)
                )
                expected = (
                    "import sys\nsys.argv = "
                    + repr(["colab-native-probe.py", target, sha])
                    + "\n"
                    + native
                )
                self.assertEqual(created[-1].code, expected)
                self.assertTrue(created[-1].closed)
                self.assertEqual(created[-1].kwargs["timeout"], 180)
                self.assertIn(f"PUBLIC_LIFECYCLE={target}_smoke_passed", out.getvalue())
                self.assertNotIn(PRIVATE, out.getvalue())
        self.assertEqual(len(created), 2)

    def test_duplicate_attempt_and_existing_journal_never_create(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            server = Server()
            journal = Path(tmp) / "journal.json"
            self.assertFalse(
                api["probe"](server, journal, "123", "2", polls=1, delay=0)
            )
            self.assertEqual(server.calls, [])
            journal.write_text("{}")
            self.assertFalse(
                api["probe"](server, journal, "123", "1", polls=1, delay=0)
            )
            self.assertEqual(server.calls, [])


class ResourceIntegrationTests(unittest.TestCase):
    @staticmethod
    def measured(gpu=None):
        return {
            "schema_version": 1,
            "cpu_count": 16,
            "cpu_affinity_count": 8,
            "cpu_quota_cores": 4.0,
            "cpu_effective_cores": 4.0,
            "memory_total_bytes": 64 << 30,
            "memory_cgroup_limit_bytes": 32 << 30,
            "memory_effective_limit_bytes": 32 << 30,
            "disk_total_bytes": 100 << 30,
            "disk_free_bytes": 80 << 30,
            "gpu_probe": "available" if gpu else "unavailable",
            "gpus": [{"model": gpu, "memory_total_bytes": 80 << 30}] if gpu else [],
        }

    @staticmethod
    def runtime():
        return {
            "name": NAME,
            "connectionInfo": {"url": "https://vm-test.colab.dev/", "token": PRIVATE},
        }

    def test_explicit_high_memory_specs_never_match_standard_shape(self):
        for target, accelerator, variant in (
            ("cpu-highmem", "NONE", "VARIANT_CPU"),
            ("t4-highmem", "T4", "VARIANT_GPU"),
            ("a100-highmem", "A100", "VARIANT_GPU"),
        ):
            with self.subTest(target=target):
                high = {
                    "variant": variant,
                    "accelerator": accelerator,
                    "shape": "SHAPE_HIGHMEM",
                }
                self.assertTrue(api["spec_matches"](high, target))
                self.assertFalse(
                    api["spec_matches"](dict(high, shape="SHAPE_STANDARD"), target)
                )
                self.assertFalse(
                    api["spec_matches"](high, target.removesuffix("-highmem"))
                )
                self.assertEqual(api["RESOURCE_MODES"][target + "-resources"], target)
        self.assertTrue(
            api["spec_matches"](
                {
                    "variant": "VARIANT_GPU",
                    "accelerator": "H100",
                    "shape": "SHAPE_STANDARD",
                },
                "h100",
            )
        )

    def test_budget_requires_idle_account_and_five_units_before_creation(self):
        good = {
            "current_balance": 10.0,
            "consumption_rate_hourly": 0.0,
            "assignments_count": 0,
        }
        observed = api["resource_budget"](good, before=True)
        self.assertIsNone(observed["observed_account_cu_per_hour"])
        self.assertIsNone(observed["estimated_cu_at_observed_rate"])
        self.assertEqual(observed["rate_observation"], "pending")
        for change in (
            {"current_balance": 4.99},
            {"consumption_rate_hourly": 0.01},
            {"assignments_count": 1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                api["resource_budget"](dict(good, **change), before=True)

    def test_observed_rate_budget_includes_two_cleanup_windows(self):
        usage = {
            "current_balance": 10.0,
            "consumption_rate_hourly": 20.0,
            "assignments_count": 1,
        }
        observed = api["resource_budget"](usage, before=False)
        self.assertAlmostEqual(
            observed["estimated_cu_at_observed_rate"], 20 * 840 / 3600
        )
        self.assertEqual(observed["rate_observation"], "observed")
        for change in (
            {"consumption_rate_hourly": 22.0},
            {"assignments_count": 2},
            {"current_balance": 4.99},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                api["resource_budget"](dict(usage, **change), before=False)

    def test_r_budget_covers_complete_job_and_refuses_excess_rate(self):
        usage = {
            "current_balance": 10.0,
            "consumption_rate_hourly": 0.26,
            "assignments_count": 1,
        }
        observed = api["resource_budget"](usage, before=False, native_r=True)
        self.assertAlmostEqual(observed["estimated_cu_at_observed_rate"], 0.13)
        with self.assertRaises(ValueError):
            api["resource_budget"](
                dict(usage, consumption_rate_hourly=10.01), before=False, native_r=True
            )

    def test_r_payload_reuses_measured_cpu_and_retains_failed_receipt(self):
        original_run_path = api["runpy"].run_path

        def helper(path):
            if str(path).endswith("colab-r-qualification.py"):
                return {
                    "remote_code": lambda: "fixed_synthetic_r_payload()",
                    "parse_outputs": lambda outputs: {"status": outcome},
                }
            return original_run_path(path)

        class Kernel:
            def __init__(self, url, token):
                self.calls = []
                created.append(self)

            def execute_code(self, code, **kwargs):
                self.calls.append((code, kwargs))
                return [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": "COLAB_RESOURCE_JSON=" + json.dumps(measured) + "\n",
                    }
                ]

            def stop(self, shutdown_kernel=False):
                self.closed = shutdown_kernel

        for outcome in ("passed", "failed"):
            with (
                self.subTest(outcome=outcome),
                contextlib.redirect_stdout(io.StringIO()) as out,
                patch.object(api["runpy"], "run_path", side_effect=helper),
            ):
                measured, created = self.measured(), []
                report = api["resource_report"]("cpu-highmem")
                passed = api["run_resources"](
                    self.runtime(), "cpu-highmem", report, factory=Kernel, native_r=True
                )
                self.assertEqual(passed, outcome == "passed")
                self.assertTrue(report["measurement_passed"])
                self.assertEqual(report["r_qualification"], {"status": outcome})
                self.assertEqual(len(created), 1)
                self.assertEqual(len(created[0].calls), 2)
                self.assertEqual(
                    created[0].calls[1],
                    (
                        "fixed_synthetic_r_payload()",
                        {"allow_stdin": False, "timeout": 780},
                    ),
                )
                self.assertTrue(created[0].closed)
                self.assertFalse(report["scientific_execution_qualified"])
                self.assertNotIn(PRIVATE, out.getvalue())

    def test_r_request_refuses_other_profiles_before_allocation(self):
        server = Server()
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            api["resource_request"](
                server,
                Path(tmp) / "journal",
                "123",
                "1",
                "g4",
                Path(tmp) / "report",
                native_r=True,
            )
        self.assertEqual(server.calls, [])

    def test_usage_reads_cli_endpoint_headers_authuser_and_bounded_xssi_json(self):
        class UsageSession:
            def __init__(self, text):
                self.text = text
                self.calls = []

            def get(self, url, **kwargs):
                self.calls.append((url, kwargs))
                return type(
                    "UsageResponse", (), {"status_code": 200, "text": self.text}
                )()

        body = json.dumps(
            {
                "currentBalance": 1234.5,
                "consumptionRateHourly": 0,
                "assignmentsCount": 0,
                "token": PRIVATE,
            }
        )
        for prefix in ("", ")]}'\n"):
            with (
                self.subTest(prefix=prefix),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                session = UsageSession(prefix + body)
                observed = api["read_usage"](session)
                self.assertEqual(
                    observed,
                    {
                        "current_balance": 1234.5,
                        "consumption_rate_hourly": 0.0,
                        "assignments_count": 0,
                    },
                )
                url, kwargs = session.calls[0]
                self.assertEqual(
                    url, "https://colab.research.google.com/tun/m/ccu-info"
                )
                self.assertEqual(kwargs["params"], {"authuser": "0"})
                self.assertEqual(kwargs["headers"]["Accept"], "application/json")
                self.assertEqual(kwargs["headers"]["X-Colab-Client-Agent"], "colab-cli")
                self.assertFalse(kwargs["allow_redirects"])
                self.assertLessEqual(kwargs["timeout"], 20)
                self.assertNotIn(PRIVATE, out.getvalue())
        oversized = json.dumps(
            {
                "currentBalance": 10,
                "consumptionRateHourly": 0,
                "assignmentsCount": 0,
                "ignored": "x" * 262145,
            }
        )
        for invalid in (
            oversized,
            "not-json",
            json.dumps({"currentBalance": 10, "assignmentsCount": 0}),
            json.dumps(
                {
                    "currentBalance": 10,
                    "consumptionRateHourly": float("nan"),
                    "assignmentsCount": 0,
                }
            ),
        ):
            with self.subTest(invalid=invalid[:50]), self.assertRaises(ValueError):
                api["read_usage"](UsageSession(invalid))

    def test_resource_measurement_requires_exact_gpu_and_one_minute_payload(self):
        class Kernel:
            def __init__(self, url, token):
                self.url, self.token = url, token
                created.append(self)

            def execute_code(self, code, **kwargs):
                self.code, self.kwargs = code, kwargs
                return [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": "COLAB_RESOURCE_JSON="
                        + json.dumps(measured)
                        + "\n"
                        + PRIVATE,
                    }
                ]

            def stop(self, shutdown_kernel=False):
                self.closed = shutdown_kernel

        cases = (
            ("cpu-highmem", None, True),
            ("cpu-highmem", "G4", False),
            ("g4", "G4", True),
            ("g4", "A100", False),
            ("h100", "H100", True),
            ("h100", "UNKNOWN", False),
            ("t4-highmem", "T4", True),
            ("a100-highmem", None, False),
        )
        for target, gpu, expected in cases:
            with (
                self.subTest(target=target, gpu=gpu),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                measured, created = self.measured(gpu), []
                report = api["resource_report"](target)
                self.assertEqual(
                    api["run_resources"](
                        self.runtime(), target, report, factory=Kernel
                    ),
                    expected,
                )
                self.assertEqual(
                    created[0].kwargs, {"allow_stdin": False, "timeout": 60}
                )
                self.assertTrue(created[0].closed)
                self.assertNotIn("import torch", created[0].code)
                self.assertNotIn(PRIVATE, created[0].code)
                self.assertNotIn(PRIVATE, out.getvalue())
                self.assertEqual(report["measurement_passed"], expected)
                self.assertNotIn(PRIVATE, json.dumps(report))

    def test_resource_budget_refusal_never_allocates_and_bad_metrics_still_release(
        self,
    ):
        class ResourceServer(Server):
            def __init__(self, before, after):
                super().__init__(
                    spec={
                        "variant": "VARIANT_CPU",
                        "accelerator": "NONE",
                        "shape": "SHAPE_HIGHMEM",
                    }
                )
                self.usage = iter((before, after))

            def get(self, url, **kwargs):
                assert url == "https://colab.research.google.com/tun/m/ccu-info"
                return Response(200, next(self.usage))

            def request(self, method, url, **kwargs):
                response = super().request(method, url, **kwargs)
                if (
                    method == "GET"
                    and url.endswith(NAME)
                    and response.status_code == 200
                ):
                    response.body["connectionInfo"]["url"] = (
                        "https://vm-test.colab.dev/"
                    )
                return response

        class InvalidMetricsKernel:
            def __init__(self, url, token):
                pass

            def execute_code(self, code, **kwargs):
                return [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": 'COLAB_RESOURCE_JSON={"token":"' + PRIVATE + '"}\n',
                    }
                ]

            def stop(self, shutdown_kernel=False):
                pass

        before = {
            "currentBalance": 1234.5,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
        }
        after = {
            "currentBalance": 1234.4,
            "consumptionRateHourly": 1,
            "assignmentsCount": 1,
        }
        original = api["run_resources"]

        def invalid_metrics(runtime, target, report):
            return original(runtime, target, report, factory=InvalidMetricsKernel)

        cases = (
            (dict(before, currentBalance=4.99), after, 0),
            (dict(before, assignmentsCount=1), after, 0),
            (dict(before, consumptionRateHourly=1), after, 0),
            ({"currentBalance": 10, "assignmentsCount": 0}, after, 0),
            (before, dict(after, consumptionRateHourly=22), 1),
            (before, after, 1),
        )
        for first, last, creates in cases:
            with (
                self.subTest(first=first, last=last),
                tempfile.TemporaryDirectory() as tmp,
                contextlib.redirect_stdout(io.StringIO()) as out,
                patch.object(api["time"], "sleep"),
                patch.dict(
                    api["resource_request"].__globals__,
                    {"run_resources": invalid_metrics},
                ),
            ):
                server = ResourceServer(first, last)
                journal, receipt = (
                    Path(tmp) / "journal.json",
                    Path(tmp) / "receipt.json",
                )
                self.assertFalse(
                    api["resource_request"](
                        server, journal, "123", "1", "cpu-highmem", receipt
                    )
                )
                if journal.exists():
                    self.assertTrue(
                        api["cleanup"](server, journal, "123", "1", polls=1, delay=0)
                    )
                self.assertEqual(
                    sum(method == "POST" for method, _ in server.calls), creates
                )
                self.assertEqual(
                    sum(method == "DELETE" for method, _ in server.calls), creates
                )
                saved = receipt.read_text()
                self.assertFalse(json.loads(saved)["measurement_passed"])
                self.assertNotIn("1234", saved)
                self.assertNotIn(PRIVATE, saved)
                self.assertNotIn(PRIVATE, out.getvalue())
                self.assertNotIn(NAME, saved)

    def test_cleanup_receipt_uses_final_ownership_after_pending_allocation(self):
        for case, expected_owned, deletes, kind in (
            ("ok", True, 1, "resource_measurement"),
            ("refused", False, 0, "resource_measurement"),
            ("ok", True, 1, "r_qualification"),
            ("refused", False, 0, "r_qualification"),
        ):
            with (
                self.subTest(case=case),
                tempfile.TemporaryDirectory() as tmp,
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                server = Server(case)
                journal = Path(tmp) / "journal.json"
                receipt = Path(tmp) / "receipt.json"
                api["save"](receipt, dict(api["resource_report"]("v5e1"), kind=kind))
                # Exhaust the probe's polling window before the operation has
                # resolved. Cleanup must discover the final owned state itself.
                self.assertFalse(
                    api["probe"](server, journal, "123", "1", polls=0, delay=0)
                )
                self.assertEqual(
                    json.loads(journal.read_text())["phase"],
                    "pending" if expected_owned else "refused",
                )
                released = api["cleanup"](server, journal, "123", "1", polls=1, delay=0)
                self.assertTrue(released)
                api["record_resource_cleanup"](journal, receipt, released)
                saved = json.loads(receipt.read_text())
                self.assertTrue(saved["public_cleanup_verified"])
                self.assertEqual(
                    saved["owned_runtime_release_verified"], expected_owned
                )
                # Only the shell's separate legacy-inventory verification may
                # promote the overall release result.
                self.assertFalse(saved["release_verified"])
                self.assertEqual(sum(method == "POST" for method, _ in server.calls), 1)
                self.assertEqual(
                    sum(method == "DELETE" for method, _ in server.calls), deletes
                )
                self.assertNotIn(PRIVATE, receipt.read_text())
                self.assertNotIn(NAME, receipt.read_text())
                self.assertNotIn(PRIVATE, out.getvalue())


if __name__ == "__main__":
    unittest.main()
