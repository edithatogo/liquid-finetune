"""Credential-free lifecycle contract tests; fake only Google's HTTP boundary."""

import contextlib
import io
from pathlib import Path
import runpy
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
