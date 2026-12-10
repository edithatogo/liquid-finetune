"""Credential-free contract tests for safe account/resource measurement."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "colab_resources", Path(__file__).with_name("colab-resources.py")
)
resources = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(resources)


class Session:
    def __init__(self, payloads, status=200):
        self.payloads = iter(payloads)
        self.calls = []
        self.status = status

    def request(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        payload = next(self.payloads)
        return SimpleNamespace(status_code=self.status, json=lambda: payload)


def spec(
    variant="VARIANT_CPU", accelerator="NONE", shape="SHAPE_HIGHMEM", eligible=True
):
    return {
        "key": {"variant": variant, "accelerator": accelerator, "shape": shape},
        "eligible": eligible,
    }


def metrics():
    return {
        "schema_version": 1,
        "cpu_count": 16,
        "cpu_affinity_count": 8,
        "cpu_quota_cores": 2.5,
        "cpu_effective_cores": 2.5,
        "memory_total_bytes": 64 << 30,
        "memory_cgroup_limit_bytes": 8 << 30,
        "memory_effective_limit_bytes": 8 << 30,
        "disk_total_bytes": 100 << 30,
        "disk_free_bytes": 30 << 30,
        "gpu_probe": "unavailable",
        "gpus": [],
    }


def output(value):
    return [
        {
            "output_type": "stream",
            "name": "stdout",
            "text": resources.MARKER + json.dumps(value) + "\n",
        }
    ]


class DiscoveryTests(unittest.TestCase):
    def test_discovery_is_read_only_and_does_not_publish_provider_extras(self):
        h100 = spec("VARIANT_GPU", "H100", "SHAPE_STANDARD", False)
        h100["identity"] = "private@example.com"
        h100["key"]["project"] = "private-project"
        session = Session(
            [
                {"runtimeSpecs": [h100, spec()], "token": "private-token"},
                {
                    "name": "subscription",
                    "tier": "SUBSCRIPTION_TIER_PRO_PLUS",
                    "balance": 999,
                },
            ]
        )
        receipt = resources.discover(session)
        self.assertEqual(receipt["subscription_tier"], "SUBSCRIPTION_TIER_PRO_PLUS")
        self.assertEqual(len(receipt["runtime_specs"]), 2)
        self.assertEqual(receipt["runtime_specs"][0]["shape"], "SHAPE_HIGHMEM")
        self.assertFalse(receipt["capacity_verified"])
        self.assertIsNone(receipt["maximum_concurrency"])
        self.assertNotIn("private", json.dumps(receipt))
        self.assertNotIn("999", json.dumps(receipt))
        self.assertEqual([call[0][0] for call in session.calls], ["GET", "GET"])
        self.assertEqual(
            [call[0][1] for call in session.calls],
            [
                resources.BASE + "/v1beta/runtimespecs",
                resources.BASE + "/v1beta/subscription",
            ],
        )
        self.assertTrue(
            all(
                call[1] == {"timeout": 10, "allow_redirects": False}
                for call in session.calls
            )
        )

    def test_unknown_specs_and_subscription_are_omitted_or_classified(self):
        session = Session(
            [
                {"runtimeSpecs": [spec("VARIANT_GPU", "future-secret-name")]},
                {"tier": "private-plan-name"},
            ]
        )
        receipt = resources.discover(session)
        self.assertEqual(receipt["runtime_specs"], [])
        self.assertEqual(receipt["unsupported_spec_count"], 1)
        self.assertEqual(receipt["subscription_tier"], "UNKNOWN")
        self.assertNotIn("private", json.dumps(receipt))
        self.assertNotIn("future", json.dumps(receipt))

    def test_omitted_proto_default_eligibility_is_false(self):
        entry = spec()
        del entry["eligible"]
        receipt = resources.discover(Session([{"runtimeSpecs": [entry]}, {}]))
        self.assertIs(receipt["runtime_specs"][0]["eligible"], False)

    def test_duplicate_or_malformed_specs_fail_closed(self):
        for values in (
            [spec(), spec()],
            [spec(eligible=1)],
            [spec(eligible="true")],
            [{}],
            "secret",
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                resources.discover(Session([{"runtimeSpecs": values}]))

    def test_http_failure_and_nonobject_fail_without_echoing_body(self):
        for session in (
            Session([{"message": "token-secret"}], 403),
            Session([["token-secret"]]),
        ):
            with self.assertRaises(ValueError) as raised:
                resources.discover(session)
            self.assertNotIn("secret", str(raised.exception))


class UsageTests(unittest.TestCase):
    def test_private_usage_and_public_projection_are_separate(self):
        usage = resources.parse_usage(
            {
                "currentBalance": 4321.25,
                "consumptionRateHourly": 1.5,
                "assignmentsCount": 1,
                "identity": "secret",
            }
        )
        self.assertEqual(usage["current_balance"], 4321.25)
        self.assertEqual(
            resources.public_usage(usage),
            {
                "balance_class": "positive",
                "observed_account_cu_per_hour": 1.5,
                "active_assignments": 1,
            },
        )
        self.assertNotIn("4321", json.dumps(resources.public_usage(usage)))
        self.assertNotIn("secret", json.dumps(usage))

    def test_zero_rate_stays_an_account_observation(self):
        usage = resources.parse_usage(
            {"currentBalance": 0, "consumptionRateHourly": 0, "assignmentsCount": 0}
        )
        public = resources.public_usage(usage)
        self.assertEqual(public["balance_class"], "empty")
        self.assertEqual(public["observed_account_cu_per_hour"], 0)
        self.assertNotIn("runtime_cost", public)

    def test_reject_invalid_numeric_usage(self):
        base = {"currentBalance": 10, "consumptionRateHourly": 0, "assignmentsCount": 0}
        for key, invalid in (
            ("currentBalance", True),
            ("currentBalance", -1),
            ("currentBalance", float("nan")),
            ("consumptionRateHourly", float("inf")),
            ("assignmentsCount", 0.5),
            ("assignmentsCount", False),
            ("currentBalance", "10"),
            ("currentBalance", 10**1000),
        ):
            raw = dict(base, **{key: invalid})
            with (
                self.subTest(key=key, invalid=repr(invalid)[:30]),
                self.assertRaises(ValueError),
            ):
                resources.parse_usage(raw)


class ResourceOutputTests(unittest.TestCase):
    def test_resource_schema_accepts_effective_limits_and_fixed_gpu_model(self):
        value = metrics()
        value.update(
            gpu_probe="available",
            gpus=[{"model": "G4", "memory_total_bytes": 96 << 30}],
        )
        self.assertEqual(resources.parse_resource_outputs(output(value)), value)

    def test_accepts_absent_cgroups_without_claiming_they_exist(self):
        value = metrics()
        value.update(
            cpu_affinity_count=None,
            cpu_quota_cores=None,
            cpu_effective_cores=16,
            memory_cgroup_limit_bytes=None,
            memory_effective_limit_bytes=value["memory_total_bytes"],
        )
        self.assertEqual(resources.parse_resource_outputs(output(value)), value)

    def test_rejects_extra_fields_duplicate_keys_and_duplicate_receipts(self):
        extra = metrics()
        extra["token"] = "secret"
        duplicate = output(metrics())
        duplicate[0]["text"] = duplicate[0]["text"].replace(
            '"schema_version": 1', '"schema_version": 1, "schema_version": 1'
        )
        for outputs in (output(extra), duplicate, output(metrics()) * 2):
            with self.assertRaises(ValueError):
                resources.parse_resource_outputs(outputs)

    def test_rejects_nonfinite_out_of_range_boolean_and_inconsistent_fields(self):
        cases = [
            ("cpu_count", True),
            ("cpu_count", 0),
            ("cpu_count", 4097),
            ("cpu_quota_cores", float("nan")),
            ("cpu_effective_cores", float("inf")),
            ("cpu_effective_cores", 8),
            ("disk_free_bytes", 200 << 30),
            ("memory_effective_limit_bytes", 64 << 30),
            ("gpu_probe", "private-model"),
            ("schema_version", True),
        ]
        for key, invalid in cases:
            value = metrics()
            value[key] = invalid
            with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                resources.parse_resource_outputs(output(value))

    def test_rejects_unsafe_gpu_schema_and_unavailable_with_devices(self):
        for gpu in (
            {"model": "secret-model", "memory_total_bytes": 1},
            {"model": "G4", "memory_total_bytes": 0},
            {"model": "G4", "memory_total_bytes": 1, "uuid": "secret"},
        ):
            value = metrics()
            value.update(gpu_probe="available", gpus=[gpu])
            with self.assertRaises(ValueError):
                resources.parse_resource_outputs(output(value))
        value = metrics()
        value["gpus"] = [{"model": "G4", "memory_total_bytes": 1}]
        with self.assertRaises(ValueError):
            resources.parse_resource_outputs(output(value))

    def test_rejects_errors_and_bounded_output_overflow(self):
        for outputs in (
            [{"output_type": "error", "evalue": "secret"}] + output(metrics()),
            output(metrics()) * 65,
            [{"output_type": "stream", "name": "stdout", "text": "x" * 65537}],
            [{}],
        ):
            with self.assertRaises(ValueError):
                resources.parse_resource_outputs(outputs)

    def test_stdout_chunking_is_supported_but_stderr_marker_is_not(self):
        full = output(metrics())[0]["text"]
        chunks = [
            {"output_type": "stream", "name": "stdout", "text": full[:12]},
            {"output_type": "stream", "name": "stdout", "text": full[12:]},
        ]
        self.assertEqual(resources.parse_resource_outputs(chunks), metrics())
        with self.assertRaises(ValueError):
            resources.parse_resource_outputs(
                [{"output_type": "stream", "name": "stderr", "text": full}]
            )

    def test_remote_payload_runs_standalone_with_standard_library(self):
        code = resources.remote_code()
        self.assertNotIn("import torch", code)
        captured = io.StringIO()
        with (
            patch("subprocess.run", side_effect=FileNotFoundError),
            contextlib.redirect_stdout(captured),
        ):
            exec(compile(code, "<colab-resource-probe>", "exec"), {})
        outputs = [
            {"output_type": "stream", "name": "stdout", "text": captured.getvalue()}
        ]
        value = resources.parse_resource_outputs(outputs)
        self.assertGreater(value["memory_total_bytes"], 0)
        self.assertGreater(value["cpu_effective_cores"], 0)
        self.assertEqual(value["gpu_probe"], "unavailable")
        self.assertEqual(value["gpus"], [])

    def test_remote_payload_maps_gpu_model_without_serials(self):
        captured = io.StringIO()
        result = SimpleNamespace(
            returncode=0, stdout="NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887\n"
        )
        with (
            patch("subprocess.run", return_value=result) as run,
            contextlib.redirect_stdout(captured),
        ):
            exec(compile(resources.remote_code(), "<colab-resource-probe>", "exec"), {})
        value = resources.parse_resource_outputs(
            [{"output_type": "stream", "name": "stdout", "text": captured.getvalue()}]
        )
        self.assertEqual(
            value["gpus"], [{"model": "G4", "memory_total_bytes": 97887 * (1 << 20)}]
        )
        self.assertEqual(run.call_args.kwargs["timeout"], 5)
        self.assertNotIn("uuid", " ".join(run.call_args.args[0]).lower())

    def test_remote_payload_uses_most_restrictive_cgroup_ancestor(self):
        code = resources.remote_code()
        files = {
            "/proc/self/cgroup": "0::/team/job\n",
            "/proc/meminfo": "MemTotal: 67108864 kB\n",
            "/sys/fs/cgroup/cpu.max": "800000 100000",
            "/sys/fs/cgroup/team/cpu.max": "250000 100000",
            "/sys/fs/cgroup/team/job/cpu.max": "400000 100000",
            "/sys/fs/cgroup/memory.max": "max",
            "/sys/fs/cgroup/team/memory.max": str(8 << 30),
            "/sys/fs/cgroup/team/job/memory.max": str(16 << 30),
        }

        def read(path, **kwargs):
            if str(path) not in files:
                raise FileNotFoundError
            return files[str(path)]

        captured = io.StringIO()
        with (
            patch.object(Path, "read_text", read),
            patch("os.cpu_count", return_value=16),
            patch("os.sched_getaffinity", return_value=set(range(8))),
            patch("subprocess.run", side_effect=FileNotFoundError),
            contextlib.redirect_stdout(captured),
        ):
            exec(compile(code, "<colab-resource-probe>", "exec"), {})
        value = resources.parse_resource_outputs(
            [{"output_type": "stream", "name": "stdout", "text": captured.getvalue()}]
        )
        self.assertEqual(value["cpu_quota_cores"], 2.5)
        self.assertEqual(value["cpu_effective_cores"], 2.5)
        self.assertEqual(value["memory_cgroup_limit_bytes"], 8 << 30)
        self.assertEqual(value["memory_effective_limit_bytes"], 8 << 30)
        self.assertNotIn("team", captured.getvalue())


if __name__ == "__main__":
    unittest.main()
