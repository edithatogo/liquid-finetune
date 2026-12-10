"""Credential-free boundary tests. Fixtures are simulated, never native receipts."""

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "colab_r_qualification", Path(__file__).with_name("colab-r-qualification.py")
)
q = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(q)
H = "a" * 64


def stream(value):
    return [
        {
            "output_type": "stream",
            "name": "stdout",
            "text": q.MARKER + json.dumps(value) + "\n",
        }
    ]


def resources():
    limit = 50 * q.GIB
    return {
        "effective_cpus": 8.0,
        "effective_memory_limit_bytes": limit,
        "memory_available_bytes": 40 * q.GIB,
        "reserve_bytes": limit // 5,
        "usable_memory_bytes": 30 * q.GIB,
        "disk_free_bytes": 100 * q.GIB,
    }


def scale(stage):
    errors = {
        name: 0.0
        for name in (
            "effect_error",
            "ordinary_se_error",
            "df_error",
            "p_error",
            "bh_error",
            "ci_error",
        )
    }
    return {
        "stage": stage,
        "features": 408966,
        "samples": 22,
        "design_columns": 8,
        "primary_features": 388717,
        "sensitivity_features": 396817,
        "wall_seconds": 60.0,
        "timings": {
            "generation_seconds": 10.0,
            "read_seconds": 10.0,
            "family_seconds": 10.0,
            "elapsed_seconds": 59.0,
        },
        "peak_process_rss_bytes": q.GIB,
        "errors": {"primary": errors.copy(), "sensitivity": errors.copy()},
        "receipt_sha256": H,
        "input_manifest_sha256": H,
        "output_tree_sha256": H,
    }


def receipt(serial_only=False):
    value = q._blank_report(serial_only)
    value.update(
        status="passed",
        failure_stage=None,
        environment=q.VERSIONS.copy(),
        environment_elapsed_seconds=170.0,
        environment_download_bytes=json.loads(
            (q.BASE / "colab-r-environment.json").read_text()
        )["download_bytes"],
        rscript_sha256=H,
        resources_before=resources(),
        qualified_workers=1 if serial_only else 2,
        elapsed_seconds=400.0,
    )
    value["small16"] = {
        "features": 16,
        "discovery_samples": 12,
        "replication_samples": 12,
        "pre_fit_rejections": 46,
        "total_rejections": 58,
        "wall_seconds": 2.0,
        "peak_process_rss_bytes": 100000000,
        "receipt_sha256": H,
        "output_tree_sha256": H,
    }
    value["scale22_serial"] = scale("scale22_serial")
    if not serial_only:
        value["resources_parallel"] = resources()
        value["parallel22"] = {
            "workers": 2,
            "wall_seconds": 65.0,
            "overlap_seconds": 59.0,
            "sampled_worker_rss_peak_bytes": 2 * q.GIB,
            "memory_measurement_scope": "sum_of_native_process_RSS_sampled_0.1s",
            "results": [scale(stage) for stage in q.STAGES[2:]],
        }
    value["checkpoints"] = {
        "completed_stages": 2 if serial_only else 4,
        "replayed_stages": 2 if serial_only else 4,
        "replay_executed_r_processes": 0,
        "tamper_rejected": True,
        "mid_fit_resume": False,
        "durable_restart_qualified": False,
    }
    return value


def write_pairs(path, values):
    path.write_text(
        "key\tvalue\n" + "".join(f"{key}\t{value}\n" for key, value in values.items())
    )


def native_scale_fixture(output):
    output.mkdir()
    pins = {entry["path"]: entry["sha256"] for entry in q._sources()["files"]}
    values = {
        "status": "passed",
        "scope": "synthetic_only",
        "features": 408966,
        "samples": 22,
        "design_columns": 8,
        "primary_features": 388717,
        "sensitivity_features": 396817,
        "R_version": "4.5.2",
        "limma_version": "3.66.0",
        "scientific_admitted": "false",
        "official_owner_device_accepted": "false",
        "n1_frozen": "false",
        "independent_ebayes_oracle": "false",
        "consumer_sha256": pins["scripts/native_named_consumer.R"],
        "test_sha256": pins["scripts/tests/test_native_named_scale.R"],
        "generation_seconds": 10,
        "read_seconds": 10,
        "family_seconds": 10,
        "elapsed_seconds": 60,
        "manifest_sha256": H,
        "peak_process_rss_bytes": q.GIB,
    }
    write_pairs(output / "receipt.tsv", values)
    (output / "fit-summary.tsv").write_text(
        "family\tfeatures\teffect_error\tordinary_se_error\tdf_error\tp_error\tbh_error\tci_error\telapsed_seconds\nprimary\t388717\t0\t0\t0\t0\t0\t0\t10\nsensitivity\t396817\t0\t0\t0\t0\t0\t0\t10\n"
    )
    (output / "input-hashes.tsv").write_text(
        "file\tbytes\tsha256\n"
        + "".join(
            f"{name}\t100\t{H}\n"
            for name in ("features.tsv", "samples.tsv", "design.tsv", "M.tsv")
        )
    )
    (output / "session-info.txt").write_text(
        "Simulated fixture, no native execution.\n"
    )
    return values


class ReceiptTests(unittest.TestCase):
    def test_complete_fixed_pair_receipt(self):
        self.assertEqual(q.parse_outputs(stream(receipt()))["qualified_workers"], 2)

    def test_serial_only_scope_is_never_remote_qualification(self):
        value = receipt(True)
        self.assertEqual(
            q.parse_outputs(stream(value), serial_only=True)["qualified_workers"], 1
        )
        with self.assertRaises(ValueError):
            q.parse_outputs(stream(value))
        with self.assertRaises(ValueError):
            q.parse_outputs(stream(receipt()), serial_only=True)

    def test_failed_receipt_preserves_scope_without_pass(self):
        for stage in q.FAILURES:
            value = q._blank_report()
            value["failure_stage"] = stage
            self.assertEqual(q.parse_outputs(stream(value))["status"], "failed")

    def test_noise_errors_duplicates_and_stderr_reject(self):
        good = stream(receipt())
        bad = [
            good + good,
            good + [{"output_type": "error", "ename": "private"}],
            [{"output_type": "stream", "name": "stderr", "text": "private"}] + good,
            [{"output_type": "stream", "name": "stdout", "text": "private\n"}] + good,
            [
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": q.MARKER + '{"schema_version":1,"schema_version":1}',
                }
            ],
        ]
        for outputs in bad:
            with self.subTest(outputs=str(outputs)[:40]), self.assertRaises(ValueError):
                q.parse_outputs(outputs)

    def test_false_scientific_flags_and_fixed_identity(self):
        for key, replacement in {
            "source_revision": "f" * 40,
            "source_manifest_sha256": H,
            "environment_manifest_sha256": H,
            "scientific_admission": True,
            "actual_cohort_effects_fitted": 0,
            "owner_device_accepted": "false",
            "independent_ebayes_oracle": True,
        }.items():
            value = receipt()
            value[key] = replacement
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.parse_outputs(stream(value))

    def test_versions_and_download_bytes_are_exact(self):
        for key in q.VERSIONS:
            value = receipt()
            value["environment"][key] = "wrong"
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.parse_outputs(stream(value))
        value = receipt()
        value["environment_download_bytes"] -= 1
        with self.assertRaises(ValueError):
            q.parse_outputs(stream(value))

    def test_numeric_booleans_nonfinite_and_negative_reject(self):
        for field in ("elapsed_seconds", "qualified_workers"):
            for replacement in (True, float("nan"), float("inf"), -1):
                value = receipt()
                value[field] = replacement
                with (
                    self.subTest(field=field, replacement=replacement),
                    self.assertRaises(ValueError),
                ):
                    q.parse_outputs(stream(value))

    def test_wrong_counts_tolerances_and_partial_families_reject(self):
        mutations = [
            ("features", 408965),
            ("primary_features", 10),
            ("samples", 36),
            ("design_columns", True),
        ]
        for key, replacement in mutations:
            value = receipt()
            value["scale22_serial"][key] = replacement
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.parse_outputs(stream(value))
        value = receipt()
        value["scale22_serial"]["errors"]["primary"]["bh_error"] = 1e-6
        with self.assertRaises(ValueError):
            q.parse_outputs(stream(value))

    def test_parallel_requires_real_overlap_and_same_inputs(self):
        for field, replacement in (
            ("workers", 1),
            ("overlap_seconds", 0),
            ("sampled_worker_rss_peak_bytes", 0),
        ):
            value = receipt()
            value["parallel22"][field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                q.parse_outputs(stream(value))
        value = receipt()
        value["parallel22"]["results"][1]["input_manifest_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            q.parse_outputs(stream(value))

    def test_parallel_resource_claim_is_consistent_with_workers(self):
        for field in ("effective_cpus", "memory_available_bytes", "disk_free_bytes"):
            value = receipt()
            r = value["resources_parallel"]
            r[field] = 0.5 if field == "effective_cpus" else 0
            if field == "memory_available_bytes":
                r["usable_memory_bytes"] = 0
            with self.subTest(field=field), self.assertRaises(ValueError):
                q.parse_outputs(stream(value))
        value = receipt()
        value["scale22_serial"]["peak_process_rss_bytes"] = 10 * q.GIB
        with self.assertRaises(ValueError):
            q.parse_outputs(stream(value))

    def test_serial_resource_evidence_is_required(self):
        value = receipt(True)
        value["resources_before"]["effective_cpus"] = 0.5
        with self.assertRaises(ValueError):
            q.parse_outputs(stream(value), serial_only=True)

    def test_replay_never_claims_midfit_or_durable_restart(self):
        for field in (
            "mid_fit_resume",
            "durable_restart_qualified",
            "replay_executed_r_processes",
        ):
            value = receipt()
            value["checkpoints"][field] = 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                q.parse_outputs(stream(value))

    def test_success_cannot_omit_required_execution(self):
        for key in (
            "environment",
            "small16",
            "scale22_serial",
            "parallel22",
            "checkpoints",
        ):
            value = receipt()
            value[key] = None
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.parse_outputs(stream(value))


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="fixed-r-tests-")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_source_manifest_is_exact_nine_public_files(self):
        value = q._sources()
        self.assertEqual(value["revision"], q.REVISION)
        self.assertEqual({x["path"] for x in value["files"]}, q.SOURCE_PATHS)

    def test_fixed_payload_compiles_and_has_no_serial_remote_flag(self):
        code = q.remote_code()
        compile(code, "fixed-colab-r-payload", "exec")
        self.assertIn("['_remote_entry'](_root)", code)
        self.assertNotIn("['_remote_entry'](_root, True)", code)

    def test_source_bad_hash_stops_before_any_native_launch(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        first = q._sources()["files"][0]
        response.geturl.return_value = f"https://raw.githubusercontent.com/edithatogo/rare-venomics/{q.REVISION}/{first['path']}"
        response.read.return_value = b"wrong bytes"
        opener = mock.Mock()
        opener.open.return_value = response
        with (
            mock.patch.object(q.urllib.request, "build_opener", return_value=opener),
            mock.patch.object(q.subprocess, "Popen") as launch,
        ):
            with self.assertRaises(q.Failure) as caught:
                q._fetch_sources(self.root / "source", time.monotonic() + 10)
            self.assertEqual(caught.exception.stage, "source")
            launch.assert_not_called()
            self.assertEqual(opener.open.call_count, 1)

    def test_only_fixed_stage_commands_and_fresh_outputs(self):
        (self.root / "outputs").mkdir()
        environment = {"rscript": "/fixed/Rscript"}
        small = q._command("small16", self.root, environment)
        self.assertNotIn("full-scale", small)
        self.assertFalse((self.root / "outputs/small16").exists())
        large = q._command("scale22_serial", self.root, environment)
        self.assertEqual(large[-1], "22")
        with self.assertRaises(q.Failure):
            q._command("scale22_serial", self.root, environment)
        with self.assertRaises(ValueError):
            q._command("arbitrary", self.root, environment)

    def test_checkpoint_replay_detects_context_and_output_tampering(self):
        output = self.root / "output"
        output.mkdir()
        (output / "receipt.tsv").write_text("key\tvalue\nstatus\tpassed\n")
        context = {
            "source": H,
            "environment": H,
            "versions": q.VERSIONS,
            "threads": q.THREADS,
        }
        checkpoint = self.root / "checkpoint.json"
        q._checkpoint("small16", output, context, checkpoint)
        self.assertTrue(q._replay("small16", output, context, checkpoint))
        altered = copy.deepcopy(context)
        altered["environment"] = "b" * 64
        with self.assertRaises(ValueError):
            q._replay("small16", output, altered, checkpoint)
        (output / "receipt.tsv").write_text("tampered\n")
        with self.assertRaises(ValueError):
            q._replay("small16", output, context, checkpoint)

    def test_checkpoint_never_accepts_missing_partial_or_added_output(self):
        output = self.root / "output"
        output.mkdir()
        (output / "part.tsv").write_text("partial\n")
        checkpoint = self.root / "checkpoint.json"
        with self.assertRaises(FileNotFoundError):
            q._replay("small16", output, {}, checkpoint)
        q._checkpoint("small16", output, {}, checkpoint)
        (output / "extra.tsv").write_text("extra\n")
        with self.assertRaises(ValueError):
            q._replay("small16", output, {}, checkpoint)

    def test_output_and_checkpoint_symlinks_are_rejected(self):
        output = self.root / "output"
        output.mkdir()
        (self.root / "target").write_text("fixture")
        (output / "alias").symlink_to(self.root / "target")
        with self.assertRaises(ValueError):
            q._inventory(output)

    def test_nonzero_child_cannot_pass(self):
        with self.assertRaises(q.Failure) as caught:
            q._execute(
                [("small16", [sys.executable, "-c", "raise SystemExit(7)"])],
                {"PATH": os.defpath},
                self.root,
                time.monotonic() + 5,
                "small16",
            )
        self.assertEqual(caught.exception.exit_code, 7)

    def test_native_table_duplicate_keys_are_rejected(self):
        path = self.root / "receipt.tsv"
        path.write_text("key\tvalue\nstatus\tpassed\nstatus\tfailed\n")
        with self.assertRaises(ValueError):
            q._pairs(path)

    def test_native_scale_requires_all_complete_family_fields(self):
        output = self.root / "scale"
        values = native_scale_fixture(output)
        self.assertEqual(
            q._scale_result("scale22_serial", output, 61)["primary_features"], 388717
        )
        values["primary_features"] = 388716
        write_pairs(output / "receipt.tsv", values)
        with self.assertRaises(ValueError):
            q._scale_result("scale22_serial", output, 61)

    def test_native_scale_extra_output_and_wrong_source_reject(self):
        output = self.root / "scale"
        values = native_scale_fixture(output)
        (output / "extra.txt").write_text("unexpected")
        with self.assertRaises(ValueError):
            q._scale_result("scale22_serial", output, 61)
        (output / "extra.txt").unlink()
        values["consumer_sha256"] = H
        write_pairs(output / "receipt.tsv", values)
        with self.assertRaises(ValueError):
            q._scale_result("scale22_serial", output, 61)

    def test_native_scale_nonfinite_errors_and_partial_inputs_reject(self):
        output = self.root / "scale"
        native_scale_fixture(output)
        path = output / "fit-summary.tsv"
        original = path.read_text()
        path.write_text(original.replace("primary\t388717\t0", "primary\t388717\tNaN"))
        with self.assertRaises(ValueError):
            q._scale_result("scale22_serial", output, 61)
        path.write_text(original)
        (output / "input-hashes.tsv").write_text(
            f"file\tbytes\tsha256\nM.tsv\t100\t{H}\n"
        )
        with self.assertRaises(ValueError):
            q._scale_result("scale22_serial", output, 61)

    def test_native_small_missing_inventory_rejects(self):
        output = self.root / "small"
        output.mkdir()
        (output / "qualification.tsv").write_text("key\tvalue\nstatus\tpassed\n")
        with self.assertRaises(ValueError):
            q._small_result(output, 1)

    def test_parent_cgroup_usage_limits_available_memory(self):
        data = {
            "/proc/meminfo": f"MemTotal: {64 * q.GIB // 1024} kB\nMemAvailable: {60 * q.GIB // 1024} kB",
            "/proc/self/cgroup": "0::/owner/task",
            "/sys/fs/cgroup/memory.max": "max",
            "/sys/fs/cgroup/owner/memory.max": str(40 * q.GIB),
            "/sys/fs/cgroup/owner/memory.current": str(30 * q.GIB),
            "/sys/fs/cgroup/owner/task/memory.max": str(50 * q.GIB),
            "/sys/fs/cgroup/owner/task/memory.current": str(10 * q.GIB),
        }
        with (
            mock.patch.object(q, "_read", side_effect=lambda path: data.get(str(path))),
            mock.patch.object(q.os, "cpu_count", return_value=8),
            mock.patch.object(q.os, "sched_getaffinity", return_value=set(range(8))),
        ):
            value = q._headroom(self.root)
        self.assertEqual(value["effective_memory_limit_bytes"], 40 * q.GIB)
        self.assertEqual(value["memory_available_bytes"], 10 * q.GIB)
        self.assertEqual(value["usable_memory_bytes"], 2 * q.GIB)
        self.assertFalse(q._sufficient_headroom(value, 2))

    def test_timeout_reaps_actual_child(self):
        children = []
        original = subprocess.Popen

        def launch(*args, **kwargs):
            child = original(*args, **kwargs)
            children.append(child)
            return child

        with (
            mock.patch.object(q.subprocess, "Popen", side_effect=launch),
            self.assertRaises(q.Failure),
        ):
            q._execute(
                [("small16", [sys.executable, "-c", "import time; time.sleep(30)"])],
                {"PATH": os.defpath},
                self.root,
                time.monotonic() + 0.15,
                "small16",
            )
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())

    def test_exited_leader_descendant_group_is_still_cleaned(self):
        pid_file = self.root / "child-pid"
        code = "import pathlib,subprocess,sys; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); pathlib.Path(sys.argv[1]).write_text(str(p.pid))"
        parent = subprocess.Popen(
            [sys.executable, "-c", code, str(pid_file)], start_new_session=True
        )
        try:
            parent.wait(timeout=5)
            child_pid = int(pid_file.read_text())
            q._terminate(parent)
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                status = q._read(f"/proc/{child_pid}/status") or ""
                if not status or "State:\tZ" in status:
                    break
                time.sleep(0.02)
            else:
                self.fail("Owned descendant remained running")
        finally:
            try:
                os.killpg(parent.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            parent.wait(timeout=2)

    def test_private_exception_is_not_public_output(self):
        captured = io.StringIO()
        with (
            mock.patch.object(
                q, "_run", side_effect=RuntimeError("PRIVATE_PATH_OR_SECRET")
            ),
            contextlib.redirect_stdout(captured),
        ):
            value = q._remote_entry(self.root)
        self.assertNotIn("PRIVATE_PATH_OR_SECRET", captured.getvalue())
        self.assertEqual(value["status"], "failed")
        self.assertEqual(
            q.parse_outputs(
                [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": captured.getvalue(),
                    }
                ]
            )["failure_stage"],
            "internal",
        )


if __name__ == "__main__":
    unittest.main()
