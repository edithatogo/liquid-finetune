"""Credential-free tests of CPU evidence reuse across request-only commits."""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("check-cpu-qualification.py")
REPO = "edithatogo/liquid-finetune"
BRANCH = "fork/tpu-baseline-qualification"
REQUEST = "fork-qualification/colab-request.txt"
WORKFLOW = ".github/workflows/fork-baseline-qualification.yml"


class CpuQualificationTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("cpu_gate", SCRIPT)
        self.gate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.gate)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "CPU gate test")
        self.write("src/control.py", "old source\n")
        self.write(WORKFLOW, "old workflow\n")
        self.write(REQUEST, "auth\n")
        self.old_source = self.commit("Initial source")
        self.write("src/control.py", "qualified source\n")
        self.source = self.commit("Qualifiable source")
        self.write(REQUEST, "v5e1-train\n")
        self.head = self.commit("Explicit request")
        self.run = dict(
            id=101,
            run_attempt=2,
            head_sha=self.source,
            head_branch=BRANCH,
            status="completed",
            conclusion="success",
            event="push",
            path=WORKFLOW,
            repository={"full_name": REPO},
            head_repository={"full_name": REPO},
        )
        self.jobs = [
            dict(
                name=name,
                status="completed",
                conclusion="success",
                run_id=101,
                run_attempt=2,
                head_sha=self.source,
            )
            for name in ("existing-regressions", "native-control-install")
        ]

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.root), *args], text=True
        ).strip()

    def write(self, path, text):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def commit(self, message):
        self.git("add", ".")
        self.git("commit", "-qm", message)
        return self.git("rev-parse", "HEAD")

    def qualify(self, runs=None, jobs=None):
        calls = []
        original = subprocess.check_output

        def read(args, **kwargs):
            if args[:2] == ["gh", "api"]:
                calls.append(args)
                self.assertIn("--paginate", args)
                self.assertIn("--jq", args)
                endpoint = args[-1]
                if "/actions/workflows/" in endpoint:
                    pages = (
                        runs if runs is not None else [{"workflow_runs": [self.run]}]
                    )
                    key = "workflow_runs"
                else:
                    self.assertIn("/actions/runs/101/attempts/2/jobs", endpoint)
                    pages = jobs if jobs is not None else [{"jobs": self.jobs}]
                    key = "jobs"
                self.assertEqual(args[args.index("--jq") + 1], f".{key}[] | @json")
                return "\n".join(
                    json.dumps(item) for page in pages for item in page[key]
                )
            return original(args, **kwargs)

        # Real Git history and diff, fake only the read-only GitHub API.
        import os

        previous = Path.cwd()
        with patch("subprocess.check_output", side_effect=read):
            os.chdir(self.root)
            try:
                result = self.gate.qualify(self.head)
            finally:
                os.chdir(previous)
        return result, calls

    def test_request_only_change_reuses_exact_successful_attempt(self):
        proof, calls = self.qualify()
        self.assertEqual(proof, (101, 2, self.source))
        self.assertEqual(len(calls), 2)

    def test_source_workflow_lock_and_extra_paths_cannot_reuse_old_evidence(self):
        for path in (
            "src/control.py",
            WORKFLOW,
            "fork-qualification/native-control-requirements.txt",
            "fork-qualification/colab-r-environment.json",
            "fork-qualification/colab-r-sources.json",
            "fork-qualification/colab-r-qualification.py",
            "README.md",
        ):
            with self.subTest(path=path):
                self.git("checkout", "--detach", "-q", self.source)
                self.write(path, "unqualified change\n")
                self.head = self.commit("Change source beside request")
                with self.assertRaises(SystemExit):
                    self.qualify()

    def test_failed_skipped_missing_and_mixed_attempt_jobs_cannot_pass(self):
        for condition in (
            "failure",
            "skipped",
            "missing",
            "wrong-attempt",
            "wrong-head",
            "duplicate",
        ):
            with self.subTest(condition=condition):
                jobs = copy.deepcopy(self.jobs)
                if condition == "missing":
                    jobs.pop()
                elif condition == "wrong-attempt":
                    jobs[1]["run_attempt"] = 1
                elif condition == "wrong-head":
                    jobs[1]["head_sha"] = self.old_source
                elif condition == "duplicate":
                    jobs.append(copy.deepcopy(jobs[0]))
                else:
                    jobs[1]["conclusion"] = condition
                with self.assertRaises(SystemExit):
                    self.qualify(jobs=[{"jobs": jobs}])

    def test_invalid_or_foreign_run_metadata_cannot_pass(self):
        for field, value in (
            ("head_sha", self.old_source),
            ("head_branch", "main"),
            ("head_repository", {"full_name": "other/liquid-finetune"}),
            ("event", "pull_request"),
            ("status", "in_progress"),
            ("conclusion", "failure"),
            ("path", ".github/workflows/other.yml"),
            ("id", True),
            ("run_attempt", 0),
            ("head_sha", "--help"),
        ):
            with self.subTest(field=field, value=value):
                run = dict(self.run, **{field: value})
                with self.assertRaises(SystemExit):
                    self.qualify(runs=[{"workflow_runs": [run]}])

    def test_identical_tree_on_unrelated_history_cannot_pass(self):
        tree = self.git("rev-parse", self.source + "^{tree}")
        unrelated = self.git("commit-tree", tree, "-m", "Unrelated same source")
        with self.assertRaises(SystemExit):
            self.qualify(runs=[{"workflow_runs": [dict(self.run, head_sha=unrelated)]}])

    def test_all_run_and_job_pages_are_used(self):
        stale = dict(self.run, head_sha=self.old_source)
        proof, _ = self.qualify(
            runs=[{"workflow_runs": [stale]}, {"workflow_runs": [self.run]}],
            jobs=[{"jobs": self.jobs[:1]}, {"jobs": self.jobs[1:]}],
        )
        self.assertEqual(proof, (101, 2, self.source))

    def test_no_completed_evidence_or_mismatched_checkout_fails_closed(self):
        with self.assertRaises(SystemExit):
            self.qualify(runs=[{"workflow_runs": []}])
        self.head = self.old_source
        with self.assertRaises(SystemExit):
            self.qualify()


class WorkflowGateTests(unittest.TestCase):
    def test_hardware_preflight_requires_cpu_evidence(self):
        workflow = SCRIPT.parents[1] / ".github/workflows/fork-colab-qualification.yml"
        text = workflow.read_text()
        self.assertIn("check-cpu-qualification.py", text)
        self.assertIn(
            "steps.request.outputs.mode != 'auth' && steps.request.outputs.mode != 'resource-discovery' && steps.request.outputs.mode != 'release-one'",
            text,
        )


if __name__ == "__main__":
    unittest.main()
