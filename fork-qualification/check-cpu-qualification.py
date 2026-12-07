"""Require successful CPU evidence for this tree, excluding only the request."""

import json
import os
import re
import subprocess

REPO = "edithatogo/liquid-finetune"
BRANCH = "fork/tpu-baseline-qualification"
WORKFLOW = ".github/workflows/fork-baseline-qualification.yml"
REQUEST = "fork-qualification/colab-request.txt"


def records(endpoint, key):
    # Native pagination and JSON output; no credentials or API payloads printed.
    output = subprocess.check_output(
        ["gh", "api", "--paginate", "--jq", f".{key}[] | @json", endpoint],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=60,
    )
    return [json.loads(line) for line in output.splitlines() if line]


def qualify(head):
    if (
        not re.fullmatch(r"[0-9a-f]{40}", head)
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        != head
    ):
        raise SystemExit("CPU evidence requires checkout of the exact workflow SHA.")

    runs = records(
        f"repos/{REPO}/actions/workflows/{WORKFLOW.rsplit('/', 1)[1]}/runs"
        f"?branch={BRANCH}&event=push&status=success&per_page=100",
        "workflow_runs",
    )
    for run in runs:
        sha, run_id, attempt = run["head_sha"], run["id"], run["run_attempt"]
        if not (
            re.fullmatch(r"[0-9a-f]{40}", sha)
            and type(run_id) is int
            and run_id > 0
            and type(attempt) is int
            and attempt > 0
            and run["head_branch"] == BRANCH
            and run["event"] == "push"
            and run["head_repository"]["full_name"] == REPO
            and run["path"] == WORKFLOW
            and run["status"] == "completed"
            and run["conclusion"] == "success"
        ):
            continue
        checks = (
            ["merge-base", "--is-ancestor", sha, head],
            ["diff", "--quiet", sha, head, "--", ".", f":(exclude){REQUEST}"],
        )
        if any(
            subprocess.run(
                ["git", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            ).returncode
            for args in checks
        ):
            continue
        jobs = records(
            f"repos/{REPO}/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100",
            "jobs",
        )
        required = {"existing-regressions", "native-control-install"}
        jobs = [job for job in jobs if job["name"] in required]
        if sorted(job["name"] for job in jobs) == sorted(required) and all(
            job["status"] == "completed"
            and job["conclusion"] == "success"
            and (job["run_id"], job["run_attempt"], job["head_sha"])
            == (run_id, attempt, sha)
            for job in jobs
        ):
            return run_id, attempt, sha
    raise SystemExit(
        "No successful CPU attempt qualifies this source; run CPU qualification first."
    )


if __name__ == "__main__":
    try:
        run_id, attempt, sha = qualify(os.environ["GITHUB_SHA"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        raise SystemExit(
            "CPU qualification evidence unavailable; no protected execution."
        ) from None
    print(f"CPU_QUALIFICATION run_id={run_id} run_attempt={attempt} source_sha={sha}")
