"""Fixed invented-input R qualification; no arbitrary code, input or job API.

The controller owns allocation and release. This module supplies one bounded
remote program and validates its identity-free receipt. Stage checkpoints are
local to that owned runtime; VM release removes them. Nothing here qualifies
clinical data, an independent eBayes prior implementation or a personal device.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

MARKER = "COLAB_R_QUALIFICATION_JSON="
REVISION = "d09702ba4de6bfa8e853c80622bd8f31a471a50e"
REMOTE_SECONDS = 760
MAX_BYTES = 1 << 56
GIB = 1 << 30
VERSIONS = {"R": "4.5.2", "limma": "3.66.0", "jsonlite": "2.0.0", "statmod": "1.5.2"}
THREADS = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "R_GC_MEM_GROW": "0",
}
SOURCE_NAMES = {
    "native_consumer": "scripts/native_named_consumer.R",
    "native_inference": "scripts/native_cohort_inference.R",
    "orchestrator": "scripts/cohort_inference.py",
    "candidate_receiver": "scripts/cohort_m_receive.py",
    "qc_receiver": "scripts/cohort_native_qc.py",
    "design_receiver": "scripts/post_qc_design.py",
    "archive_preflight": "scripts/cohort_archive_preflight.py",
}
SOURCE_PATHS = frozenset(SOURCE_NAMES.values()) | {
    "scripts/tests/test_native_cohort_inference.R",
    "scripts/tests/test_native_named_scale.R",
}
STAGES = ("small16", "scale22_serial", "scale22_parallel_1", "scale22_parallel_2")
COMMANDS = {
    "small16": [
        "Rscript",
        "--vanilla",
        "scripts/tests/test_native_cohort_inference.R",
        "scripts",
        "<stage-output>",
    ],
    **{
        stage: [
            "Rscript",
            "--vanilla",
            "scripts/tests/test_native_named_scale.R",
            "scripts/native_named_consumer.R",
            "<stage-output>",
            "22",
        ]
        for stage in STAGES[1:]
    },
}
SMALL_OUTPUTS = (
    frozenset(
        {
            "admission.tsv",
            "n1.tsv",
            "receipt.local.json",
            "qualification.tsv",
            "invented-evidence.txt",
            "second-invented-review.txt",
            "invented-independent-receiving.tsv",
            "discovery-selection.tsv",
            "discovery-primary-selected.tsv",
            "discovery-sensitivity-selected.tsv",
        }
    )
    | {
        f"{series}/{name}"
        for series in ("GSE97362", "GSE116300")
        for name in (
            "M.tsv",
            "design.tsv",
            "features.tsv",
            "samples.tsv",
            "manifest.tsv",
            "native/audit.tsv",
            "native/receipt.tsv",
            "native/session-info.txt",
        )
    }
    | {
        f"{role}/{name}"
        for role in ("discovery", "replication")
        for name in (
            "audit.tsv",
            "primary.tsv",
            "sensitivity.tsv",
            "receipt.tsv",
            "resources.tsv",
            "session-info.txt",
        )
    }
)
FAILURES = frozenset(
    {
        "source",
        "environment",
        "headroom",
        "small16",
        "scale22_serial",
        "parallel22",
        "checkpoint",
        "deadline",
        "internal",
    }
)
BASE = Path(__file__).resolve().parent


class Failure(Exception):
    """Fixed public failure class; the exception's private message is not relayed."""

    def __init__(self, stage, exit_code=None):
        super().__init__("Fixed qualification failure")
        self.stage = stage
        self.exit_code = exit_code


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate field")
        result[key] = value
    return result


def _json(raw):
    return json.loads(
        raw,
        object_pairs_hook=_unique,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")),
    )


def _keys(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("Unexpected fields")


def _number(value, lower=0, upper=MAX_BYTES, integer=False):
    if (
        type(value) not in ((int,) if integer else (int, float))
        or not math.isfinite(value)
        or not lower <= value <= upper
    ):
        raise ValueError("Invalid number")
    return value


def _hash(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid digest")
    return value


def _sources():
    manifest = _json((BASE / "colab-r-sources.json").read_bytes())
    _keys(manifest, {"schema_version", "repository", "revision", "files"})
    if (
        type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
        or manifest["repository"] != "edithatogo/rare-venomics"
        or manifest["revision"] != REVISION
    ):
        raise ValueError("Unexpected source identity")
    files = manifest["files"]
    if not isinstance(files, list) or len(files) != len(SOURCE_PATHS):
        raise ValueError("Unexpected source inventory")
    seen = set()
    for item in files:
        _keys(item, {"path", "bytes", "sha256"})
        if (
            not isinstance(item["path"], str)
            or item["path"] not in SOURCE_PATHS
            or item["path"] in seen
        ):
            raise ValueError("Unexpected source path")
        seen.add(item["path"])
        _number(item["bytes"], 1, 100000, integer=True)
        _hash(item["sha256"])
    return manifest


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise Failure("deadline")
    return remaining


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Source redirect refused")


def _fetch_sources(root, deadline):
    root.mkdir(mode=0o700)
    opener = urllib.request.build_opener(_NoRedirect)
    for item in _sources()["files"]:
        path = root / item["path"]
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/edithatogo/rare-venomics/{REVISION}/{item['path']}"
        try:
            with opener.open(url, timeout=min(10, _remaining(deadline))) as response:
                if response.status != 200 or response.geturl() != url:
                    raise ValueError("Source response refused")
                data = response.read(item["bytes"] + 1)
            if (
                len(data) != item["bytes"]
                or hashlib.sha256(data).hexdigest() != item["sha256"]
            ):
                raise ValueError("Source digest mismatch")
            with path.open("xb") as stream:
                stream.write(data)
        except Failure:
            raise
        except Exception:
            raise Failure("source") from None
    _verify_sources(root)


def _verify_sources(root):
    expected = _sources()["files"]
    actual = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() or p.is_symlink()
    }
    if actual != SOURCE_PATHS:
        raise Failure("source")
    for item in expected:
        path = root / item["path"]
        if (
            path.is_symlink()
            or path.stat().st_size != item["bytes"]
            or sha256(path) != item["sha256"]
        ):
            raise Failure("source")


def _read(path):
    try:
        return Path(path).read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None


def _cgroups(controller):
    roots = [Path("/sys/fs/cgroup")]
    if controller != "v2":
        roots = [Path("/sys/fs/cgroup") / controller]
        if controller == "cpu":
            roots.append(Path("/sys/fs/cgroup/cpu,cpuacct"))
    paths = set(roots)
    for line in (_read("/proc/self/cgroup") or "").splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3 or not (
            (controller == "v2" and parts[:2] == ["0", ""])
            or controller in parts[1].split(",")
        ):
            continue
        relative = Path(parts[2].lstrip("/"))
        if ".." in relative.parts:
            continue
        for root in roots:
            path = root / relative
            while path != root and root in path.parents:
                paths.add(path)
                path = path.parent
    return paths


def _headroom(root):
    mem = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        match = re.fullmatch(r"(MemTotal|MemAvailable):\s+(\d+) kB", line)
        if match:
            mem[match[1]] = int(match[2]) * 1024
    if set(mem) != {"MemTotal", "MemAvailable"}:
        raise Failure("headroom")
    limits, available, cpus = (
        [mem["MemTotal"]],
        [mem["MemAvailable"]],
        [float(os.cpu_count() or 0)],
    )
    try:
        cpus.append(float(len(os.sched_getaffinity(0))))
    except (AttributeError, OSError):
        pass
    for controller, limit_name, usage_name in (
        ("v2", "memory.max", "memory.current"),
        ("memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ):
        for directory in _cgroups(controller):
            limit = _read(directory / limit_name)
            if limit and limit.isdigit() and 0 < int(limit) < 1 << 60:
                current = _read(directory / usage_name)
                if not current or not current.isdigit():
                    raise Failure("headroom")
                limits.append(int(limit))
                available.append(max(0, int(limit) - int(current)))
    for directory in _cgroups("v2"):
        pair = (_read(directory / "cpu.max") or "").split()
        if len(pair) == 2 and all(x.isdigit() and int(x) > 0 for x in pair):
            cpus.append(int(pair[0]) / int(pair[1]))
    for directory in _cgroups("cpu"):
        quota, period = (
            _read(directory / "cpu.cfs_quota_us"),
            _read(directory / "cpu.cfs_period_us"),
        )
        if (
            quota
            and period
            and quota.isdigit()
            and period.isdigit()
            and int(quota) > 0
            and int(period) > 0
        ):
            cpus.append(int(quota) / int(period))
    effective = min(limits)
    reserve = max(2 * GIB, effective // 5)
    result = {
        "effective_cpus": min(cpus),
        "effective_memory_limit_bytes": effective,
        "memory_available_bytes": min(min(available), effective),
        "reserve_bytes": reserve,
        "usable_memory_bytes": max(0, min(min(available), effective) - reserve),
        "disk_free_bytes": shutil.disk_usage(root).free,
    }
    _validate_headroom(result)
    return result


def _require_headroom(root, workers, rss=0):
    value = _headroom(root)
    if not _sufficient_headroom(value, workers, rss):
        raise Failure("headroom")
    return value


def _sufficient_headroom(value, workers, rss=0):
    required = workers * max(2 * GIB, rss * 2)
    return (
        value["effective_cpus"] >= workers
        and value["usable_memory_bytes"] >= required
        and value["disk_free_bytes"] >= 4 * GIB
    )


def _table(path, header):
    raw = Path(path).read_bytes()
    if not raw.endswith(b"\n") or len(raw) > 2 * 1024 * 1024 or b"\x00" in raw:
        raise ValueError("Malformed native table")
    rows = [line.split("\t") for line in raw.decode("utf-8").splitlines()]
    if (
        not rows
        or rows[0] != header
        or len(rows) < 2
        or any(
            len(row) != len(header) or any(not cell for cell in row) for row in rows[1:]
        )
    ):
        raise ValueError("Malformed native fields")
    return [dict(zip(header, row, strict=True)) for row in rows[1:]]


def _pairs(path):
    rows = _table(path, ["key", "value"])
    if len({row["key"] for row in rows}) != len(rows):
        raise ValueError("Duplicate native key")
    return {row["key"]: row["value"] for row in rows}


def _native_number(value, lower=0, upper=MAX_BYTES, integer=False):
    if not isinstance(value, str) or not re.fullmatch(
        r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", value
    ):
        raise ValueError("Invalid native number")
    parsed = float(value)
    _number(parsed, lower, upper)
    if integer and parsed != int(parsed):
        raise ValueError("Noninteger native number")
    return int(parsed) if integer else parsed


def _inventory(root):
    result, total = [], 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Output symlink refused")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Nonregular output refused")
        total += path.stat().st_size
        if len(result) >= 128 or total > 64 * 1024 * 1024:
            raise ValueError("Output limit exceeded")
        result.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    if not result:
        raise ValueError("Empty output inventory")
    return result


def _small_result(output, wall_seconds):
    inventory = _inventory(output)
    if {item["path"] for item in inventory} != SMALL_OUTPUTS:
        raise ValueError("Incomplete small-test output inventory")
    native = _pairs(output / "qualification.tsv")
    pins = {item["path"]: item["sha256"] for item in _sources()["files"]}
    expected = {
        "scope": "invented_inputs_native_qualification",
        "status": "passed",
        "features_per_study": "16",
        "discovery_samples": "12",
        "replication_samples": "12",
        "test_harness_denominator_override": "true",
        "rejected_before_fit": "46",
        "total_rejections": "58",
        "private_region_entry": "rejected",
        "R_version": "4.5.2",
        "limma_version": "3.66.0",
        "jsonlite_version": "2.0.0",
        "scientific_admission": "false",
        "actual_cohort_effects_fitted": "false",
    }
    expected.update(
        {name + "_sha256": pins[path] for name, path in SOURCE_NAMES.items()}
    )
    if native != expected:
        raise ValueError("Small qualification contract failed")
    peaks = []
    for role in ("discovery", "replication"):
        resources = _pairs(output / role / "resources.tsv")
        _keys(resources, {"scope", "peak_rss_kib", "source", "entry_elapsed_seconds"})
        if (
            resources["scope"] != "native_R_process"
            or resources["source"] != "Linux_proc_self_status_VmHWM"
        ):
            raise ValueError("Unexpected native resource scope")
        peaks.append(_native_number(resources["peak_rss_kib"], 1, integer=True) * 1024)
        _native_number(resources["entry_elapsed_seconds"], 0, REMOTE_SECONDS)
    return {
        "features": 16,
        "discovery_samples": 12,
        "replication_samples": 12,
        "pre_fit_rejections": 46,
        "total_rejections": 58,
        "wall_seconds": wall_seconds,
        "peak_process_rss_bytes": max(peaks),
        "receipt_sha256": sha256(output / "qualification.tsv"),
        "output_tree_sha256": _digest(inventory),
    }


def _scale_result(stage, output, wall_seconds):
    if {p.name for p in output.iterdir()} != {
        "receipt.tsv",
        "fit-summary.tsv",
        "input-hashes.tsv",
        "session-info.txt",
    }:
        raise ValueError("Unexpected scale output inventory")
    native = _pairs(output / "receipt.tsv")
    expected = {
        "status": "passed",
        "scope": "synthetic_only",
        "features": "408966",
        "samples": "22",
        "design_columns": "8",
        "primary_features": "388717",
        "sensitivity_features": "396817",
        "R_version": "4.5.2",
        "limma_version": "3.66.0",
        "scientific_admitted": "false",
        "official_owner_device_accepted": "false",
        "n1_frozen": "false",
        "independent_ebayes_oracle": "false",
    }
    pins = {item["path"]: item["sha256"] for item in _sources()["files"]}
    expected.update(
        {
            "consumer_sha256": pins["scripts/native_named_consumer.R"],
            "test_sha256": pins["scripts/tests/test_native_named_scale.R"],
        }
    )
    timings = (
        "generation_seconds",
        "read_seconds",
        "family_seconds",
        "elapsed_seconds",
    )
    _keys(
        native,
        set(expected) | set(timings) | {"manifest_sha256", "peak_process_rss_bytes"},
    )
    if any(native[key] != value for key, value in expected.items()):
        raise ValueError("Scale qualification contract failed")
    rows = _table(
        output / "fit-summary.tsv",
        [
            "family",
            "features",
            "effect_error",
            "ordinary_se_error",
            "df_error",
            "p_error",
            "bh_error",
            "ci_error",
            "elapsed_seconds",
        ],
    )
    if len(rows) != 2 or {r["family"] for r in rows} != {"primary", "sensitivity"}:
        raise ValueError("Unexpected fit families")
    errors = {}
    for row in rows:
        family = row["family"]
        if row["features"] != expected[family + "_features"]:
            raise ValueError("Incomplete analysis family")
        errors[family] = {
            field: _native_number(
                row[field],
                0,
                0 if field == "df_error" else 1e-12 if field == "bh_error" else 1e-10,
            )
            for field in (
                "effect_error",
                "ordinary_se_error",
                "df_error",
                "p_error",
                "bh_error",
                "ci_error",
            )
        }
        _native_number(row["elapsed_seconds"], 0, REMOTE_SECONDS)
    inputs = _table(output / "input-hashes.tsv", ["file", "bytes", "sha256"])
    if len(inputs) != 4 or {r["file"] for r in inputs} != {
        "features.tsv",
        "samples.tsv",
        "design.tsv",
        "M.tsv",
    }:
        raise ValueError("Unexpected scale input inventory")
    for row in inputs:
        _native_number(row["bytes"], 1, 1024 * 1024 * 1024, integer=True)
        _hash(row["sha256"])
    return {
        "stage": stage,
        "features": 408966,
        "samples": 22,
        "design_columns": 8,
        "primary_features": 388717,
        "sensitivity_features": 396817,
        "wall_seconds": wall_seconds,
        "timings": {
            name: _native_number(native[name], 0, REMOTE_SECONDS) for name in timings
        },
        "peak_process_rss_bytes": _native_number(
            native["peak_process_rss_bytes"], 1, integer=True
        ),
        "errors": errors,
        "receipt_sha256": sha256(output / "receipt.tsv"),
        "input_manifest_sha256": _hash(native["manifest_sha256"]),
        "output_tree_sha256": _digest(_inventory(output)),
    }


def _library_digest(library):
    if {p.name for p in library.iterdir()} != {"statmod", "limma", "jsonlite"}:
        raise ValueError("Unexpected package inventory")
    files, total = [], 0
    for path in sorted(library.rglob("*")):
        if path.is_symlink():
            raise ValueError("Package symlink refused")
        if path.is_dir():
            continue
        total += path.stat().st_size
        if not path.is_file() or len(files) >= 10000 or total > 64 * 1024 * 1024:
            raise ValueError("Package inventory exceeded")
        files.append(
            {
                "path": path.relative_to(library).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return _digest(files)


def _context(source, environment):
    _verify_sources(source)
    return {
        "source_manifest_sha256": sha256(BASE / "colab-r-sources.json"),
        "environment_manifest_sha256": sha256(BASE / "colab-r-environment.json"),
        "qualification_helper_sha256": sha256(BASE / "colab-r-qualification.py"),
        "environment_helper_sha256": sha256(BASE / "colab-r-environment.py"),
        "environment_explicit_sha256": sha256(BASE / "colab-r-linux-64.explicit"),
        "commands": COMMANDS,
        "versions": environment["versions"],
        "threads": THREADS,
        "rscript_sha256": sha256(Path(environment["rscript"]).resolve(strict=True)),
        "library_sha256": _library_digest(Path(environment["library"])),
    }


def _checkpoint(stage, output, context, checkpoint):
    value = {
        "schema_version": 1,
        "stage": stage,
        "context": context,
        "outputs": _inventory(output),
    }
    temporary = checkpoint.with_suffix(".partial")
    with temporary.open("xb") as stream:
        stream.write(_canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, checkpoint)
    temporary.unlink()


def _replay(stage, output, context, checkpoint):
    if checkpoint.is_symlink() or checkpoint.stat().st_size > 65536:
        raise ValueError("Invalid checkpoint")
    value = _json(checkpoint.read_bytes())
    expected = {
        "schema_version": 1,
        "stage": stage,
        "context": context,
        "outputs": _inventory(output),
    }
    if value != expected:
        raise ValueError("Checkpoint identity mismatch")
    return True


def _terminate(process):
    # The leader may already have exited while an owned descendant survives.
    # Always clean the isolated session's group, including after leader reap.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=2)


def _rss(pid):
    match = re.search(
        r"^VmRSS:\s+(\d+) kB$", _read(f"/proc/{pid}/status") or "", re.MULTILINE
    )
    return int(match[1]) * 1024 if match else 0


def _execute(commands, environment, logs, deadline, failure_stage):
    processes, streams, started, finished = [], [], [], {}
    overlap, sampled_peak, last = 0.0, 0, time.monotonic()
    previously_both_alive = False
    try:
        for stage, command in commands:
            stream = (logs / (stage + ".log")).open("xb")
            streams.append(stream)
            started.append(time.monotonic())
            processes.append(
                subprocess.Popen(
                    command,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    start_new_session=True,
                )
            )
        while True:
            now = time.monotonic()
            alive = [p.poll() is None for p in processes]
            both_alive = len(processes) == 2 and all(alive)
            if both_alive and previously_both_alive:
                overlap += now - last
            previously_both_alive = both_alive
            last = now
            sampled_peak = max(
                sampled_peak,
                sum(
                    _rss(p.pid)
                    for p, active in zip(processes, alive, strict=True)
                    if active
                ),
            )
            for i, process in enumerate(processes):
                if not alive[i] and i not in finished:
                    finished[i] = now
                if process.returncode not in (None, 0):
                    raise Failure(failure_stage, process.returncode)
                if streams[i].tell() > 2 * 1024 * 1024:
                    raise Failure(failure_stage)
            if not any(alive):
                break
            _remaining(deadline)
            time.sleep(min(0.1, _remaining(deadline)))
        return {
            "walls": [finished[i] - started[i] for i in range(len(processes))],
            "wall_seconds": max(finished.values()) - started[0],
            "overlap_seconds": overlap,
            "sampled_worker_rss_peak_bytes": sampled_peak,
        }
    finally:
        for process in processes:
            _terminate(process)
        for stream in streams:
            stream.close()


def _command(stage, root, environment):
    if stage not in COMMANDS:
        raise ValueError("Unknown fixed stage")
    output = root / "outputs" / stage
    if output.exists() or output.is_symlink():
        raise Failure("checkpoint")
    if stage != "small16":
        output.mkdir(mode=0o700)
    return [
        str(environment["rscript"])
        if item == "Rscript"
        else str(output)
        if item == "<stage-output>"
        else str(root / "source" / item)
        if item.startswith("scripts")
        else item
        for item in COMMANDS[stage]
    ]


def _blank_report(serial_only=False):
    return {
        "schema_version": 1,
        "kind": "native_r_synthetic_qualification",
        "scope": "serial_cpu_preflight" if serial_only else "colab_highmem_two_worker",
        "status": "failed",
        "failure_stage": "internal",
        "exit_code": None,
        "source_revision": REVISION,
        "source_manifest_sha256": sha256(BASE / "colab-r-sources.json"),
        "environment_manifest_sha256": sha256(BASE / "colab-r-environment.json"),
        "environment": None,
        "environment_elapsed_seconds": None,
        "environment_download_bytes": None,
        "rscript_sha256": None,
        "resources_before": None,
        "resources_parallel": None,
        "small16": None,
        "scale22_serial": None,
        "parallel22": None,
        "checkpoints": None,
        "qualified_workers": 0,
        "elapsed_seconds": 0.0,
        "scientific_admission": False,
        "actual_cohort_effects_fitted": False,
        "owner_device_accepted": False,
        "independent_ebayes_oracle": False,
    }


def _run(root, report, deadline, serial_only=False):
    source = root / "source"
    _fetch_sources(source, min(deadline, time.monotonic() + 60))
    report["resources_before"] = _require_headroom(root, 1)
    bootstrap = runpy.run_path(str(BASE / "colab-r-environment.py"))
    try:
        environment = bootstrap["prepare"](root / "environment")
        if (
            environment["versions"] != VERSIONS
            or environment["manifest_sha256"] != report["environment_manifest_sha256"]
        ):
            raise ValueError("Environment mismatch")
        report.update(
            environment=environment["versions"],
            environment_elapsed_seconds=environment["elapsed_seconds"],
            environment_download_bytes=environment["download_bytes"],
            rscript_sha256=sha256(Path(environment["rscript"]).resolve(strict=True)),
        )
    except Exception:
        raise Failure("environment") from None
    _remaining(deadline)
    for name in ("scratch", "outputs", "checkpoints", "logs"):
        (root / name).mkdir(mode=0o700)
    child_env = dict(environment["subprocess_env"])
    child_env.update(THREADS)
    child_env["TMPDIR"] = str(root / "scratch")
    context = _context(source, environment)
    for stage in STAGES[:2]:
        report["resources_before"] = _require_headroom(root, 1)
        command = _command(stage, root, environment)
        timing = _execute(
            [(stage, command)],
            child_env,
            root / "logs",
            min(deadline, time.monotonic() + (60 if stage == "small16" else 180)),
            stage,
        )
        output = root / "outputs" / stage
        try:
            result = (
                _small_result(output, timing["walls"][0])
                if stage == "small16"
                else _scale_result(stage, output, timing["walls"][0])
            )
            if _context(source, environment) != context:
                raise ValueError("Environment or source changed")
            _checkpoint(
                stage, output, context, root / "checkpoints" / (stage + ".json")
            )
        except Exception:
            raise Failure(stage) from None
        report[stage] = result
        if stage == "scale22_serial":
            report["qualified_workers"] = 1
    stages = STAGES[:2] if serial_only else STAGES
    if not serial_only:
        report["resources_parallel"] = _require_headroom(
            root, 2, report["scale22_serial"]["peak_process_rss_bytes"]
        )
        commands = [(stage, _command(stage, root, environment)) for stage in STAGES[2:]]
        timing = _execute(
            commands,
            child_env,
            root / "logs",
            min(deadline, time.monotonic() + 180),
            "parallel22",
        )
        try:
            if (
                timing["overlap_seconds"] <= 0
                or timing["sampled_worker_rss_peak_bytes"] <= 0
            ):
                raise ValueError("No measured concurrent execution")
            results = [
                _scale_result(stage, root / "outputs" / stage, wall)
                for stage, wall in zip(STAGES[2:], timing["walls"], strict=True)
            ]
            if _context(source, environment) != context:
                raise ValueError("Environment or source changed")
            for result in results:
                if (
                    result["input_manifest_sha256"]
                    != report["scale22_serial"]["input_manifest_sha256"]
                ):
                    raise ValueError("Different invented inputs")
                stage = result["stage"]
                _checkpoint(
                    stage,
                    root / "outputs" / stage,
                    context,
                    root / "checkpoints" / (stage + ".json"),
                )
            report["parallel22"] = {
                "workers": 2,
                "wall_seconds": timing["wall_seconds"],
                "overlap_seconds": timing["overlap_seconds"],
                "sampled_worker_rss_peak_bytes": timing[
                    "sampled_worker_rss_peak_bytes"
                ],
                "memory_measurement_scope": "sum_of_native_process_RSS_sampled_0.1s",
                "results": results,
            }
            report["qualified_workers"] = 2
        except Exception:
            raise Failure("parallel22") from None
    try:
        current_context = _context(source, environment)
        if current_context != context:
            raise ValueError("Changed checkpoint context")
        for stage in stages:
            _replay(
                stage,
                root / "outputs" / stage,
                current_context,
                root / "checkpoints" / (stage + ".json"),
            )
        target = root / "outputs" / "scale22_serial" / "receipt.tsv"
        original = target.read_bytes()
        try:
            target.write_bytes(original + b"invented_tamper\ttrue\n")
            try:
                _replay(
                    "scale22_serial",
                    target.parent,
                    current_context,
                    root / "checkpoints/scale22_serial.json",
                )
            except ValueError:
                tamper_rejected = True
            else:
                tamper_rejected = False
        finally:
            target.write_bytes(original)
        if not tamper_rejected or not _replay(
            "scale22_serial",
            target.parent,
            current_context,
            root / "checkpoints/scale22_serial.json",
        ):
            raise ValueError("Checkpoint control failed")
        report["checkpoints"] = {
            "completed_stages": len(stages),
            "replayed_stages": len(stages),
            "replay_executed_r_processes": 0,
            "tamper_rejected": True,
            "mid_fit_resume": False,
            "durable_restart_qualified": False,
        }
    except Exception:
        raise Failure("checkpoint") from None
    _remaining(deadline)
    report.update(status="passed", failure_stage=None, exit_code=None)


def _remote_entry(root, serial_only=False):
    started = time.monotonic()
    report = _blank_report(serial_only)
    try:
        _run(Path(root), report, started + REMOTE_SECONDS, serial_only)
    except Failure as failure:
        report.update(
            status="failed", failure_stage=failure.stage, exit_code=failure.exit_code
        )
    except Exception:
        report.update(status="failed", failure_stage="internal", exit_code=None)
    report["elapsed_seconds"] = time.monotonic() - started
    print(
        MARKER
        + json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False),
        flush=True,
    )
    return report


def remote_code():
    """Bundle only fixed reviewed helper/manifest bytes, never caller code/data."""
    names = (
        "colab-r-qualification.py",
        "colab-r-sources.json",
        "colab-r-environment.py",
        "colab-r-environment.json",
        "colab-r-linux-64.explicit",
    )
    bundle = {name: (BASE / name).read_text(encoding="utf-8") for name in names}
    if any(len(value.encode()) > 512000 for value in bundle.values()):
        raise ValueError("Bundled helper too large")
    return (
        "import pathlib, tempfile, runpy, json\n"
        + "_bundle = json.loads("
        + repr(json.dumps(bundle))
        + ")\n"
        + "_parent = pathlib.Path('/content') if pathlib.Path('/content').is_dir() else pathlib.Path.cwd()\n"
        + "_root = pathlib.Path(tempfile.mkdtemp(prefix='colab-r-qualification-', dir=_parent))\n"
        + "_program = _root / 'program'; _program.mkdir(mode=0o700)\n"
        + "for _name, _text in _bundle.items():\n    (_program / _name).write_text(_text, encoding='utf-8')\n"
        + "_result = runpy.run_path(str(_program / 'colab-r-qualification.py'))['_remote_entry'](_root)\n"
    )


def _validate_headroom(value):
    _keys(
        value,
        {
            "effective_cpus",
            "effective_memory_limit_bytes",
            "memory_available_bytes",
            "reserve_bytes",
            "usable_memory_bytes",
            "disk_free_bytes",
        },
    )
    _number(value["effective_cpus"], 0.000001, 4096)
    limit = _number(value["effective_memory_limit_bytes"], 1, integer=True)
    available = _number(value["memory_available_bytes"], 0, limit, integer=True)
    reserve = _number(value["reserve_bytes"], 1, integer=True)
    if reserve != max(2 * GIB, limit // 5) or value["usable_memory_bytes"] != max(
        0, available - reserve
    ):
        raise ValueError("Inconsistent resource headroom")
    _number(value["usable_memory_bytes"], 0, integer=True)
    _number(value["disk_free_bytes"], 0, integer=True)


def _validate_small(value):
    _keys(
        value,
        {
            "features",
            "discovery_samples",
            "replication_samples",
            "pre_fit_rejections",
            "total_rejections",
            "wall_seconds",
            "peak_process_rss_bytes",
            "receipt_sha256",
            "output_tree_sha256",
        },
    )
    for key, expected in {
        "features": 16,
        "discovery_samples": 12,
        "replication_samples": 12,
        "pre_fit_rejections": 46,
        "total_rejections": 58,
    }.items():
        if type(value[key]) is not int or value[key] != expected:
            raise ValueError("Invalid small-test result")
    _number(value["wall_seconds"], 0, REMOTE_SECONDS)
    _number(value["peak_process_rss_bytes"], 1, integer=True)
    _hash(value["receipt_sha256"])
    _hash(value["output_tree_sha256"])


def _validate_scale(value, stage):
    _keys(
        value,
        {
            "stage",
            "features",
            "samples",
            "design_columns",
            "primary_features",
            "sensitivity_features",
            "wall_seconds",
            "timings",
            "peak_process_rss_bytes",
            "errors",
            "receipt_sha256",
            "input_manifest_sha256",
            "output_tree_sha256",
        },
    )
    if value["stage"] != stage:
        raise ValueError("Unexpected scale stage")
    for key, expected in {
        "features": 408966,
        "samples": 22,
        "design_columns": 8,
        "primary_features": 388717,
        "sensitivity_features": 396817,
    }.items():
        if type(value[key]) is not int or value[key] != expected:
            raise ValueError("Invalid scale dimensions")
    _number(value["wall_seconds"], 0, REMOTE_SECONDS)
    _number(value["peak_process_rss_bytes"], 1, integer=True)
    for key in ("receipt_sha256", "input_manifest_sha256", "output_tree_sha256"):
        _hash(value[key])
    _keys(
        value["timings"],
        {"generation_seconds", "read_seconds", "family_seconds", "elapsed_seconds"},
    )
    for number in value["timings"].values():
        _number(number, 0, REMOTE_SECONDS)
    _keys(value["errors"], {"primary", "sensitivity"})
    for errors in value["errors"].values():
        _keys(
            errors,
            {
                "effect_error",
                "ordinary_se_error",
                "df_error",
                "p_error",
                "bh_error",
                "ci_error",
            },
        )
        for key, number in errors.items():
            _number(
                number,
                0,
                0 if key == "df_error" else 1e-12 if key == "bh_error" else 1e-10,
            )


def parse_outputs(outputs, *, serial_only=False):
    """Return only one bounded, fully validated public receipt from Jupyter."""
    if not isinstance(outputs, list) or len(outputs) > 64:
        raise ValueError("Invalid R outputs")
    chunks = []
    for output in outputs:
        if not isinstance(output, dict) or output.get("output_type") != "stream":
            raise ValueError("R remote execution error")
        if output.get("output_type") == "stream":
            if (
                output.get("name") != "stdout"
                or not isinstance(output.get("text"), str)
                or len(output["text"]) > 32768
            ):
                raise ValueError("Unexpected R stream")
            chunks.append(output["text"])
    stdout = "".join(chunks)
    lines = stdout.splitlines()
    if len(stdout) > 32768 or len(lines) != 1 or not lines[0].startswith(MARKER):
        raise ValueError("Missing, duplicate or noisy R receipt")
    value = _json(lines[0][len(MARKER) :])
    _keys(value, _blank_report(serial_only))
    if (
        type(value["schema_version"]) is not int
        or value["schema_version"] != 1
        or value["kind"] != "native_r_synthetic_qualification"
        or value["source_revision"] != REVISION
    ):
        raise ValueError("Unexpected R identity")
    if value["scope"] != (
        "serial_cpu_preflight" if serial_only else "colab_highmem_two_worker"
    ):
        raise ValueError("Unexpected R qualification scope")
    for key, path in (
        ("source_manifest_sha256", "colab-r-sources.json"),
        ("environment_manifest_sha256", "colab-r-environment.json"),
    ):
        if value[key] != sha256(BASE / path):
            raise ValueError("R manifest mismatch")
    if not isinstance(value["status"], str) or value["status"] not in {
        "passed",
        "failed",
    }:
        raise ValueError("Invalid R status")
    if (
        value["status"] == "passed"
        and (value["failure_stage"] is not None or value["exit_code"] is not None)
    ) or (
        value["status"] == "failed"
        and (
            not isinstance(value["failure_stage"], str)
            or value["failure_stage"] not in FAILURES
        )
    ):
        raise ValueError("Inconsistent R failure")
    if value["exit_code"] is not None:
        _number(value["exit_code"], -128, 255, integer=True)
        if value["exit_code"] == 0:
            raise ValueError("Zero failure exit")
    for key in (
        "scientific_admission",
        "actual_cohort_effects_fitted",
        "owner_device_accepted",
        "independent_ebayes_oracle",
    ):
        if value[key] is not False:
            raise ValueError("Unqualified scientific flag")
    _number(value["elapsed_seconds"], 0, 780)
    _number(value["qualified_workers"], 0, 2, integer=True)
    if value["environment"] is not None:
        if value["environment"] != VERSIONS:
            raise ValueError("Unexpected R environment")
        _number(value["environment_elapsed_seconds"], 0, 430)
        _number(value["environment_download_bytes"], 1, 2 * GIB, integer=True)
        if (
            value["environment_download_bytes"]
            != _json((BASE / "colab-r-environment.json").read_bytes())["download_bytes"]
        ):
            raise ValueError("Environment download size mismatch")
        _hash(value["rscript_sha256"])
    elif any(
        value[key] is not None
        for key in (
            "environment_elapsed_seconds",
            "environment_download_bytes",
            "rscript_sha256",
        )
    ):
        raise ValueError("Partial R environment")
    for key in ("resources_before", "resources_parallel"):
        if value[key] is not None:
            _validate_headroom(value[key])
    if value["small16"] is not None:
        _validate_small(value["small16"])
        if value["environment"] is None or value["resources_before"] is None:
            raise ValueError("Small test without environment")
        if not _sufficient_headroom(value["resources_before"], 1):
            raise ValueError("Insufficient serial resource evidence")
    if value["scale22_serial"] is not None:
        _validate_scale(value["scale22_serial"], "scale22_serial")
        if value["small16"] is None or value["qualified_workers"] < 1:
            raise ValueError("Scale test without small prerequisite")
    parallel = value["parallel22"]
    if serial_only and (
        parallel is not None or value["resources_parallel"] is not None
    ):
        raise ValueError("Parallel claim in serial CPU preflight")
    if parallel is not None:
        _keys(
            parallel,
            {
                "workers",
                "wall_seconds",
                "overlap_seconds",
                "sampled_worker_rss_peak_bytes",
                "memory_measurement_scope",
                "results",
            },
        )
        if (
            type(parallel["workers"]) is not int
            or parallel["workers"] != 2
            or value["qualified_workers"] != 2
            or value["scale22_serial"] is None
            or value["resources_parallel"] is None
        ):
            raise ValueError("Unqualified parallel claim")
        wall = _number(parallel["wall_seconds"], 0, REMOTE_SECONDS)
        _number(parallel["overlap_seconds"], 0.000001, wall)
        _number(parallel["sampled_worker_rss_peak_bytes"], 1, integer=True)
        if (
            parallel["memory_measurement_scope"]
            != "sum_of_native_process_RSS_sampled_0.1s"
            or not isinstance(parallel["results"], list)
            or len(parallel["results"]) != 2
        ):
            raise ValueError("Invalid parallel measurements")
        for stage, result in zip(STAGES[2:], parallel["results"], strict=True):
            _validate_scale(result, stage)
            if (
                result["input_manifest_sha256"]
                != value["scale22_serial"]["input_manifest_sha256"]
            ):
                raise ValueError("Parallel input mismatch")
        if not _sufficient_headroom(
            value["resources_parallel"],
            2,
            value["scale22_serial"]["peak_process_rss_bytes"],
        ):
            raise ValueError("Insufficient parallel resource evidence")
    elif value["qualified_workers"] == 2:
        raise ValueError("Missing parallel execution")
    if value["qualified_workers"] >= 1 and value["scale22_serial"] is None:
        raise ValueError("Missing serial execution")
    if value["checkpoints"] is not None:
        checkpoint = value["checkpoints"]
        expected = {
            "completed_stages": 2 if serial_only else 4,
            "replayed_stages": 2 if serial_only else 4,
            "replay_executed_r_processes": 0,
            "tamper_rejected": True,
            "mid_fit_resume": False,
            "durable_restart_qualified": False,
        }
        if (
            checkpoint != expected
            or any(
                type(checkpoint[key]) is not type(item)
                for key, item in expected.items()
            )
            or value["scale22_serial"] is None
            or (not serial_only and parallel is None)
        ):
            raise ValueError("Invalid checkpoint claim")
    required = (
        "environment",
        "resources_before",
        "small16",
        "scale22_serial",
        "checkpoints",
    ) + (() if serial_only else ("resources_parallel", "parallel22"))
    if value["status"] == "passed" and any(value[key] is None for key in required):
        raise ValueError("Incomplete qualification")
    return value


def main(argv=None):
    """Run the same fixed payload locally, with a fresh workdir and JSON receipt."""
    args = sys.argv[1:] if argv is None else argv
    serial_only = "--serial-only" in args
    args = [value for value in args if value != "--serial-only"]
    if len(args) != 2:
        raise SystemExit(
            "usage: colab-r-qualification.py [--serial-only] WORKDIR REPORT_PATH"
        )
    root, destination = (Path(value).absolute() for value in args)
    if (
        root.exists()
        or root.is_symlink()
        or destination.exists()
        or destination.is_symlink()
    ):
        raise SystemExit("Fresh qualification paths required")
    for parent in (root.parent, destination.parent):
        if not parent.is_dir() or parent.resolve() != parent:
            raise SystemExit("Existing canonical parent directories required")
    root.mkdir(mode=0o700)
    report = _remote_entry(root, serial_only)
    output = (
        MARKER
        + json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    parse_outputs(
        [{"output_type": "stream", "name": "stdout", "text": output}],
        serial_only=serial_only,
    )
    temporary = destination.with_suffix(destination.suffix + ".partial")
    with temporary.open("xb") as stream:
        stream.write(_canonical(report) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, destination)
    temporary.unlink()
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
