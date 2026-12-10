"""Read-only Colab discovery and bounded, identity-free runtime measurements.

This module imports no authentication or third-party library. A caller supplies
an authenticated HTTP session and owns all allocation, budget and cleanup logic.
Eligibility is not live capacity; these APIs expose no maximum concurrency or
Google One Ultra monthly grant. ``parse_usage`` returns PRIVATE gate data: never
serialize its result in an artifact. Use ``public_usage`` for an allowlisted view.
"""

import inspect
import json
import math
import textwrap

BASE = "https://colaboratory.googleapis.com"
MARKER = "COLAB_RESOURCE_JSON="
ACCELERATORS = {
    "VARIANT_CPU": frozenset({"NONE"}),
    "VARIANT_GPU": frozenset({"T4", "L4", "A100", "H100", "G4"}),
    "VARIANT_TPU": frozenset({"V5E1", "V6E1"}),
}
SHAPES = frozenset({"SHAPE_STANDARD", "SHAPE_HIGHMEM"})
TIERS = frozenset(
    {"SUBSCRIPTION_TIER_FREE", "SUBSCRIPTION_TIER_PRO", "SUBSCRIPTION_TIER_PRO_PLUS"}
)
MAX_BYTES = 1 << 56


def _get(session, path):
    """Read a fixed provider endpoint without following credential redirects."""
    try:
        response = session.request(
            "GET", BASE + path, timeout=10, allow_redirects=False
        )
        if type(response.status_code) is not int or response.status_code != 200:
            raise ValueError("Colab discovery HTTP failure")
        value = response.json()
    except Exception:
        raise ValueError("Colab discovery response unavailable") from None
    if not isinstance(value, dict):
        raise ValueError("Colab discovery object required")
    return value


def discover(session):
    """Return fixed-enum specs and tier, without identities or account balance.

    Unknown provider fields are omitted. Unknown future specs are counted and
    omitted, never selected. Malformed and duplicate recognized specs fail closed.
    """
    payload = _get(session, "/v1beta/runtimespecs")
    specs = payload.get("runtimeSpecs", [])
    if not isinstance(specs, list) or len(specs) > 128:
        raise ValueError("Invalid runtime specifications")
    recognized, seen, unsupported = [], set(), 0
    for entry in specs:
        if not isinstance(entry, dict) or not isinstance(entry.get("key"), dict):
            raise ValueError("Invalid runtime specification")
        eligibility = entry.get("eligible", False)
        if type(eligibility) is not bool:
            raise ValueError("Invalid runtime eligibility")
        key = entry["key"]
        variant, accelerator, shape = (
            key.get("variant"),
            key.get("accelerator"),
            key.get("shape"),
        )
        if any(not isinstance(v, str) for v in (variant, accelerator, shape)):
            raise ValueError("Invalid runtime key")
        if (
            variant not in ACCELERATORS
            or accelerator not in ACCELERATORS[variant]
            or shape not in SHAPES
        ):
            unsupported += 1
            continue
        identity = variant, accelerator, shape
        if identity in seen:
            raise ValueError("Duplicate runtime specification")
        seen.add(identity)
        recognized.append(
            {
                "variant": variant,
                "accelerator": accelerator,
                "shape": shape,
                "eligible": eligibility,
            }
        )
    subscription = _get(session, "/v1beta/subscription")
    tier = subscription.get("tier")
    # Never print a provider-supplied unknown string or infer an Ultra plan.
    tier = tier if isinstance(tier, str) and tier in TIERS else "UNKNOWN"
    return {
        "schema_version": 1,
        "runtime_specs": sorted(
            recognized,
            key=lambda item: (item["variant"], item["accelerator"], item["shape"]),
        ),
        "subscription_tier": tier,
        "unsupported_spec_count": unsupported,
        "capacity_verified": False,
        "maximum_concurrency": None,
    }


def _number(value, lower, upper, *, integer=False):
    if type(value) not in ((int,) if integer else (int, float)):
        raise ValueError("Invalid numeric resource field")
    if not lower <= value <= upper or not math.isfinite(value):
        raise ValueError("Resource field outside accepted bounds")
    return value


def parse_usage(raw):
    """Validate PRIVATE account-level CU data from the CLI ccu-info endpoint."""
    if not isinstance(raw, dict):
        raise ValueError("Invalid usage object")
    # Additional provider fields are deliberately ignored, never propagated.
    return {
        "current_balance": float(_number(raw.get("currentBalance"), 0, 1_000_000_000)),
        "consumption_rate_hourly": float(
            _number(raw.get("consumptionRateHourly"), 0, 1_000_000)
        ),
        "assignments_count": _number(
            raw.get("assignmentsCount"), 0, 10_000, integer=True
        ),
    }


def public_usage(usage):
    """Publish account rate and balance class, never the exact balance.

    Zero is an observed account reading, not proof that a runtime costs zero.
    The caller must not treat this account rate as runtime-attributed billing.
    """
    validated = parse_usage(
        {
            "currentBalance": usage.get("current_balance"),
            "consumptionRateHourly": usage.get("consumption_rate_hourly"),
            "assignmentsCount": usage.get("assignments_count"),
        }
    )
    return {
        "balance_class": "positive" if validated["current_balance"] > 0 else "empty",
        "observed_account_cu_per_hour": validated["consumption_rate_hourly"],
        "active_assignments": validated["assignments_count"],
    }


def _remote_probe():
    """Executed remotely; all dependencies and readings are standard-library."""
    import json
    import os
    from pathlib import Path
    import re
    import shutil
    import subprocess

    def read(path):
        try:
            return Path(path).read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            return None

    def hierarchy_candidates(controller):
        # Include mounted roots and visible ancestors of this process's group.
        # The paths are used privately and never included in the result.
        roots = [Path("/sys/fs/cgroup")]
        if controller != "v2":
            roots = [Path("/sys/fs/cgroup") / controller]
            if controller == "cpu":
                roots.append(Path("/sys/fs/cgroup/cpu,cpuacct"))
        candidates = set(roots)
        for line in (read("/proc/self/cgroup") or "").splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            controllers = parts[1].split(",")
            if not (
                (controller == "v2" and parts[0] == "0" and not parts[1])
                or controller in controllers
            ):
                continue
            relative = Path(parts[2].lstrip("/"))
            if ".." in relative.parts:
                continue
            for root in roots:
                path = root / relative
                while path != root and root in path.parents:
                    candidates.add(path)
                    path = path.parent
        return candidates

    quotas, limits = [], []
    for directory in hierarchy_candidates("v2"):
        cpu = (read(directory / "cpu.max") or "").split()
        if len(cpu) == 2 and cpu[0].isdigit() and cpu[1].isdigit():
            quota, period = map(int, cpu)
            if quota > 0 and period > 0:
                quotas.append(quota / period)
        memory = read(directory / "memory.max")
        if memory and memory.isdigit() and 0 < int(memory) < (1 << 60):
            limits.append(int(memory))
    for directory in hierarchy_candidates("cpu"):
        quota = read(directory / "cpu.cfs_quota_us")
        period = read(directory / "cpu.cfs_period_us")
        if (
            quota
            and period
            and quota.isdigit()
            and period.isdigit()
            and int(quota) > 0
            and int(period) > 0
        ):
            quotas.append(int(quota) / int(period))
    for directory in hierarchy_candidates("memory"):
        value = read(directory / "memory.limit_in_bytes")
        # v1 uses a near-LONG_MAX sentinel for unlimited; it is not real RAM.
        if value and value.isdigit() and 0 < int(value) < (1 << 60):
            limits.append(int(value))

    cpu_count = os.cpu_count()
    try:
        affinity_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity_count = None
    cpu_quota = min(quotas) if quotas else None
    effective_cpu = min(
        value for value in (cpu_count, affinity_count, cpu_quota) if value is not None
    )
    mem = re.search(
        r"^MemTotal:\s+([0-9]+)\s+kB$", read("/proc/meminfo") or "", re.MULTILINE
    )
    if mem is None:
        raise RuntimeError("Resource memory measurement unavailable")
    memory_total = int(mem[1]) * 1024
    memory_limit = min(limits) if limits else None
    disk = shutil.disk_usage("/content" if Path("/content").is_dir() else "/")

    gpus, gpu_probe = [], "unavailable"
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if completed.returncode == 0 and len(completed.stdout) <= 16384:
            rows = completed.stdout.strip().splitlines()
            if not 1 <= len(rows) <= 16:
                raise ValueError("Invalid GPU count")
            for row in rows:
                name, memory = row.rsplit(",", 1)
                if not memory.strip().isdigit():
                    raise ValueError("Invalid GPU memory")
                model = "UNKNOWN"
                for label, pattern in (
                    ("G4", r"\bRTX PRO 6000\b"),
                    ("H100", r"\bH100\b"),
                    ("A100", r"\bA100\b"),
                    ("L4", r"\bL4\b"),
                    ("T4", r"\bT4\b"),
                ):
                    if re.search(pattern, name.upper()):
                        model = label
                        break
                gpus.append(
                    {
                        "model": model,
                        "memory_total_bytes": int(memory.strip()) * (1 << 20),
                    }
                )
            gpu_probe = "available"
    except (OSError, UnicodeError, ValueError, subprocess.TimeoutExpired):
        gpus = []

    result = {
        "schema_version": 1,
        "cpu_count": cpu_count,
        "cpu_affinity_count": affinity_count,
        "cpu_quota_cores": cpu_quota,
        "cpu_effective_cores": effective_cpu,
        "memory_total_bytes": memory_total,
        "memory_cgroup_limit_bytes": memory_limit,
        "memory_effective_limit_bytes": min(memory_total, memory_limit)
        if memory_limit is not None
        else memory_total,
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "gpu_probe": gpu_probe,
        "gpus": gpus,
    }
    print(
        "COLAB_RESOURCE_JSON="
        + json.dumps(result, allow_nan=False, separators=(",", ":")),
        flush=True,
    )


def remote_code():
    """Return a standalone standard-library probe for one existing runtime."""
    return textwrap.dedent(inspect.getsource(_remote_probe)) + "\n_remote_probe()\n"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate resource field")
        result[key] = value
    return result


def parse_resource_outputs(outputs):
    """Accept one bounded stdout JSON receipt from Jupyter execution outputs."""
    if not isinstance(outputs, list) or len(outputs) > 64:
        raise ValueError("Invalid resource outputs")
    chunks = []
    for output in outputs:
        if not isinstance(output, dict) or output.get("output_type") == "error":
            raise ValueError("Resource probe failed")
        if output.get("output_type") == "stream" and output.get("name") == "stdout":
            value = output.get("text")
            if not isinstance(value, str) or len(value) > 65536:
                raise ValueError("Invalid resource stdout")
            chunks.append(value)
    stdout = "".join(chunks)
    if len(stdout) > 65536:
        raise ValueError("Resource output too large")
    matches = [
        line[len(MARKER) :] for line in stdout.splitlines() if line.startswith(MARKER)
    ]
    if len(matches) != 1 or len(matches[0]) > 16384:
        raise ValueError("Missing or duplicate resource receipt")
    try:
        value = json.loads(matches[0], object_pairs_hook=_unique_object)
    except (ValueError, TypeError, RecursionError):
        raise ValueError("Invalid resource JSON") from None
    expected = {
        "schema_version",
        "cpu_count",
        "cpu_affinity_count",
        "cpu_quota_cores",
        "cpu_effective_cores",
        "memory_total_bytes",
        "memory_cgroup_limit_bytes",
        "memory_effective_limit_bytes",
        "disk_total_bytes",
        "disk_free_bytes",
        "gpu_probe",
        "gpus",
    }
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("Unexpected resource fields")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("Unsupported resource schema")
    cpu = _number(value["cpu_count"], 1, 4096, integer=True)
    affinity = value["cpu_affinity_count"]
    if affinity is not None:
        _number(affinity, 1, 4096, integer=True)
    quota = value["cpu_quota_cores"]
    if quota is not None:
        _number(quota, 0.000001, 4096)
    effective = _number(value["cpu_effective_cores"], 0.000001, 4096)
    if effective != min(v for v in (cpu, affinity, quota) if v is not None):
        raise ValueError("Inconsistent effective CPU")
    memory = _number(value["memory_total_bytes"], 1, MAX_BYTES, integer=True)
    limit = value["memory_cgroup_limit_bytes"]
    if limit is not None:
        _number(limit, 1, MAX_BYTES, integer=True)
    effective_memory = _number(
        value["memory_effective_limit_bytes"], 1, MAX_BYTES, integer=True
    )
    if effective_memory != (min(memory, limit) if limit is not None else memory):
        raise ValueError("Inconsistent effective memory")
    disk = _number(value["disk_total_bytes"], 1, MAX_BYTES, integer=True)
    _number(value["disk_free_bytes"], 0, disk, integer=True)
    gpus = value["gpus"]
    if not isinstance(gpus, list) or len(gpus) > 16:
        raise ValueError("Invalid GPU measurement")
    if value["gpu_probe"] not in ("available", "unavailable") or bool(gpus) != (
        value["gpu_probe"] == "available"
    ):
        raise ValueError("Inconsistent GPU measurement")
    for gpu in gpus:
        if not isinstance(gpu, dict) or set(gpu) != {"model", "memory_total_bytes"}:
            raise ValueError("Unexpected GPU fields")
        if gpu["model"] not in ("T4", "L4", "A100", "H100", "G4", "UNKNOWN"):
            raise ValueError("Unexpected GPU model")
        _number(gpu["memory_total_bytes"], 1, MAX_BYTES, integer=True)
    return value
