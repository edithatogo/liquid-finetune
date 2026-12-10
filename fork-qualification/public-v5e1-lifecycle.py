"""Fork-only public runtime lifecycle and opt-in device smoke; no training."""

import json
import os
from pathlib import Path
import re
import runpy
import sys
import time
import uuid
from urllib.parse import urlsplit

BASE = "https://colaboratory.googleapis.com"
REASONS = {
    "SERVICE_DISABLED",
    "USER_PROJECT_DENIED",
    "ACCESS_TOKEN_SCOPE_INSUFFICIENT",
    "BILLING_DISABLED",
    "CONSUMER_INVALID",
    "QUOTA_EXCEEDED",
    "RATE_LIMIT_EXCEEDED",
    "RESOURCE_USAGE_RESTRICTION_VIOLATED",
    "SERVICE_NOT_VISIBLE",
}


def mark(value):
    print("PUBLIC_LIFECYCLE=" + value, flush=True)


def name_for(run_id, attempt):
    if not re.fullmatch(r"[0-9]{1,20}", run_id) or attempt != "1":
        raise ValueError("Unapproved attempt")
    return f"runtimes/r-lft-{run_id}-{attempt}"


def call(session, method, path, **kwargs):
    response = session.request(
        method,
        BASE + path,
        timeout=60 if method == "POST" else 10,
        allow_redirects=False,
        **kwargs,
    )
    if type(response.status_code) is not int or not 100 <= response.status_code <= 599:
        raise ValueError("Invalid status")
    return response


def body(response):
    value = response.json()
    if not isinstance(value, dict):
        raise ValueError("Invalid object")
    return value


def error_reason(error):
    """Publish only fixed categories and explicitly allowlisted provider codes."""
    domain = status = reason = hint = "unknown"
    details = error.get("details", []) if isinstance(error, dict) else None
    if not isinstance(details, list) or any(not isinstance(d, dict) for d in details):
        status = "malformed"
    else:
        entries = [
            d
            for d in details
            if d.get("@type") == "type.googleapis.com/google.rpc.ErrorInfo"
        ]
        if not entries:
            status = "missing"
        elif len(entries) != 1:
            status = "ambiguous"
        else:
            entry = entries[0]
            provider, code = entry.get("domain"), entry.get("reason")
            if provider == "googleapis.com":
                domain = "googleapis"
            elif provider == "colaboratory.googleapis.com":
                domain = "colab"
            elif isinstance(provider, str) and provider:
                domain = "other"
            if (
                domain == "unknown"
                or not isinstance(code, str)
                or not re.fullmatch(r"[A-Z][A-Z0-9_]{1,61}[A-Z0-9]", code)
            ):
                status = "malformed"
            else:
                status = "unrecognized"
                if domain in ("googleapis", "colab"):
                    if code in REASONS or (domain == "colab" and code == "NO_RUNTIMES"):
                        status, reason = "recognized", code
                    # Lexical hints are not verified provider reason semantics.
                    words = set(code.split("_"))
                    hints = []
                    if words & {"CAPACITY", "STOCKOUT"}:
                        hints.append("capacity")
                    if "QUOTA" in words or {"RATE", "LIMIT"} <= words:
                        hints.append("quota")
                    if words & {"RUNTIME", "RUNTIMES"} and (
                        words & {"LIMIT", "MAX"} or {"TOO", "MANY"} <= words
                    ):
                        hints.append("runtime_limit")
                    hint = (
                        hints[0]
                        if len(hints) == 1
                        else "ambiguous"
                        if hints
                        else "unknown"
                    )
    for label, value in (
        ("ERROR_DOMAIN", domain),
        ("ERROR_INFO", status),
        ("REASON", reason),
        ("REASON_HINT", hint),
    ):
        print(f"PUBLIC_LIFECYCLE_{label}={value}", flush=True)


TARGETS = {
    "cpu": ("VARIANT_CPU", "NONE", "SHAPE_STANDARD"),
    "cpu-highmem": ("VARIANT_CPU", "NONE", "SHAPE_HIGHMEM"),
    "t4": ("VARIANT_GPU", "T4", "SHAPE_STANDARD"),
    "t4-highmem": ("VARIANT_GPU", "T4", "SHAPE_HIGHMEM"),
    "a100": ("VARIANT_GPU", "A100", "SHAPE_STANDARD"),
    "a100-highmem": ("VARIANT_GPU", "A100", "SHAPE_HIGHMEM"),
    "g4": ("VARIANT_GPU", "G4", "SHAPE_STANDARD"),
    "h100": ("VARIANT_GPU", "H100", "SHAPE_STANDARD"),
    "l4": ("VARIANT_GPU", "L4", "SHAPE_STANDARD"),
    "v5e1": ("VARIANT_TPU", "V5E1", "SHAPE_STANDARD"),
    "v6e1": ("VARIANT_TPU", "V6E1", "SHAPE_STANDARD"),
}
RESOURCE_MODES = {target + "-resources": target for target in TARGETS}
RESOURCE_SECONDS = 600
CLEANUP_SECONDS = 120
RESOURCE_CU_LIMIT = 5.0
R_MODE = "cpu-highmem-r-qualification"
R_PROBE_SECONDS = 900
R_REMOTE_SECONDS = 780
R_JOB_SECONDS = 1800
MODES = {
    "v5e1-public": ("v5e1", False),
    "cpu-public-smoke": ("cpu", True),
    "t4-public-smoke": ("t4", True),
    "a100-public-smoke": ("a100", True),
    "g4-public-smoke": ("g4", True),
    "l4-public-smoke": ("l4", True),
    "v5e1-public-smoke": ("v5e1", True),
    "v6e1-public-smoke": ("v6e1", True),
}


def spec_matches(spec, target):
    variant, accelerator, shape = TARGETS[target]
    return (
        isinstance(spec, dict)
        and spec.get("variant") == variant
        and str(spec.get("accelerator", "")).upper() == accelerator
        and spec.get("shape") == shape
    )


def metric(stage, start):
    print(f"PUBLIC_METRIC_SECONDS={stage}:{time.monotonic() - start:.2f}", flush=True)


def connection_for(runtime):
    """Return a validated connection only to the pinned kernel client."""
    connection = runtime["connectionInfo"]
    url, token = connection["url"], connection["token"]
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (
        parts.scheme != "https"
        or parts.port not in (None, 443)
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or not re.fullmatch(
            r"(?:[a-z0-9-]+\.)+colab\.dev|[a-z0-9-]+-colab\.googleusercontent\.com|colab\.research\.google\.com",
            host,
        )
        or not isinstance(token, str)
        or not token
        or len(token) > 16384
    ):
        raise ValueError("Unexpected runtime connection information")
    return url, token


def run_workload(runtime, target, sha, *, factory=None):
    """Use the pinned CLI's existing kernel client, never its allocating run command."""
    kernel = None
    start = time.monotonic()
    try:
        url, token = connection_for(runtime)
        if TARGETS[target][0] == "VARIANT_TPU":
            if not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError("Missing exact lock digest")
            # Reuse the already qualified hash-pinned native probe, not a new training loop.
            script = Path(__file__).with_name("colab-native-probe.py")
            code = (
                "import sys\nsys.argv = "
                + repr([script.name, target, sha])
                + "\n"
                + script.read_text()
            )
            marker = "TPU_PROBE_OK"
        else:
            device = "cuda" if TARGETS[target][0] == "VARIANT_GPU" else "cpu"
            model = (
                r"\bRTX PRO 6000\b"
                if target == "g4"
                else r"\b" + TARGETS[target][1] + r"\b"
            )
            code = (
                "import re\nimport torch\n"
                + (
                    "assert torch.cuda.is_available() and torch.cuda.device_count() == 1"
                    f" and re.search({model!r}, torch.cuda.get_device_name(0).upper())\n"
                    if device == "cuda"
                    else "assert not torch.cuda.is_available()\n"
                )
                + f"x = torch.ones((2, 2), device={device!r}, requires_grad=True)\n"
                + "(x @ x).sum().backward()\n"
                + f"assert x.grad.device.type == {device!r}\n"
                + "assert torch.allclose(x.grad.cpu(), torch.full((2, 2), 4.0))\n"
                + "print('COLAB_DEVICE_SMOKE_OK', flush=True)\n"
            )
            marker = "COLAB_DEVICE_SMOKE_OK"
        if factory is None:
            from colab_cli.runtime import ColabRuntime

            factory = ColabRuntime
        kernel = factory(url, token)
        mark("execution_started")
        outputs = kernel.execute_code(code, allow_stdin=False, timeout=180)
        if not isinstance(outputs, list) or not all(
            isinstance(o, dict) for o in outputs
        ):
            return False
        if any(o.get("output_type") == "error" for o in outputs):
            return False
        stdout = "".join(
            o.get("text", "")
            for o in outputs
            if o.get("output_type") == "stream"
            and o.get("name") == "stdout"
            and isinstance(o.get("text"), str)
        )
        if stdout.splitlines().count(marker) != 1:
            return False
        mark(target + "_smoke_passed")
        return True
    except Exception:
        return False
    finally:
        if kernel is not None:
            try:
                kernel.stop(shutdown_kernel=True)
            except Exception:
                pass  # exact VM release is verified separately
        metric("execution", start)


def resource_helpers():
    return runpy.run_path(str(Path(__file__).with_name("colab-resources.py")))


def read_usage(session):
    # The released CLI uses this same read-only, account-level endpoint.
    response = session.get(
        "https://colab.research.google.com/tun/m/ccu-info",
        params={"authuser": "0"},
        headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
        timeout=20,
        allow_redirects=False,
    )
    if response.status_code != 200:
        raise ValueError("Usage unavailable")
    # Mirror CLI 0.8.1's documented tunnel response framing. Never log it.
    raw = response.text
    if not isinstance(raw, str) or len(raw) > 262144:
        raise ValueError("Invalid usage response")
    raw = raw.removeprefix(")]}'\n")
    return resource_helpers()["parse_usage"](json.loads(raw))


def resource_budget(usage, *, before, native_r=False):
    """A monitored estimate, never a promise of a provider-enforced CU cap."""
    if usage["current_balance"] < RESOURCE_CU_LIMIT:
        raise ValueError("Insufficient balance for resource measurement")
    rate, count = usage["consumption_rate_hourly"], usage["assignments_count"]
    if before and (rate != 0 or count != 0):
        raise ValueError("Account already active")
    if not before and count not in (0, 1):
        raise ValueError("Concurrent account activity")
    # Include primary cleanup and its always-run retry in the conservative
    # rate estimate. Observations may lag; the separate wall limit remains.
    # R installation and whole-family tests use the complete bounded job
    # envelope, including legacy inventory, usage and cleanup tails.
    seconds = R_JOB_SECONDS if native_r else RESOURCE_SECONDS + 2 * CLEANUP_SECONDS
    estimate = rate * seconds / 3600
    if estimate > RESOURCE_CU_LIMIT:
        raise ValueError("Observed rate exceeds resource measurement budget")
    return {
        "observed_account_cu_per_hour": rate if rate > 0 else None,
        "estimated_cu_at_observed_rate": estimate if rate > 0 else None,
        "rate_observation": "observed" if rate > 0 else "pending",
    }


def run_resources(runtime, target, report, *, factory=None, native_r=False):
    """Measure hardware, then optionally run the fixed synthetic R consumer."""
    kernel = None
    start = time.monotonic()
    try:
        if native_r and target != "cpu-highmem":
            raise ValueError("R qualification requires the explicit CPU profile")
        url, token = connection_for(runtime)
        if factory is None:
            from colab_cli.runtime import ColabRuntime

            factory = ColabRuntime
        helper = resource_helpers()
        kernel = factory(url, token)
        outputs = kernel.execute_code(
            helper["remote_code"](), allow_stdin=False, timeout=60
        )
        measured = helper["parse_resource_outputs"](outputs)
        variant, accelerator, _ = TARGETS[target]
        if variant == "VARIANT_GPU" and (
            measured["gpu_probe"] != "available"
            or len(measured["gpus"]) != 1
            or measured["gpus"][0]["model"] != accelerator
        ):
            raise ValueError("Requested accelerator not measured")
        if variant == "VARIANT_CPU" and measured["gpus"]:
            raise ValueError("Unexpected GPU on CPU resource")
        report["resources"] = measured
        report["measurement_passed"] = True
        mark("resource_measurement_passed")
        if native_r:
            r_helper = runpy.run_path(
                str(Path(__file__).with_name("colab-r-qualification.py"))
            )
            mark("r_qualification_started")
            outputs = kernel.execute_code(
                r_helper["remote_code"](),
                allow_stdin=False,
                timeout=R_REMOTE_SECONDS,
            )
            result = r_helper["parse_outputs"](outputs)
            report["r_qualification"] = result
            report["r_qualification_passed"] = result["status"] == "passed"
            mark(
                "r_qualification_passed"
                if report["r_qualification_passed"]
                else "r_qualification_failed"
            )
            return report["r_qualification_passed"]
        return True
    except Exception:
        mark("r_qualification_failed" if native_r else "resource_measurement_failed")
        return False
    finally:
        if kernel is not None:
            try:
                kernel.stop(shutdown_kernel=True)
            except Exception:
                pass  # kernel closure is not VM release
        metric("execution", start)


def source_provenance(run_id, attempt, sha):
    if (
        not re.fullmatch(r"[1-9][0-9]{0,19}", run_id)
        or not re.fullmatch(r"[1-9][0-9]{0,5}", attempt)
        or not re.fullmatch(r"[0-9a-f]{40}", sha)
    ):
        raise ValueError("Invalid source provenance")
    return {
        "repository": "edithatogo/liquid-finetune",
        "source_commit": sha,
        "run_id": int(run_id),
        "run_attempt": int(attempt),
        "colab_cli_version": "0.8.1",
    }


def resource_report(target, source=None):
    variant, accelerator, shape = TARGETS[target]
    return {
        "schema_version": 1,
        "source": source,
        "kind": "resource_measurement",
        "profile": target,
        "runtime_spec": {
            "variant": variant,
            "accelerator": accelerator,
            "shape": shape,
        },
        "limits": {
            "probe_seconds": RESOURCE_SECONDS,
            "cleanup_seconds_per_attempt": CLEANUP_SECONDS,
            "monitored_cu_limit": RESOURCE_CU_LIMIT,
            "provider_enforced_cu_cap": False,
            "parallel_runtimes": 1,
        },
        "measurement_passed": False,
        "public_cleanup_verified": False,
        "cleanup_verified": False,
        "release_verified": False,
        "resources": None,
        "maximum_concurrency": None,
        "scientific_execution_qualified": False,
    }


def resource_request(
    session,
    journal,
    run_id,
    attempt,
    target,
    report_path,
    source=None,
    *,
    native_r=False,
):
    if native_r and target != "cpu-highmem":
        raise ValueError("R qualification requires the explicit CPU profile")
    report = resource_report(target, source)
    if native_r:
        report["kind"] = "r_qualification"
        report["limits"].update(
            probe_seconds=R_PROBE_SECONDS,
            remote_seconds=R_REMOTE_SECONDS,
            job_seconds=R_JOB_SECONDS,
            monitored_rate_window_seconds=R_JOB_SECONDS,
        )
        report["r_qualification"] = None
        report["r_qualification_passed"] = False
    save(report_path, report)

    def budget_before_create():
        resource_budget(read_usage(session), before=True, native_r=native_r)
        mark("resource_budget_passed")

    def workload(runtime, selected):
        try:
            report["budget_observation"] = resource_budget(
                read_usage(session), before=False, native_r=native_r
            )
            save(report_path, report)
        except Exception:
            mark("resource_budget_refused")
            return False
        result = (
            run_resources(runtime, selected, report, native_r=True)
            if native_r
            else run_resources(runtime, selected, report)
        )
        save(report_path, report)
        return result

    return probe(
        session,
        journal,
        run_id,
        attempt,
        target=target,
        workload=workload,
        before_create=budget_before_create,
    )


def record_resource_cleanup(journal, report_path, ok):
    if report_path is not None and report_path.is_file():
        report = json.loads(report_path.read_text())
        if report.get("kind") in ("resource_measurement", "r_qualification"):
            # Cleanup can settle a pending operation into a verified owned
            # runtime before deleting it. Read its final journal state.
            owned = json.loads(journal.read_text()).get("phase") == "owned"
            report["public_cleanup_verified"] = ok
            report["owned_runtime_release_verified"] = ok and owned
            save(report_path, report)


def empty_inventory(session):
    response = call(session, "GET", "/v1beta/runtimes")
    if response.status_code != 200:
        raise ValueError("Inventory unavailable")
    data = body(response)
    values = data.get("runtimes", [])
    if (
        not isinstance(values, list)
        or data.get("nextPageToken")
        or set(data) - {"runtimes", "nextPageToken"}
    ):
        raise ValueError("Invalid inventory")
    return not values


def get_runtime(session, name):
    response = call(session, "GET", "/v1beta/" + name)
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise ValueError("Runtime lookup failed")
    return body(response)


def matches(runtime, name, target="v5e1"):
    return (
        isinstance(runtime, dict)
        and runtime.get("name") == name
        and spec_matches(runtime.get("runtimeSpec"), target)
    )


def save(journal, state):
    tmp = journal.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(journal)


def settle(session, journal, state, operation, polls, delay):
    for i in range(polls + 1):
        name = operation.get("name")
        if not isinstance(name, str) or not re.fullmatch(
            r"operations/(?:[A-Za-z0-9_-][A-Za-z0-9._~-]*/)*[A-Za-z0-9_-][A-Za-z0-9._~-]*",
            name,
        ):
            raise ValueError("Invalid operation identity")
        if state.get("operation") not in (None, name):
            raise ValueError("Operation identity changed")
        state.update(operation=name, phase="pending")
        save(journal, state)
        done = operation.get("done", False)
        if type(done) is not bool:
            raise ValueError("Invalid operation state")
        if done:
            error = operation.get("error")
            if isinstance(error, dict) and "response" not in operation:
                code = error.get("code")
                if type(code) is int and 1 <= code <= 16:
                    print(f"PUBLIC_LIFECYCLE_RPC={code}", flush=True)
                    error_reason(error)
                    state["phase"] = (
                        "conflict"
                        if code == 6
                        else "refused"
                        if code in (3, 7, 8, 9, 16)
                        else "ambiguous"
                    )
                    save(journal, state)
                return False
            if "error" in operation or not matches(
                operation.get("response"), state["runtime"], state.get("target", "v5e1")
            ):
                state["phase"] = "ambiguous"
                save(journal, state)
                return False
            state["phase"] = "owned"
            save(journal, state)
            mark("operation_succeeded")
            return True
        if "error" in operation or "response" in operation:
            raise ValueError("Invalid pending operation")
        if i == polls:
            mark("operation_pending")
            return False
        time.sleep(delay)
        response = call(session, "GET", "/v1/" + name)
        if response.status_code != 200:
            raise ValueError("Operation lookup failed")
        operation = body(response)
    return False


def probe(
    session,
    journal,
    run_id,
    attempt,
    *,
    target="v5e1",
    workload=None,
    before_create=None,
    polls=48,
    delay=5,
):
    try:
        name = name_for(run_id, attempt)
        if target not in TARGETS:
            raise ValueError("Unapproved target")
        if (
            journal.exists()
            or not empty_inventory(session)
            or get_runtime(session, name) is not None
        ):
            mark("precondition_refused")
            return False
        mark("public_inventory_empty")
        response = call(session, "GET", "/v1beta/runtimespecs")
        if response.status_code != 200:
            raise ValueError("Eligibility unavailable")
        specs = body(response).get("runtimeSpecs")
        if not isinstance(specs, list):
            raise ValueError("Invalid specs")
        eligible = [
            s["key"]
            for s in specs
            if isinstance(s, dict)
            and spec_matches(s.get("key"), target)
            and s.get("eligible") is True
        ]
        if len(eligible) != 1:
            mark("precondition_refused")
            return False
        mark(target + "_eligible")
        if before_create is not None:
            before_create()
        state = {
            "runtime": name,
            "request_id": str(uuid.uuid4()),
            "operation": None,
            "phase": "submitted",
            "target": target,
        }
        with journal.open("x") as handle:
            json.dump(state, handle)
        start = time.monotonic()
        mark("create_requested")
        response = call(
            session,
            "POST",
            "/v1beta/runtimes",
            params={"runtimeId": name.split("/")[1], "requestId": state["request_id"]},
            json={
                "runtimeSpec": {
                    k: eligible[0][k] for k in ("variant", "accelerator", "shape")
                }
            },
        )
        print(f"PUBLIC_LIFECYCLE_HTTP={response.status_code}", flush=True)
        if response.status_code not in (200, 201, 202):
            if response.status_code == 409:
                state["phase"] = "conflict"
            elif response.status_code in (400, 401, 403, 404, 412, 429):
                state["phase"] = "refused"
            save(journal, state)
            error_reason(body(response).get("error", {}))
            return False
        if not settle(session, journal, state, body(response), polls, delay):
            return False
        runtime = get_runtime(session, name)
        if not matches(runtime, name, target):
            return False
        mark("runtime_verified")
        metric("provision", start)
        if workload is not None and not workload(runtime, target):
            mark("execution_failed")
            return False
        return True
    except Exception:
        mark("probe_failed_closed")
        return False


def cleanup(session, journal, run_id, attempt, *, polls=3, delay=5):
    try:
        name = name_for(run_id, attempt)
        start = time.monotonic()
        state = json.loads(journal.read_text())
        target = state.get("target", "v5e1")
        if target not in TARGETS:
            raise ValueError("Unapproved target")
        if state["runtime"] != name or uuid.UUID(state["request_id"]).version != 4:
            raise ValueError("Invalid journal identity")
        if state["phase"] == "pending":
            operation = state["operation"]
            if not isinstance(operation, str) or not re.fullmatch(
                r"operations/(?:[A-Za-z0-9_-][A-Za-z0-9._~-]*/)*[A-Za-z0-9_-][A-Za-z0-9._~-]*",
                operation,
            ):
                raise ValueError("Invalid operation identity")
            response = call(session, "GET", "/v1/" + operation)
            if response.status_code != 200:
                raise ValueError("Operation lookup failed")
            settle(session, journal, state, body(response), polls, delay)
        if state["phase"] == "refused":
            if get_runtime(session, name) is None and empty_inventory(session):
                mark("refusal_no_runtime_observed")
                return True
        elif state["phase"] == "owned":
            runtime = get_runtime(session, name)
            if runtime is not None:
                if not matches(runtime, name, target):
                    raise ValueError("Ownership mismatch")
                mark("delete_requested")
                response = call(
                    session,
                    "DELETE",
                    "/v1beta/" + name,
                    params={"allowMissing": "true"},
                )
                print(
                    f"PUBLIC_LIFECYCLE_DELETE_HTTP={response.status_code}", flush=True
                )
                if response.status_code not in (200, 204):
                    raise ValueError("Delete failed")
            if get_runtime(session, name) is None and empty_inventory(session):
                mark("public_release_verified")
                metric("release", start)
                return True
    except Exception:
        pass
    mark("release_unverified")
    return False


if __name__ == "__main__":
    # Existing dependency, never replay a create after an auth refresh/redirect.
    from colab_cli.auth import AuthProvider, get_credentials
    from google.auth.transport.requests import AuthorizedSession
    from requests.adapters import HTTPAdapter

    with AuthorizedSession(
        get_credentials(provider=AuthProvider.ADC).credentials, max_refresh_attempts=0
    ) as session:
        session.mount("https://", HTTPAdapter(max_retries=0))
        if not session.credentials.quota_project_id:
            mark("precondition_refused")
            sys.exit(1)
        action, journal, run_id, attempt, *options = sys.argv[1:]
        if action == "discover":
            report = resource_helpers()["discover"](session)
            report["kind"] = "resource_discovery"
            report["source"] = source_provenance(
                run_id, attempt, os.environ.get("GITHUB_SHA", "")
            )
            save(Path(options[2]), report)
            mark("resource_discovery_passed")
            ok = True
        elif action == "probe":
            mode, sha, *extra = options
            if mode in RESOURCE_MODES or mode == R_MODE:
                ok = resource_request(
                    session,
                    Path(journal),
                    run_id,
                    attempt,
                    "cpu-highmem" if mode == R_MODE else RESOURCE_MODES[mode],
                    Path(extra[0]),
                    source_provenance(
                        run_id, attempt, os.environ.get("GITHUB_SHA", "")
                    ),
                    native_r=mode == R_MODE,
                )
            else:
                target, smoke = MODES[mode]
                workload = (
                    (lambda runtime, selected: run_workload(runtime, selected, sha))
                    if smoke
                    else None
                )
                ok = probe(
                    session,
                    Path(journal),
                    run_id,
                    attempt,
                    target=target,
                    workload=workload,
                )
        elif action == "cleanup":
            ok = cleanup(session, Path(journal), run_id, attempt)
            report_path = Path(options[2]) if len(options) == 3 else None
            record_resource_cleanup(Path(journal), report_path, ok)
        else:
            raise SystemExit(1)
        sys.exit(0 if ok else 1)
