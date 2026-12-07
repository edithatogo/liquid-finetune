"""Fork-only public runtime lifecycle and opt-in device smoke; no training."""

import json
from pathlib import Path
import re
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
    "cpu": ("VARIANT_CPU", "NONE"),
    "t4": ("VARIANT_GPU", "T4"),
    "a100": ("VARIANT_GPU", "A100"),
    "g4": ("VARIANT_GPU", "G4"),
    "l4": ("VARIANT_GPU", "L4"),
    "v5e1": ("VARIANT_TPU", "V5E1"),
    "v6e1": ("VARIANT_TPU", "V6E1"),
}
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
    variant, accelerator = TARGETS[target]
    return (
        isinstance(spec, dict)
        and spec.get("variant") == variant
        and str(spec.get("accelerator", "")).upper() == accelerator
        and spec.get("shape") == "SHAPE_STANDARD"
    )


def metric(stage, start):
    print(f"PUBLIC_METRIC_SECONDS={stage}:{time.monotonic() - start:.2f}", flush=True)


def run_workload(runtime, target, sha, *, factory=None):
    """Use the pinned CLI's existing kernel client, never its allocating run command."""
    kernel = None
    start = time.monotonic()
    try:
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
        if action == "probe":
            mode, sha = options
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
        else:
            raise SystemExit(1)
        sys.exit(0 if ok else 1)
