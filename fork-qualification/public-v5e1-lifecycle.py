"""Fork-only, single public V5E1 lifecycle diagnostic; no kernel or training."""
import json
from pathlib import Path
import re
import sys
import time
import uuid

BASE = "https://colaboratory.googleapis.com"
REASONS = {"SERVICE_DISABLED", "USER_PROJECT_DENIED", "ACCESS_TOKEN_SCOPE_INSUFFICIENT",
           "BILLING_DISABLED", "CONSUMER_INVALID", "QUOTA_EXCEEDED", "RATE_LIMIT_EXCEEDED",
           "RESOURCE_USAGE_RESTRICTION_VIOLATED", "SERVICE_NOT_VISIBLE"}


def mark(value):
    print("PUBLIC_LIFECYCLE=" + value, flush=True)


def name_for(run_id, attempt):
    if not re.fullmatch(r"[0-9]{1,20}", run_id) or attempt != "1":
        raise ValueError("Unapproved attempt")
    return f"runtimes/r-lft-{run_id}-{attempt}"


def call(session, method, path, **kwargs):
    response = session.request(method, BASE + path, timeout=60 if method == "POST" else 10,
                               allow_redirects=False, **kwargs)
    if type(response.status_code) is not int or not 100 <= response.status_code <= 599:
        raise ValueError("Invalid status")
    return response


def body(response):
    value = response.json()
    if not isinstance(value, dict):
        raise ValueError("Invalid object")
    return value


def error_reason(error):
    details = error.get("details", [])
    if not isinstance(details, list):
        return
    reasons = {d["reason"] for d in details if isinstance(d, dict)
               and d.get("@type") == "type.googleapis.com/google.rpc.ErrorInfo"
               and d.get("domain") == "googleapis.com" and isinstance(d.get("reason"), str)}
    print("PUBLIC_LIFECYCLE_REASON=" + (next(iter(reasons)) if len(reasons) == 1 and reasons <= REASONS else "unknown"),
          flush=True)


def v5e1(spec):
    return isinstance(spec, dict) and spec.get("variant") == "VARIANT_TPU" and (
        str(spec.get("accelerator", "")).upper() == "V5E1" and spec.get("shape") == "SHAPE_STANDARD")


def empty_inventory(session):
    response = call(session, "GET", "/v1beta/runtimes")
    if response.status_code != 200:
        raise ValueError("Inventory unavailable")
    data = body(response)
    values = data.get("runtimes", [])
    if not isinstance(values, list) or data.get("nextPageToken") or set(data) - {"runtimes", "nextPageToken"}:
        raise ValueError("Invalid inventory")
    return not values


def get_runtime(session, name):
    response = call(session, "GET", "/v1beta/" + name)
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise ValueError("Runtime lookup failed")
    return body(response)


def matches(runtime, name):
    return isinstance(runtime, dict) and runtime.get("name") == name and v5e1(runtime.get("runtimeSpec"))


def save(journal, state):
    tmp = journal.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(journal)


def settle(session, journal, state, operation, polls, delay):
    for i in range(polls + 1):
        name = operation.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"operations/(?:[A-Za-z0-9_-][A-Za-z0-9._~-]*/)*[A-Za-z0-9_-][A-Za-z0-9._~-]*", name):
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
                    state["phase"] = "conflict" if code == 6 else "refused" if code in (3, 7, 8, 9, 16) else "ambiguous"
                    save(journal, state)
                return False
            if "error" in operation or not matches(operation.get("response"), state["runtime"]):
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


def probe(session, journal, run_id, attempt, *, polls=48, delay=5):
    try:
        name = name_for(run_id, attempt)
        if journal.exists() or not empty_inventory(session) or get_runtime(session, name) is not None:
            mark("precondition_refused")
            return False
        mark("public_inventory_empty")
        response = call(session, "GET", "/v1beta/runtimespecs")
        if response.status_code != 200:
            raise ValueError("Eligibility unavailable")
        specs = body(response).get("runtimeSpecs")
        if not isinstance(specs, list):
            raise ValueError("Invalid specs")
        eligible = [s["key"] for s in specs if isinstance(s, dict)
                    and v5e1(s.get("key")) and s.get("eligible") is True]
        if len(eligible) != 1:
            mark("precondition_refused")
            return False
        mark("v5e1_eligible")
        state = {"runtime": name, "request_id": str(uuid.uuid4()), "operation": None, "phase": "submitted"}
        with journal.open("x") as handle:
            json.dump(state, handle)
        mark("create_requested")
        response = call(session, "POST", "/v1beta/runtimes",
                        params={"runtimeId": name.split("/")[1], "requestId": state["request_id"]},
                        json={"runtimeSpec": {k: eligible[0][k] for k in ("variant", "accelerator", "shape")}})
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
        if not matches(get_runtime(session, name), name):
            return False
        mark("runtime_verified")
        return True
    except Exception:
        mark("probe_failed_closed")
        return False


def cleanup(session, journal, run_id, attempt, *, polls=3, delay=5):
    try:
        name = name_for(run_id, attempt)
        state = json.loads(journal.read_text())
        if state["runtime"] != name or uuid.UUID(state["request_id"]).version != 4:
            raise ValueError("Invalid journal identity")
        if state["phase"] == "pending":
            operation = state["operation"]
            if not isinstance(operation, str) or not re.fullmatch(r"operations/(?:[A-Za-z0-9_-][A-Za-z0-9._~-]*/)*[A-Za-z0-9_-][A-Za-z0-9._~-]*", operation):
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
                if not matches(runtime, name):
                    raise ValueError("Ownership mismatch")
                mark("delete_requested")
                response = call(session, "DELETE", "/v1beta/" + name, params={"allowMissing": "true"})
                print(f"PUBLIC_LIFECYCLE_DELETE_HTTP={response.status_code}", flush=True)
                if response.status_code not in (200, 204):
                    raise ValueError("Delete failed")
            if get_runtime(session, name) is None and empty_inventory(session):
                mark("public_release_verified")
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

    with AuthorizedSession(get_credentials(provider=AuthProvider.ADC).credentials,
                           max_refresh_attempts=0) as session:
        session.mount("https://", HTTPAdapter(max_retries=0))
        if not session.credentials.quota_project_id:
            mark("precondition_refused")
            sys.exit(1)
        action, journal, run_id, attempt = sys.argv[1:]
        fn = {"probe": probe, "cleanup": cleanup}[action]
        sys.exit(0 if fn(session, Path(journal), run_id, attempt) else 1)
