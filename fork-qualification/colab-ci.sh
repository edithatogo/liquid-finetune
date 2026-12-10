#!/usr/bin/env bash
# Protected, fork-only Colab request; never emit raw credential or session output.
set -euo pipefail
umask 077
work="$RUNNER_TEMP/colab.$GITHUB_RUN_ID.$GITHUB_RUN_ATTEMPT"
session="lft-gh-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"

credentials() {
  mkdir -p "$work/home"
  chmod 700 "$work" "$work/home"
  export HOME="$work/home"
  export GOOGLE_APPLICATION_CREDENTIALS="$work/adc.json"
  printf '%s' "$COLAB_ADC_JSON" > "$GOOGLE_APPLICATION_CREDENTIALS"
  unset COLAB_ADC_JSON
  cli=(colab --auth=adc --config "$work/sessions.json")
}

# Reuse the pinned CLI's existing usage query. Raw account values stay private.
usage_snapshot() {
  local phase=$1 rc=0 parse_rc=0
  timeout 60s "${cli[@]}" usage > "$work/usage-$phase.log" 2>&1 || rc=$?
  if (( rc != 0 )); then
    : > "$work/usage-$phase.log"
  fi
  python - "$work" "$phase" "${MODE:-}" 2>"$work/usage-parse-$phase.log" <<'PY' || parse_rc=$?
from decimal import Decimal
import pathlib
import re
import sys

work, phase, mode = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]

def read_usage(which):
    path = work / f"usage-{which}.log"
    if not path.is_file():
        return None
    lines = path.read_text(errors="replace").splitlines()
    values = []
    for prefix, pattern in (
        ("Current balance:", r"Current balance: ([0-9]{1,12}\.[0-9]{2}) compute units"),
        ("Usage rate:", r"Usage rate: ([0-9]{1,12}\.[0-9]{2})/hr"),
        ("Active assignments:", r"Active assignments: ([0-9]{1,9})"),
    ):
        candidates = [line for line in lines if line.startswith(prefix)]
        match = re.fullmatch(pattern, candidates[0]) if len(candidates) == 1 else None
        if match is None:
            return None
        values.append(Decimal(match[1]))
    return tuple(values)

usage = read_usage(phase)
balance = rate = assignments = "unknown"
if usage is not None:
    balance = "positive" if usage[0] > 0 else "zero"
    rate = "idle" if usage[1] == 0 else "nonzero"
    assignments = "empty" if usage[2] == 0 else "nonempty"
print(f"Colab compute units balance {phase}={balance}")
print(f"Colab usage rate {phase}={rate}")
print(f"Colab usage assignments {phase}={assignments}")
if phase == "after":
    before = read_usage("before")
    # A net account change is not attributable usage; suppress exact balance
    # inference at zero and any comparison with ongoing account activity.
    comparable = (before is not None and usage is not None and
                  before[0] > 0 and usage[0] > 0 and
                  before[1:] == usage[1:] == (0, 0))
    debit = format(before[0] - usage[0], ".2f") if comparable else "unknown"
    print(f"Colab account net debit={debit}")
elif mode.endswith("-resources") or mode in ("cpu-highmem-r-qualification", "v5e1", "v6e1", "v5e1-train", "v5e1-public", "cpu-public-smoke", "t4-public-smoke", "a100-public-smoke", "g4-public-smoke", "l4-public-smoke", "v5e1-public-smoke", "v6e1-public-smoke"):
    if (balance, rate, assignments) != ("positive", "idle", "empty"):
        print("::error::Colab compute-unit budget gate not met; no allocation.")
        sys.exit(2)
PY
  if (( parse_rc != 0 )); then
    if (( parse_rc != 2 )); then
      printf '%s\n' "Colab compute units balance $phase=unknown" \
        "Colab usage rate $phase=unknown" "Colab usage assignments $phase=unknown"
      if [[ "$phase" == after ]]; then echo "Colab account net debit=unknown"; fi
    fi
    return "$parse_rc"
  fi
  return "$rc"
}

# Use the same pinned CLI client's read-only assignment API, not the CLI's
# local session cache. Only endpoint IDs are saved privately; never proxy tokens.
inventory() {
  if ! timeout 60s python - "$1" > "$work/inventory.log" 2>&1 <<'PY'
import json
import pathlib
import sys
from colab_cli.auth import AuthProvider
from colab_cli.common import state

state.auth_provider = AuthProvider.ADC
endpoints = [a.endpoint for a in state.client.list_assignments()]
if not all(isinstance(e, str) and e for e in endpoints):
    raise ValueError("Invalid endpoint inventory")
pathlib.Path(sys.argv[1]).write_text(json.dumps(sorted(set(endpoints))))
PY
  then
    echo "::error::Colab server inventory check failed; no unverified allocation." >&2
    return 1
  fi
}

report_unknown_allocation() {
  if inventory "$work/after.json"; then
    if count=$(python - "$work/before.json" "$work/after.json" 2>"$work/inventory-compare.log" <<'PY'
import json
import pathlib
import sys

before, after = (set(json.loads(pathlib.Path(p).read_text())) for p in sys.argv[1:])
print(len(after - before))
PY
    ); then
      echo "New active runtimes observed=$count"
    fi
  fi
  # Even zero new endpoints is only a point-in-time observation, not proof
  # that a timed-out allocation was never created or has been released.
}

# Emit only fixed diagnostics; raw CLI logs may contain credentials, proxy
# URLs, endpoints or traceback details. Never print or upload them.
report_probe() {
  local rc=$1 stage
  echo "Colab probe exit=$rc"
  if [[ "$rc" == 124 || "$rc" == 137 ]]; then
    echo "Colab diagnostic=wall_timeout_or_kill"
  elif grep -Fq 'Allocation refused (precondition failed)' "$work/probe.log"; then
    echo "Colab diagnostic=allocation_precondition"
  elif grep -Eq 'Allocation request for .* timed out\.' "$work/probe.log"; then
    echo "Colab diagnostic=allocation_timeout"
  elif grep -Fq 'Backend rejected accelerator' "$work/probe.log"; then
    echo "Colab diagnostic=accelerator_rejected"
  elif grep -Eq 'Backend returned HTTP (502|503|504) while allocating' "$work/probe.log"; then
    echo "Colab diagnostic=allocation_backend_unavailable"
    for status in 502 503 504; do
      if grep -Fq "Backend returned HTTP $status while allocating" "$work/probe.log"; then
        echo "Colab allocation HTTP status=$status"
      fi
    done
  elif grep -Fq '[colab] Session READY (' "$work/probe.log"; then
    echo "Colab diagnostic=session_ready"
  else
    echo "Colab diagnostic=unclassified"
  fi
  for stage in remote_started lock_verified venv_created dependencies_installed device_check_started device_check_passed training_started; do
    if grep -Fxq "TPU_PROBE_STAGE=$stage" "$work/probe.log"; then
      echo "TPU_PROBE_STAGE=$stage"
    fi
  done
  # Public output is limited to fixed experiment markers and a source line.
  grep -Ex 'TINY_LFM3_STAGE=(setup|imports|device_check|model_download|data_load|(lora|full)_(fresh|resume)_(args|init|train|gradient_check|step_done|verify|save)|(lora|full)_(reload|parity|inference|passed)|lora_resume_adapter_cpu_staging)' "$work/probe.log" || true
  grep -Ex 'TINY_LFM3_ERROR=(AssertionError|RuntimeError|NotImplementedError|ValueError|TypeError|AttributeError|ImportError|ModuleNotFoundError|OSError|ConnectionError|TimeoutError|KeyError|IndexError|HTTPError|HfHubHTTPError|RepositoryNotFoundError|LocalEntryNotFoundError|EntryNotFoundError|OutOfMemoryError|SafetensorError|Other)' "$work/probe.log" || true
  grep -Ex 'TINY_LFM3_ERROR_CATEGORY=(unsupported_operation|device_mismatch|out_of_memory|dependency_import|download_or_network|assertion|adapter_device_unsupported|other)' "$work/probe.log" || true
  grep -Ex 'TINY_LFM3_LINE=[1-9][0-9]{0,3}' "$work/probe.log" || true
  grep -Ex 'TINY_LFM3_CHILD=(script_written|script_write_failed|relay_setup_failed|launch_started|launched|launch_failed|receipt_invalid)' "$work/probe.log" || true
  grep -Ex 'TINY_LFM3_CHILD_EXIT=-?[0-9]{1,3}' "$work/probe.log" || true
  grep -Fx 'TINY_LFM3_RNG=tpu_serialized_replay_passed' "$work/probe.log" || true
  grep -Ex 'LIQUID_ADMISSION_STAGE=(source|environment|device|launcher)' "$work/probe.log" || true
  python fork-qualification/tiny-lfm3-control.py diagnostics "$work/probe.log" 2>/dev/null || true
}

# Recover only our allocation endpoint from the pinned CLI's existing receipt.
# Never stop another session or treat an empty/failed session listing as proof.
release() {
  local endpoint
  if ! endpoint=$(python - "$HOME/.config/colab-cli/history/$session.jsonl" "$work/sessions.json" "$session" 2>"$work/receipt.log" <<'PY'
import json
import pathlib
import sys

history, store, name = map(str, sys.argv[1:])
endpoints = set()
if pathlib.Path(history).exists():
    for line in pathlib.Path(history).read_text().splitlines():
        event = json.loads(line)
        if event.get("event_type") == "session_created":
            endpoints.add(event["endpoint"])
if pathlib.Path(store).exists() and pathlib.Path(store).stat().st_size:
    entry = json.loads(pathlib.Path(store).read_text()).get(name)
    if entry:
        endpoints.add(entry["endpoint"])
if len(endpoints) != 1 or not all(isinstance(e, str) and e for e in endpoints):
    raise SystemExit(1)
print(endpoints.pop())
PY
  ); then
    report_unknown_allocation
    echo "::error::Allocation endpoint unknown; inspect Colab active runtimes."
    return 1
  fi
  # CLI 0.8.1 can report success after unassignment fails; verify via the
  # client's list_assignments directly, which propagates authentication errors.
  timeout 60s "${cli[@]}" stop -s "$endpoint" > "$work/stop.log" 2>&1 || true
  if ! timeout 60s python - "$endpoint" > "$work/release.log" 2>&1 <<'PY'
import sys
from colab_cli.auth import AuthProvider
from colab_cli.common import state

state.auth_provider = AuthProvider.ADC
if any(a.endpoint == sys.argv[1] for a in state.client.list_assignments()):
    raise SystemExit(1)
PY
  then
    echo "::error::Could not confirm TPU release; inspect Colab active runtimes."
    return 1
  fi
  rm -f "$work/allocation-attempted"
  echo "Colab allocation release verified."
}

# Fixed public workloads share one exact owned runtime and its cleanup journal.
public_lifecycle() {
  local action=$1 limit=120s rc=0
  if [[ "$action" == probe ]]; then
    limit=10m
    if [[ "${MODE:-}" == cpu-highmem-r-qualification ]]; then limit=15m; fi
  fi
  timeout --kill-after=10s "$limit" python fork-qualification/public-v5e1-lifecycle.py \
    "$action" "$work/public-lifecycle.json" "$GITHUB_RUN_ID" "$GITHUB_RUN_ATTEMPT" "${MODE:-}" "${REQUIREMENTS_SHA:-}" "$RUNNER_TEMP/colab-resource-report.json" \
    > "$work/public-$action.log" 2>&1 || rc=$?
  grep -Ex 'PUBLIC_LIFECYCLE=(resource_discovery_passed|resource_measurement_passed|resource_measurement_failed|resource_budget_passed|resource_budget_refused|cpu-highmem_eligible|t4-highmem_eligible|a100-highmem_eligible|h100_eligible|precondition_refused|public_inventory_empty|cpu_eligible|t4_eligible|a100_eligible|g4_eligible|l4_eligible|v5e1_eligible|v6e1_eligible|execution_started|execution_failed|cpu_smoke_passed|t4_smoke_passed|a100_smoke_passed|g4_smoke_passed|l4_smoke_passed|v5e1_smoke_passed|v6e1_smoke_passed|create_requested|operation_pending|operation_succeeded|runtime_verified|probe_failed_closed|refusal_no_runtime_observed|delete_requested|public_release_verified|release_unverified)|PUBLIC_LIFECYCLE_(HTTP|DELETE_HTTP)=[1-5][0-9]{2}|PUBLIC_LIFECYCLE_RPC=([1-9]|1[0-6])|PUBLIC_LIFECYCLE_REASON=(NO_RUNTIMES|SERVICE_DISABLED|USER_PROJECT_DENIED|ACCESS_TOKEN_SCOPE_INSUFFICIENT|BILLING_DISABLED|CONSUMER_INVALID|QUOTA_EXCEEDED|RATE_LIMIT_EXCEEDED|RESOURCE_USAGE_RESTRICTION_VIOLATED|SERVICE_NOT_VISIBLE|unknown)|PUBLIC_LIFECYCLE_ERROR_DOMAIN=(googleapis|colab|other|unknown)|PUBLIC_LIFECYCLE_ERROR_INFO=(recognized|unrecognized|missing|malformed|ambiguous)|PUBLIC_LIFECYCLE_REASON_HINT=(capacity|quota|runtime_limit|ambiguous|unknown)|PUBLIC_METRIC_SECONDS=(provision|execution|release):[0-9]{1,5}\.[0-9]{2}' "$work/public-$action.log" || true
  grep -Ex 'PUBLIC_LIFECYCLE=r_qualification_(started|passed|failed)' "$work/public-$action.log" || true
  if [[ "$action" == cleanup && "$rc" == 0 ]]; then
    if ! inventory "$work/public-after-legacy.json" ||
       ! python -c 'import json,sys; assert json.load(open(sys.argv[1])) == []' "$work/public-after-legacy.json" >/dev/null 2>&1; then
      echo "::error::Public lifecycle cleanup: legacy inventory not verified empty."
      return 1
    fi
    echo "PUBLIC_LIFECYCLE=legacy_inventory_empty_after"
    # Only the combined public and legacy verification receives a full receipt.
    python - "$RUNNER_TEMP/colab-resource-report.json" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
if path.is_file():
    report = json.loads(path.read_text())
    if report.get("kind") in ("resource_measurement", "r_qualification"):
        report["cleanup_verified"] = report.get("public_cleanup_verified") is True
        report["release_verified"] = (
            report["cleanup_verified"] and report.get("owned_runtime_release_verified") is True
        )
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report))
        temporary.replace(path)
PY
    rm -f "$work/public-lifecycle.json"
  fi
  return "$rc"
}

if [[ ${1:-} == cleanup ]]; then
  # Always-run fallback for interruption or unsuccessful primary cleanup.
  if [[ ! -f "$work/allocation-attempted" && ! -f "$work/usage-pending" && ! -f "$work/public-lifecycle.json" ]]; then
    rm -rf -- "$work"
    exit 0
  fi
  credentials
  trap 'rm -rf -- "$work"' EXIT
  cleanup_rc=0
  if [[ -f "$work/public-lifecycle.json" ]]; then
    public_lifecycle cleanup || cleanup_rc=$?
  fi
  if [[ -f "$work/allocation-attempted" ]]; then
    release || cleanup_rc=$?
  fi
  if [[ -f "$work/usage-pending" ]]; then
    usage_snapshot after || true
  fi
  exit "$cleanup_rc"
fi

case "$MODE" in
  auth|resource-discovery) ;;
  release-one)
    if [[ "$GITHUB_RUN_ATTEMPT" != 1 ]]; then
      echo "::error::Single-runtime release cannot be rerun."
      exit 1
    fi ;;

  cpu-highmem-r-qualification|v5e1|v6e1|v5e1-train|v5e1-public|cpu-public-smoke|t4-public-smoke|a100-public-smoke|g4-public-smoke|l4-public-smoke|v5e1-public-smoke|v6e1-public-smoke|cpu-resources|cpu-highmem-resources|t4-resources|t4-highmem-resources|a100-resources|a100-highmem-resources|g4-resources|h100-resources|l4-resources|v5e1-resources|v6e1-resources)
    if [[ "$GITHUB_RUN_ATTEMPT" != 1 ]]; then
      echo "::error::Hardware allocation requests cannot be rerun."
      exit 1
    fi
    if [[ "$COLAB_ALLOW_TPU" != true ]]; then
      echo "::error::TPU allocation disabled; owner approval required."
      exit 1
    fi ;;
  *) echo "::error::Invalid protected request"; exit 1 ;;
esac
if [[ -z "$COLAB_ADC_JSON" ]]; then
  echo "::error::Set COLAB_ADC_JSON in the protected colab-tpu environment."
  exit 1
fi
credentials
finish() {
  rc=$?
  trap - EXIT INT TERM
  if [[ -f "$work/public-lifecycle.json" ]] && ! public_lifecycle cleanup; then
    rm -f "$GOOGLE_APPLICATION_CREDENTIALS"
    exit 1
  fi
  if [[ -f "$work/allocation-attempted" ]]; then
    if ! release; then
      # Preserve private runtime receipts for the always-run fallback only.
      rm -f "$GOOGLE_APPLICATION_CREDENTIALS"
      exit 1
    fi
  fi
  if [[ -f "$work/usage-pending" ]]; then
    usage_snapshot after || true
    rm -f "$work/usage-pending"
  fi
  rm -rf -- "$work"
  exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if ! python -c 'import json,os; d=json.load(open(os.environ["GOOGLE_APPLICATION_CREDENTIALS"])); assert d.get("type")=="authorized_user" and all(d.get(k) for k in ("refresh_token","client_id","client_secret"))' > /dev/null 2>&1; then
  echo "::error::Invalid user ADC JSON."
  exit 1
fi
if ! timeout 60s "${cli[@]}" whoami > "$work/identity.log" 2>&1; then
  echo "::error::Google ADC identity check failed."
  exit 1
fi
if ! usage_snapshot before; then
  echo "::error::Colab account usage API or compute-unit budget check failed."
  exit 1
fi
echo "Colab authentication passed (no allocation)."
inventory "$work/before.json" || exit 1
active=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$work/before.json")
echo "Active Colab runtimes=$active"
if [[ "$MODE" == resource-discovery ]]; then
  public_lifecycle discover
  exit 0
fi
if [[ "$MODE" == auth ]]; then
  # Existing CLI read-only dual-API GET probe; never expose its raw output.
  api_rc=0
  timeout 60s "${cli[@]}" test-public-api > "$work/api-access.log" 2>&1 || api_rc=$?
  python - "$work/api-access.log" "$api_rc" <<'PY'
import pathlib
import sys

lines = pathlib.Path(sys.argv[1]).read_text(errors="replace").splitlines() if sys.argv[2] == "0" else []
for name, prefix in (
    ("public", "Public API (colaboratory.googleapis.com): "),
    ("tunnel", "Tunnel API (colab.research.google.com):   "),
):
    values = [line[len(prefix):] for line in lines if line.startswith(prefix)]
    status = values[0].lower() if len(values) == 1 and values[0] in ("OK", "FAILED") else "unknown"
    print(f"Colab {name} API access={status}")
PY
  # Use the existing authorized session for documented, read-only GETs.
  # Keep the actual scope list, quota-project identifier and response private.
  if ! timeout 60s python - "$work/identity.log" > "$work/public-specs.log" 2>&1 <<'PY'
import pathlib
import runpy
import sys
from colab_cli.auth import AuthProvider
from colab_cli.common import state

lifecycle = runpy.run_path("fork-qualification/public-v5e1-lifecycle.py")
lines = pathlib.Path(sys.argv[1]).read_text(errors="replace").splitlines()
scope = "unknown"
if "Scopes:" in lines or "Scopes:        <none>" in lines:
    prefix = "  - https://www.googleapis.com/auth/colaboratory"
    scope = "full" if prefix in lines else "readonly" if prefix + ".readonly" in lines else "missing"
quota = http = reason = public_inventory = "unknown"
eligibility = dict.fromkeys(("v5e1", "v6e1", "t4", "a100", "l4", "g4"), "unknown")
session = None
try:
    state.auth_provider = AuthProvider.ADC
    session = state.client.session
    quota = "present" if session.credentials.quota_project_id else "absent"
    response = session.get("https://colaboratory.googleapis.com/v1beta/runtimespecs",
                           timeout=20, allow_redirects=False)
    http = response.status_code if 100 <= response.status_code <= 599 else "unknown"
    if http == 200:
        reason = "none"
        specs = response.json().get("runtimeSpecs", [])
        if isinstance(specs, list) and all(isinstance(s, dict) and isinstance(s.get("key"), dict)
                                           for s in specs):
            for target in eligibility:
                matches = [s for s in specs if lifecycle["spec_matches"](s["key"], target)]
                if not matches:
                    eligibility[target] = "not_listed"
                elif len(matches) == 1 and type(matches[0].get("eligible")) is bool:
                    eligibility[target] = "eligible" if matches[0]["eligible"] else "ineligible"
    elif isinstance(http, int):
        allowed = {"ACCESS_TOKEN_SCOPE_INSUFFICIENT", "SERVICE_DISABLED", "USER_PROJECT_DENIED",
                   "CONSUMER_INVALID", "BILLING_DISABLED", "ACCESS_TOKEN_EXPIRED",
                   "API_KEY_SERVICE_BLOCKED", "RESOURCE_USAGE_RESTRICTION_VIOLATED",
                   "RATE_LIMIT_EXCEEDED", "QUOTA_EXCEEDED", "SERVICE_NOT_VISIBLE"}
        reasons = {d.get("reason") for d in response.json().get("error", {}).get("details", [])
                   if isinstance(d, dict) and d.get("@type") == "type.googleapis.com/google.rpc.ErrorInfo"
                   and d.get("domain") == "googleapis.com" and isinstance(d.get("reason"), str)}
        if len(reasons) == 1 and reasons <= allowed:
            reason = reasons.pop()
except (Exception, SystemExit):
    pass  # optional diagnostic; unobserved values remain unknown
if session is not None:
    try:
        public_inventory = "empty" if lifecycle["empty_inventory"](session) else "nonempty"
    except (Exception, SystemExit):
        pass  # a failed, incomplete or malformed list is not an empty inventory
print(f"Colab granted scope={scope}")
print(f"Colab quota project={quota}")
print(f"Colab runtime specs HTTP={http}")
print(f"Colab runtime specs reason={reason}")
for target, status in eligibility.items():
    print(f"Colab {target} standard eligibility={status}")
print(f"Colab public inventory={public_inventory}")
PY
  then
    printf '%s\n' 'Colab granted scope=unknown' 'Colab quota project=unknown' \
      'Colab runtime specs HTTP=unknown' 'Colab runtime specs reason=unknown' \
      'Colab v5e1 standard eligibility=unknown' 'Colab t4 standard eligibility=unknown' \
      'Colab a100 standard eligibility=unknown' 'Colab l4 standard eligibility=unknown' \
      'Colab v6e1 standard eligibility=unknown' 'Colab g4 standard eligibility=unknown' 'Colab public inventory=unknown'
  else
    grep -Ex 'Colab granted scope=(full|readonly|missing|unknown)|Colab quota project=(present|absent|unknown)|Colab runtime specs HTTP=([1-5][0-9]{2}|unknown)|Colab runtime specs reason=(none|unknown|ACCESS_TOKEN_SCOPE_INSUFFICIENT|SERVICE_DISABLED|USER_PROJECT_DENIED|CONSUMER_INVALID|BILLING_DISABLED|ACCESS_TOKEN_EXPIRED|API_KEY_SERVICE_BLOCKED|RESOURCE_USAGE_RESTRICTION_VIOLATED|RATE_LIMIT_EXCEEDED|QUOTA_EXCEEDED|SERVICE_NOT_VISIBLE)|Colab (v5e1|v6e1|t4|a100|l4|g4) standard eligibility=(eligible|ineligible|not_listed|unknown)|Colab public inventory=(empty|nonempty|unknown)' "$work/public-specs.log"
  fi
  exit 0
fi
if [[ "$MODE" == release-one ]]; then
  # Explicit owner-authorized cleanup; no allocation or stop-all.
  if [[ "$active" == 0 ]]; then
    echo "No active runtime; nothing terminated."
    exit 0
  fi
  if [[ "$active" != 1 ]]; then
    echo "::error::Expected exactly one active runtime; nothing terminated."
    exit 1
  fi
  if ! COLAB_CLI_REQUEST_TIMEOUT=30 timeout 120s python - "$work/before.json" > "$work/single-release.log" 2>&1 <<'PY'
import json
import pathlib
import sys
from colab_cli.auth import AuthProvider
from colab_cli.common import state

state.auth_provider = AuthProvider.ADC
expected = json.loads(pathlib.Path(sys.argv[1]).read_text())
# Fresh, non-deduplicated inventory must contain exactly the same endpoint.
current = [a.endpoint for a in state.client.list_assignments()]
if len(expected) != 1 or current != expected:
    raise SystemExit(1)
state.client.unassign(expected[0])
# No success receipt until the server confirms an empty inventory.
if state.client.list_assignments():
    raise SystemExit(1)
PY
  then
    echo "::error::Single runtime release not verified; no retry."
    exit 1
  fi
  echo "Single Colab runtime release verified."
  echo "Active Colab runtimes after release=0"
  exit 0
fi
if [[ "$active" != 0 ]]; then
  echo "::error::Existing active Colab runtimes; inspect and resolve before allocating."
  exit 1
fi

if [[ "$MODE" == v5e1-public || "$MODE" == *-public-smoke || "$MODE" == *-resources || "$MODE" == cpu-highmem-r-qualification ]]; then
  touch "$work/usage-pending"
  public_lifecycle probe
  exit 0
fi

accelerator="$MODE"
probe_path="fork-qualification/colab-native-probe.py"
if [[ "$MODE" == v5e1 ]]; then
  probe_path="$work/liquid-admission-remote.py"
  python - "$probe_path" <<'PY'
import pathlib
import sys

root = pathlib.Path("fork-qualification")
payload = (root / "colab-native-probe.py").read_text()
for name in ("liquid-launcher-admission.py", "liquid-source-requirements.txt"):
    payload += f"\npathlib.Path('/content/{name}').write_text({(root / name).read_text()!r})\n"
payload += """
# Liquid launcher admission: preserve the existing native numerical probe.
import runpy
try:
    control = runpy.run_path('/content/liquid-launcher-admission.py')
    overlay = pathlib.Path('/content/liquid-source-requirements.txt')
    assert hashlib.sha256(overlay.read_bytes()).hexdigest() == control['OVERLAY_SHA']
    subprocess.run([*uv, 'pip', 'install', '--python', python, '--no-deps', '--require-hashes', '--only-binary', ':all:', '-r', str(overlay)], capture_output=True, check=True, timeout=120)
    subprocess.run([*uv, 'pip', 'check', '--python', python], capture_output=True, check=True, timeout=30)
    control['relay']([python, '/content/liquid-launcher-admission.py', 'tpu', '/content/liquid-admission'], 'tpu')
except Exception:
    print('LIQUID_ADMISSION_ERROR=failed', flush=True)
    raise SystemExit(1) from None
"""
compile(payload, '<liquid-admission-payload>', 'exec')
pathlib.Path(sys.argv[1]).write_text(payload)
PY
fi
if [[ "$MODE" == v5e1-train ]]; then
  accelerator=v5e1
  probe_path="$work/tiny-remote.py"
  python - "$probe_path" <<'PY'
import pathlib
import sys

root = pathlib.Path("fork-qualification")
source = (root / "tiny-lfm3-control.py").read_text()
compile(source, "tiny-lfm3-control.py", "exec")
payload = (root / "colab-native-probe.py").read_text()
payload += "\nprint('TPU_PROBE_STAGE=training_started', flush=True)\n"
payload += "try:\n    pathlib.Path('/content/tiny-lfm3-control.py').write_text(" + repr(source) + ")\n"
payload += "except OSError:\n    print('TINY_LFM3_CHILD=script_write_failed', flush=True)\n    raise SystemExit(1) from None\n"
payload += "print('TINY_LFM3_CHILD=script_written', flush=True)\n"
payload += "import runpy\ntry:\n    relay = runpy.run_path('/content/tiny-lfm3-control.py')['relay_training']\n"
payload += "except Exception:\n    print('TINY_LFM3_CHILD=relay_setup_failed', flush=True)\n    raise SystemExit(1) from None\n"
payload += "relay(python, '/content/tiny-lfm3-control.py', '/content/tiny-lfm3-control')\n"
payload += "print('TPU_PROBE_STAGE=training_passed', flush=True)\n"
compile(payload, "<colab-payload>", "exec")
pathlib.Path(sys.argv[1]).write_text(payload)
PY
fi
touch "$work/allocation-attempted" "$work/usage-pending"
echo "Requesting $MODE (15-minute wall limit)."
# Override inherited policy only for this allocation command. The CLI's
# default retries reconcile by notebook hash but may repeat a timed-out POST.
# One approved allocation request: no CLI retries; retain the outer wall limit.
echo "Colab allocation policy: HTTP timeout=600s, assignment retries=0"
probe_rc=0
COLAB_CLI_REQUEST_TIMEOUT=600 COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_RETRY_BACKOFF=0 \
  timeout --kill-after=20s 15m "${cli[@]}" run -s "$session" --tpu "$accelerator" --timeout 600 "$probe_path" "$accelerator" "$REQUIREMENTS_SHA" > "$work/probe.log" 2>&1 || probe_rc=$?
report_probe "$probe_rc"
if [[ "$probe_rc" != 0 ]]; then
  echo "::error::Native TPU probe failed; no CPU fallback."
  exit "$probe_rc"
fi
if ! grep -Fxq 'TPU_PROBE_OK' "$work/probe.log"; then
  echo "::error::Native TPU numerical success receipt missing."
  exit 1
fi
echo "Native TorchTPU device and backward probe passed."
if [[ "$MODE" == v5e1 ]]; then
  if [[ "$(grep -Fxc 'LIQUID_ADMISSION=tpu_gpu_gate_reproduced' "$work/probe.log" || true)" != 1 ]]; then
    echo "::error::Unchanged Liquid admission diagnostic proof missing or duplicated."
    exit 1
  fi
  echo 'LIQUID_ADMISSION=tpu_gpu_gate_reproduced'
fi
if [[ "$MODE" == v5e1-train ]]; then
  if ! grep -Fxq 'TPU_PROBE_STAGE=training_passed' "$work/probe.log"; then
    echo "::error::Tiny LFM3 training did not complete."
    exit 1
  fi
  python fork-qualification/tiny-lfm3-control.py receipt "$work/probe.log"
  echo 'TPU_PROBE_STAGE=training_passed'
fi
