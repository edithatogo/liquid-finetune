"""Select sanitized optional resource metrics from the canonical experiment register."""

import argparse
import json
import math
import os
from pathlib import Path
import re

GROUPS = ("hardware", "timing", "workload", "cost", "efficiency", "utilization")
TARGETS = {
    "cpu-public-smoke": "CPU",
    "t4-public-smoke": "T4",
    "v5e1-public-smoke": "V5E1",
    "v5e1-public": "V5E1",
    "v5e1": "V5E1",
    "v5e1-train": "V5E1",
    "v6e1": "V6E1",
}


def number(value, *, signed=False):
    if type(value) in (int, float) and math.isfinite(value) and (signed or value >= 0):
        return value
    return None


def ratio(numerator, denominator, scale=1):
    n, d = number(numerator), number(denominator)
    return number(n / d * scale) if n is not None and d is not None and d > 0 else None


def select_metrics(record, groups):
    if len(set(groups)) != len(groups) or set(groups) - set(GROUPS):
        raise ValueError("Invalid metric selection")
    attempt, source = record["attempt_id"], record["workflow_head_sha"]
    if not re.fullmatch(r"[0-9]+:[1-9][0-9]*", attempt) or not re.fullmatch(
        r"[0-9a-f]{40}", source
    ):
        raise ValueError("Invalid attempt provenance")
    m, t, a = (
        record.get("metrics") or {},
        record.get("timing") or {},
        record.get("allocation") or {},
    )
    result = {
        "attempt_id": attempt,
        "source_sha": source,
        "conclusion": record.get("conclusion")
        if record.get("conclusion")
        in (
            "success",
            "failure",
            "cancelled",
            "skipped",
            "timed_out",
            "action_required",
        )
        else None,
    }
    phases = m.get("public_phase_seconds") or {}
    tokens = number(m.get("training_tokens"))
    seconds = number(m.get("training_seconds"))
    updates = number(m.get("completed_optimizer_updates"))
    billed = number(m.get("actual_billed_compute_units"))
    for group in groups:
        if group == "hardware":
            result[group] = {
                "requested_target": TARGETS.get(record.get("request_mode")),
                "release_status": a.get("release_status")
                if a.get("release_status")
                in ("verified", "unverified", "not_applicable")
                else None,
            }
        elif group == "timing":
            result[group] = {
                key + "_seconds": number(phases.get(key))
                for key in ("provision", "execution", "release")
            }
            result[group].update(
                setup_seconds=number(m.get("setup_seconds")),
                training_seconds=seconds,
                checkpoint_transfer_seconds=number(
                    m.get("checkpoint_transfer_seconds")
                ),
                protected_job_wall_seconds=number(
                    (t.get("job_wall_seconds") or {}).get("colab")
                ),
                provisioned_accelerator_seconds=number(
                    m.get("provisioned_accelerator_seconds")
                ),
            )
        elif group == "workload":
            result[group] = {
                "training_tokens": tokens,
                "completed_optimizer_updates": updates,
                "training_executed": m.get("training_executed")
                if type(m.get("training_executed")) is bool
                else None,
            }
        elif group == "cost":
            result[group] = {
                "account_net_debit_cu": number(
                    m.get("account_net_debit_cu"), signed=True
                ),
                "account_net_debit_precision_cu": number(
                    m.get("account_net_debit_precision_cu")
                ),
                "actual_billed_compute_units": billed,
            }
        elif group == "efficiency":
            result[group] = {
                "tokens_per_second": ratio(tokens, seconds),
                "updates_per_second": ratio(updates, seconds),
                "billed_cu_per_million_tokens": ratio(billed, tokens, 1_000_000),
                "billed_cu_per_update": ratio(billed, updates),
            }
        elif group == "utilization":
            percent = number(m.get("accelerator_active_percent"))
            result[group] = {
                "accelerator_active_percent": percent
                if percent is not None and percent <= 100
                else None,
                "peak_device_memory_bytes": number(m.get("peak_device_memory_bytes")),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt_id")
    parser.add_argument(
        "--register", type=Path, default=Path(__file__).with_name("experiments.json")
    )
    parser.add_argument(
        "--metrics",
        default=os.environ.get("COLAB_RESOURCE_METRICS", "none"),
        help="Comma-separated groups, or none: " + ", ".join(GROUPS),
    )
    args = parser.parse_args()
    groups = () if args.metrics == "none" else tuple(args.metrics.split(","))
    try:
        records = json.loads(args.register.read_text())["attempts"]
        matches = [r for r in records if r.get("attempt_id") == args.attempt_id]
        if len(matches) != 1:
            raise ValueError("Unknown or duplicate attempt")
        print(json.dumps(select_metrics(matches[0], groups), allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        raise SystemExit(
            "Resource receipt unavailable or invalid selection; no raw data emitted."
        ) from None


if __name__ == "__main__":
    main()
