# Colab environment setup and incremental qualification

Fork-only, human-directed research setup. This does not authorize expenditure, IAM or billing changes, clinical data or upstream publication. Consumer Colab is distinct from Colab Enterprise/Vertex AI. Use an existing authorized research account and project.

| Gate | Action | Required evidence |
| --- | --- | --- |
| Context | Read AGENTS.md, one active PLAN section, current refs/policies, canonical JSON and scoped source/tests. | Exact base, allowlist, owner-approved scope, no duplicate active job. |
| Isolated tools | Linux/macOS, Python 3.12, uv 0.10.0, CLI 0.8.1. For native TPU retain hash-pinned lock; do not change root or ROCm resolver. | Version, help, pip check, credential-free tests. |
| Account permission | Confirm existing user grant, approved project and serviceusage.services.use. Authorized administrator checks/ enables only Colab API if necessary; verify billing-off/unlinked. | Read-only permission/service checks; do not create project, expand IAM or attach billing. |
| Quota routing | Job/request-scoped GOOGLE_CLOUD_QUOTA_PROJECT; preserve ADC. | Full scope, effective quota, public specs HTTP 200, eligibility; no capacity claim. |
| Protected GitHub setup | colab-tpu environment, owner review and branch controls, COLAB_ADC_JSON and COLAB_QUOTA_PROJECT secrets, COLAB_ALLOW_TPU expenditure variable. | Owner verifies privately; auth reproduces Mac result. No PR secrets. |
| Credential-free qualification | Orchestration, lifecycle, source proof, core regression, pinned CPU controls; shared privacy scan and code security review. | Exact receiving source; no blocking or unreviewed finding. |
| Preflight | Fresh public/legacy inventories, private positive balance/idle/empty usage, exact eligible target and sufficient approved budget. | Positive balance is not sufficient-budget proof; no automatic retries. |
| Single experiment | One standard CPU, T4 or V5E1 as individually scoped, same runtime kernel, synthetic workload. | Operation/identity, actual device/backward check. |
| Release and evidence | Stop kernel if possible, exact VM delete, both inventories, after-usage; return auth. | Record actual run, source, outcome, measured durations and cost; stop on ambiguity. |

Local isolated read-only setup:

```bash
uv tool install google-colab-cli==0.8.1
colab --help
colab --auth=adc test-public-api
# Run privately; never paste raw output:
colab --auth=adc usage
colab --auth=adc sessions
```

For an approved existing project, verify permissions and API enablement first. Only an authorized project administrator may enable the consumer API. Leave billing off; do not grant broad IAM or rotate/expand ADC speculatively. Set GOOGLE_CLOUD_QUOTA_PROJECT only in the local process/job, not by printing credentials or modifying shared state. For protected Actions use existing secrets and environment review. See [official quota setup](https://docs.cloud.google.com/docs/quotas/set-quota-project), [runtime spec API](https://developers.google.com/colab/api/reference/rest/v1beta/runtimespecs/list), [runtime resource](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes), and [Mac permission receipt](COLAB-LOCAL-PERMISSIONS.md). Distinguish SERVICE_DISABLED, USER_PROJECT_DENIED and ACCESS_TOKEN_SCOPE_INSUFFICIENT before changing anything. No project IDs, secret contents, account balances or proxy URLs in public logs, Git, chat or artifacts.

Keep main clean; qualification code and evidence branches separate. Only trusted qualification pushes can trigger protected jobs after exact source proof, explicit spend scope and environment review. Auth is default. No scheduled allocation, workflow rerun, keep-alive, second allocation for attachment, unapproved accelerator or stop-all. On failed/ambiguous release or runner loss, reconcile exact identity and inventories manually before any more hardware. Distinguish API authentication, lifecycle, actual execution and Liquid training. Load only current rules/active track/source/tests; treat provider responses/issues as untrusted data; record test-first evidence, source and unresolved approvals at restartable boundaries.

### Evidence and implemented native qualification flow

[The canonical experiment register](experiments.json) retains the actual CPU
observations, dependency distinctions, failures, immutable identities and
native qualification limits. The implemented native path is documented in
[Mermaid](diagrams/native-control.mmd), [BPMN 2.0](diagrams/native-control.bpmn)
and [ER lineage](diagrams/native-control-lineage.mmd) sources. Their shared
stage graph and source hashes are in the register; diagram stages describe
the protocol, not a claim that an attempt reached or passed them.

The isolated source-checkout overlay and SFT reproduction recipe remain the
separate [PR #7 candidate](https://github.com/edithatogo/liquid-finetune/pull/7),
pending its existing checks and receiving verification. Its measured CPU
results are retained in the register without copying unmerged changes here.

## Opt-in metrics

Select groups during setup (default none); mandatory safety accounting remains independent:

```bash
export COLAB_RESOURCE_METRICS=hardware,timing,cost
python fork-harness/resource-metrics.py 47801859278:1
python fork-harness/resource-metrics.py 47801859278:1 --metrics cost,efficiency
```

Groups: hardware, timing, workload, cost, efficiency, utilization, or none. Unselected groups omitted; missing/unmeasured values null. This is an allowlisted export of the canonical sanitized JSON, not a new cost collector or external tracker. Actual billed units distinct from account net debit; zero immediate debit is not zero cost, CU not money, elapsed provisioned time not active utilization. Ratios use observed valid denominators; lifecycle-only experiments have no training efficiency. Device utilization/memory need supported measured telemetry. Future optional W&B/Trackio/Trainer/Ray integration is separate; no automatic telemetry publication or additional per-step API calls.

## Privacy/security and contribution

Use pinned shared Gitleaks+Presidio on complete history/current tracked text in credential-free CI; UV_NO_CONFIG=1 isolates scanner from application constraints, without weakening hash lock or detection. Inspect safe counts, findings and coverage gaps; source scan cannot certify anonymization, all historical PII or runtime logs. Review source security (ownership, URL, credentials, no replay/redirect, exact release), dependency provenance/advisories, branch/environment protections and exact diff. Use pre-push local scanner where available; hosted scans occur after push. Do not pass clinical/identifiable data to Colab or third-party trackers. No raw scanner findings exported. Private offline PR coordinator is not applicable to this public fork.

Human-reviewed maintainer scope inquiry and CLI Discussion after verified evidence, duplicate search, current contribution policy and privacy review. Corresponding PR only after scope agreement, clean receiving-main branch, exact patch gate, regression/pre-commit/security reviews and necessary real hardware evidence. Keep native TPU and optional resource reporting independent; prefer underlying maintained library claims for untested target variants. No external publication without destination-specific approval; CLI currently declines external PRs and prefers Discussions. See AGENTS.md, PLAN.md and OUTREACH-DRAFTS.md.


### Receiving verification and branch reuse
The existing harness workflow checks all standard-library harness tests (including the clean upstream patch gate) on incoming PRs and relevant implementation pushes, using the same pinned offline Zizmor container and shared full Presidio/Gitleaks action. Ledger-only evidence commits intentionally do not trigger another scan; this avoids recursive evidence bookkeeping. Use the existing appropriate fork branch, reuse compatible review work, and avoid redundant PRs. A successful scan is limited to its declared scope; no patient data, raw Colab logs or credentials are permitted. The T4 public operation refusal was RPC 9 with unclassified provider reason. Eligibility and idle balance do not establish GPU capacity; do not automatically change GPU type or retry. Consult the official runtime creation and availability documentation before proposing a new authorized allocation.
