# Colab environment setup and incremental qualification

Fork-only, human-directed research setup. This does not authorize expenditure, IAM or billing changes, clinical data or upstream publication. Consumer Colab is distinct from Colab Enterprise/Vertex AI. Use an existing authorized research account and project.

| Gate                          | Action                                                                                                                                                                          | Required evidence                                                                         |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| Context                       | Read AGENTS.md, one active PLAN section, current refs/policies, canonical JSON and scoped source/tests.                                                                         | Exact base, allowlist, owner-approved scope, no duplicate active job.                     |
| Isolated tools                | Linux/macOS, Python 3.12, uv 0.10.0, CLI 0.8.1. For native TPU retain hash-pinned lock; do not change root or ROCm resolver.                                                    | Version, help, pip check, credential-free tests.                                          |
| Account permission            | Confirm existing user grant, approved project and serviceusage.services.use. Authorized administrator checks/ enables only Colab API if necessary; verify billing-off/unlinked. | Read-only permission/service checks; do not create project, expand IAM or attach billing. |
| Quota routing                 | Job/request-scoped GOOGLE_CLOUD_QUOTA_PROJECT; preserve ADC.                                                                                                                    | Full scope, effective quota, public specs HTTP 200, eligibility; no capacity claim.       |
| Protected GitHub setup        | colab-tpu environment, owner review and branch controls, COLAB_ADC_JSON and COLAB_QUOTA_PROJECT secrets, COLAB_ALLOW_TPU expenditure variable.                                  | Owner verifies privately; auth reproduces Mac result. No PR secrets.                      |
| Credential-free qualification | Orchestration, lifecycle, source proof, core regression, pinned CPU controls; shared privacy scan and code security review.                                                     | Exact receiving source; no blocking or unreviewed finding.                                |
| Preflight                     | Fresh public/legacy inventories, private positive balance/idle/empty usage, exact eligible target and sufficient approved budget.                                               | Positive balance is not sufficient-budget proof; no automatic retries.                    |
| Single experiment             | One standard CPU, T4 or V5E1 as individually scoped, same runtime kernel, synthetic workload.                                                                                   | Operation/identity, actual device/backward check.                                         |
| Release and evidence          | Stop kernel if possible, exact VM delete, both inventories, after-usage; return auth.                                                                                           | Record actual run, source, outcome, measured durations and cost; stop on ambiguity.       |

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

## Isolated Liquid source-checkout CPU control

The existing 65-package native-control lock plus
[`liquid-source-requirements.txt`](liquid-source-requirements.txt) supplies the
three missing source-checkout imports. These versions and wheel hashes come
from Liquid's existing `uv.lock` at
`28338fc4e287f3d1d461dde76a3d347d0d5ae51f`. The resulting 68-package
environment imports the actual local trainer and `LFMSFTTrainer`; the
unchanged launcher validates disjoint conversational inputs, then refuses a
CPU host at its supported-GPU admission guard. This is an isolated research
recipe, not a complete installed Liquid distribution or qualified TPU profile.

The observed local installer was uv 0.13.9, Python 3.12.16 on Linux x86_64;
protected CI continues using its existing uv 0.10.0 pin. Set `LFT_SOURCE` to a
clean checkout at the source SHA above, `LFT_HARNESS` to this harness checkout,
and `LFT_ENV`/`LFT_WORK` to new absolute directories outside the source tree.
The source checkout is used through `PYTHONPATH`; its package metadata and
default CUDA/ROCm dependency resolution are not installed or modified.

```bash
: "${LFT_SOURCE:?}" "${LFT_HARNESS:?}" "${LFT_ENV:?}" "${LFT_WORK:?}"
test "$(git -C "$LFT_SOURCE" rev-parse HEAD)" = 28338fc4e287f3d1d461dde76a3d347d0d5ae51f
uv venv --python 3.12 "$LFT_ENV"
uv pip sync --python "$LFT_ENV/bin/python" --require-hashes --torch-backend cpu \
  --only-binary :all: "$LFT_SOURCE/fork-qualification/native-control-requirements.txt" \
  "$LFT_HARNESS/fork-harness/liquid-source-requirements.txt"
uv pip check --python "$LFT_ENV/bin/python"
export PYTHONPATH="$LFT_SOURCE/src" TORCH_DEVICE_BACKEND_AUTOLOAD=0
"$LFT_ENV/bin/python" -c 'from liquid_finetune import main; main()' doctor
"$LFT_ENV/bin/python" -c 'from liquid_finetune.distribution.local_trainer import local_trainer; from liquid_finetune.training.sft import LFMSFTTrainer'
```

For a bounded CPU reproduction, reuse a locally materialized tiny model in
`LFT_MODEL`, downloaded at revision
`ee037c801258b00ba28d9af237839e33443137f9` from
`optimum-intel-internal-testing/tiny-random-lfm3`. Its tokenizer and three
remote Python files must be from that same reviewed revision. The canonical
register retains their byte hashes. A separate download helper may be needed
for a host's SOCKS proxy; do not silently add its dependencies to this control.

The following invokes the existing preprocessing and `sft_run` API, twice in
separate processes. It does not modify or bypass the launcher's admission
guard. Output/cache directories stay outside the source tree. It uses
dropout 0.0; the native matched TRL control separately retains dropout 0.05.

```bash
: "${LFT_MODEL:?}"
mkdir "$LFT_WORK"
export LFT_SOURCE LFT_WORK LFT_MODEL HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HOME="$LFT_WORK/hf"
for LFT_PHASE in fresh resume; do
  export LFT_PHASE TORCHINDUCTOR_CACHE_DIR="$LFT_WORK/inductor-$LFT_PHASE" TMPDIR="$LFT_WORK/tmp-$LFT_PHASE"
  mkdir "$TMPDIR"
  timeout 180s "$LFT_ENV/bin/python" - <<'PY'
import json, os
from pathlib import Path
import torch
from peft import LoraConfig
from transformers import set_seed
from liquid_finetune.checkpointing.model_loading import load_tokenizer
from liquid_finetune.data_loading.dataset_loader import DatasetLoader
from liquid_finetune.data_loading.local_data import create_local_datasets
from liquid_finetune.training.sft import sft_run

work, model = Path(os.environ["LFT_WORK"]), os.environ["LFT_MODEL"]
phase = os.environ["LFT_PHASE"]
torch.set_num_threads(2)
set_seed(42)
rows = [{"messages": [{"role": "user", "content": f"Synthetic key {k} equals"},
                     {"role": "assistant", "content": f" {v}."}]}
        for k, v in zip("ABCDEFGH", ["blue", "green", "red", "yellow", "purple", "orange", "white", "black"])]
for name, subset in (("train", rows[:6]), ("validation", rows[6:])):
    (work / f"{name}.jsonl").write_text("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in subset))
cfg = dict(output_dir=str(work / phase), max_steps=5, learning_rate=2e-4,
    lr_scheduler_type="linear", warmup_steps=0, seed=42, data_seed=42,
    per_device_train_batch_size=1, per_device_eval_batch_size=1,
    gradient_accumulation_steps=1, max_length=64, use_cpu=True,
    bf16=False, fp16=False, packing=False, padding_free=False,
    gradient_checkpointing=False, dataloader_pin_memory=False, dataloader_num_workers=0,
    save_strategy="steps", save_steps=3, eval_strategy="no", logging_steps=1,
    logging_first_step=True, disable_tqdm=True, tracker="none", trust_remote_code=True,
    optim="adamw_torch")
if phase == "resume":
    cfg["resume_from_checkpoint"] = str(work / "fresh/checkpoint-3")
loader = DatasetLoader(dataset_path=str(work / "train.jsonl"),
    val_dataset_path=str(work / "validation.jsonl"), test_size=None,
    dataset_type="sft", model_name=model)
train, evaluation = create_local_datasets(loader, load_tokenizer(model, trust_remote_code=True), cfg, shuffle_seed=42)
result = sft_run(dict(model_name=model, job_name="tiny-lfm3-direct-liquid-cpu",
    dataset_type="sft", train_config=cfg,
    peft_config=LoraConfig(r=8, lora_alpha=16, target_modules="all-linear", lora_dropout=0.0, task_type="CAUSAL_LM")), train, evaluation)
assert result.global_step == 5
print(phase, result.global_step, result.training_loss)
PY
done
"$LFT_ENV/bin/python" - <<'PY'
import os
from pathlib import Path
import torch
from safetensors.torch import load_file
work = Path(os.environ["LFT_WORK"])
a, b = (load_file(str(work / name / "checkpoint-5/adapter_model.safetensors"), device="cpu") for name in ("fresh", "resume"))
assert a.keys() == b.keys()
assert all(torch.equal(a[k], b[k]) and torch.isfinite(b[k]).all() for k in a)
print("Final adapter tensors match exactly:", len(a))
PY
```

Observed training uses a **BF16 base model with FP32 LoRA parameters** because
of the existing Liquid loader; `bf16=False` does not make the base FP32.
Fresh/resumed adapter tensors and losses matched exactly in the recorded CPU
pair. The first step includes imports, loading and the existing compiled-loss
path; compilation was not separately timed, and five steps are not a throughput
benchmark. The canonical register separates these observations from native
FP32 control, launcher admission, native RNG, real pretrained models and GPU/
TPU qualification. Checkpoint weights remain local; only sanitized evidence
and immutable identities are retained in the repository.
