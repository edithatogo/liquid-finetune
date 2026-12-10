# Native LFM3 control on Colab (fork only)

## Fixed native R qualification (11 December 2026)

`cpu-highmem-r-qualification` extends the received resource route with the
owner-authorised synthetic R workload. It creates one exact eligible high-memory
CPU runtime through the existing public lifecycle, measures that host, and runs
only the fixed public consumer pinned in `colab-r-sources.json`. Existing Colab
credentials, cost opt-in, first-attempt restriction, source qualification,
ownership and combined public/legacy cleanup still apply.

The daemon-free environment reuses the received 111-package micromamba/R lock.
Every archive has its exact URL, size and SHA256 in `colab-r-environment.json`;
offline installation follows byte verification. Source installs add only
statmod 1.5.2, limma 3.66.0 and jsonlite 2.0.0. Native entry asserts R 4.5.2 and
all three package versions. No current package solve, system R replacement or
container daemon is required.

The fixed tests reuse nine unchanged public files from
`rare-venomics@d09702ba4de6bfa8e853c80622bd8f31a471a50e`:

1. The existing 16-feature invented-input inference qualification.
2. The existing 408,966-feature by 22-sample named-consumer test, including
   complete primary and sensitivity families.
3. Two concurrent independent copies of the same full-size synthetic test,
   with one BLAS/OpenMP thread per R process and a fresh headroom check.
4. Completed-stage checkpoint replay and an output-tampering rejection check.

Only an actual successful pair qualifies two workers for this synthetic
workload. Measured wall time, process high-water RSS and sampled concurrent
memory remain distinct. Checkpoints bind the fixed stage identity, exact source,
environment, thread settings and retained outputs. They do not resume partial moderation/BH families or establish
durable restart across ephemeral Colab runtimes. An incomplete stage is retained
as failed; a later explicitly authorised execution uses fresh output locations.

The R request has a 900-second outer probe, a 780-second remote limit and a
30-minute protected job envelope. Its five-CU monitored rate estimate covers
the entire 1,800-second job, including inventory, usage and both cleanup tails.
Existing resource modes retain their original limits. This remains an observed
rate estimate, not a provider billing cap or a guarantee after runner loss.

Before a request-only hardware commit, both existing trusted-push CPU jobs must
pass for the exact source tree. The mandatory native R step is part of
`native-control-install`; it runs the exact environment, small test, serial
full-size family and checkpoint checks within standard hosted memory. This
explicit `serial_cpu_preflight` qualifies one worker. A skipped, failed or
unqualified environment cannot pass the existing two-job source gate. The
remote Colab route always requires the two-worker test and rejects a serial
preflight receipt. Only the strict sanitized JSON report is uploaded. Raw
package/R logs and runtime connection details stay private.

Package `WP-COLAB-R-01` is an engineering qualification within existing
T00/T07 responsibilities. Root integrates controller/workflow/documentation;
the environment and workload contributors own their separate helper, lock and
test files. Independent review covers source, numerical-family, resource and
cleanup boundaries. This producer must be received before the consumer pin and
Conductor closure, because a hardware request needs trusted receiving-source
evidence. Actual receiving and Colab results are recorded in the package PR and
consumer evidence; this source description does not pre-accept an execution.
No cohort data, new scientific admission, clinical claim, maximum-provider
concurrency, persistent runner or recurring allocation is introduced.

## Resource discovery and measurement (11 December 2026)

The owner requested implementation of the Google AI Ultra resource route for
GitHub Actions. This consolidated extension reuses the existing protected Colab
environment and public lifecycle driver. It does not install a persistent Actions
runner in Colab, create a billing account, or run an unbounded hardware search.
Qualification of the compute host remains separate from acceptance of a
scientific analysis or a training implementation.

### Request modes

The request file remains the explicit control. Source changes cannot allocate
hardware. Merge reviewed source, receive both trusted-push CPU qualification jobs,
then commit one of these values to `fork-qualification/colab-request.txt`:

| Request                                                                            | Behaviour                                                                                           |
| ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `resource-discovery`                                                               | Read-only runtime-spec eligibility and subscription class; no create/delete                         |
| `cpu-highmem-resources`                                                            | Measure one exact eligible high-memory CPU runtime                                                  |
| `cpu-highmem-r-qualification`                                                      | Qualify the fixed R environment, whole-family synthetic workload and two workers on high-memory CPU |
| `cpu-resources`                                                                    | Measure one exact eligible standard CPU runtime                                                     |
| `t4-highmem-resources`, `a100-highmem-resources`                                   | Measure the explicitly selected high-memory GPU shape                                               |
| `t4-resources`, `a100-resources`, `g4-resources`, `h100-resources`, `l4-resources` | Measure the explicitly selected standard API shape                                                  |
| `v5e1-resources`, `v6e1-resources`                                                 | Measure the host resources of that exact TPU runtime; not TPU numerical qualification               |
| `auth`                                                                             | Existing read-only authentication and inventory checks                                              |

There is no fallback, preference sweep, schedule or rerun allocation. A shape
must be returned as eligible by the live API; the selection is checked again
immediately before create and against the returned runtime. Existing smoke and
native training modes preserve their previous meaning. The historical variable
`COLAB_ALLOW_TPU` continues to gate **all** allocating modes, including CPU/GPU.
Only first attempts on the protected qualification branch can allocate.

`resource-discovery` is read-only like `auth` and needs no prior CPU run; its
credential-free tests still run before the protected job. It records only known
variant/accelerator/shape enums and eligibility, plus the API's subscription
class. Unknown future specs are counted and omitted; malformed or duplicate
recognized specs fail closed. Eligibility is not capacity or a promise of RAM.
The subscription API cannot distinguish Ultra 5x from Ultra 20x or report a
monthly grant. The official Australian plan table currently lists 1,000 and
2,000 CU/month respectively; use the actual Google One account to establish
which applies, rather than infer it from a Colab subscription class.

### Measurement, budget and cleanup

Each resource request permits one runtime and one create POST. It requires
empty public and legacy inventories, idle account usage and at least **5 CU**
remaining, checked privately immediately before creation. The execution has a
**600-second outer wall limit**, a 60-second remote measurement limit, and
120-second cleanup attempts. Before the remote measurement, an observed account
rate is checked against **5 CU** over the conservative 840-second allowance
(execution plus primary and fallback cleanup). Excessive rate, insufficient
balance, concurrent account activity or unavailable usage stops execution and
enters cleanup. A delayed zero rate is recorded as pending, not free usage.

This is a monitored budget estimate, **not a provider-enforced billing cap**.
Allocation may accrue units before the rate is observed, and account readings
can be delayed. The existing before/after net account debit remains explicitly
different from attributable runtime cost. No purchase or billing change occurs.

The fixed standard-library payload measures logical/affinity/quota CPUs, the
effective visible CPU limit, physical and cgroup-constrained RAM, disk size/free
space, and GPU model/VRAM when present. It inspects visible cgroup ancestors and
uses the strictest measured limits. These are observed limits, not guaranteed
throughput or free application memory. GPU profiles additionally require the
actual requested model. TPU host resource readings do not measure TPU HBM or
numerical support. No user data, models, package installs, credentials or arbitrary
user-supplied code are sent to the runtime by resource modes.

Only a fixed-schema numeric/enum receipt is published as
`colab-resource-report-<run>-<attempt>`. Duplicate or malformed remote JSON,
nonfinite/boolean numeric values, extra fields, unexpected GPUs or kernel errors
fail the measurement. The artifact is written outside private credential and
connection journals; those raw directories are never uploaded. The receipt
records measurement success separately from public cleanup, combined public and
legacy cleanup, and an owned runtime's verified release. A terminal refusal is
retained without pretending that a runtime was measured or deleted.

The original exact-ownership journal, no-redirect/no-retry request policy,
terminal-operation checks, exact delete, and always-run cleanup remain in force.
Unknown ownership is a hold requiring reconciliation, not permission to stop
unrelated runtimes. The controller remains serialized at **one runtime**;
`maximum_concurrency` is unknown because neither the specs API nor plan name
establishes a simultaneous-allocation quota.

### Consuming the resource in research workflows

Use high-memory CPU as the first candidate for existing R/limma workloads.
Run independent admitted cohorts or experiments as separate jobs and keep each
complete empirical-Bayes/multiple-testing family intact. GPU or TPU qualification
does not accelerate an unchanged CPU statistical implementation automatically.
Before increasing parallelism or moving a scientific job, receive an actual
resource result and qualify the job's existing pinned environment and output
contract on that host. Checkpoint durable inputs/results through the approved
publisher; the Colab VM is temporary. The rare-venomics consumer continues to
reuse this source's credential-free contract tests and separate scientific gates.

Official interfaces checked for this implementation:

- [Runtime specs and eligibility](https://developers.google.com/colab/api/reference/rest/v1beta/runtimespecs/list)
- [Runtime creation and request identity](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/create)
- [Runtime deletion](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/delete)
- [Subscription class](https://developers.google.com/colab/api/reference/rest/v1beta/TopLevel/getSubscription)
- [Official CLI source](https://github.com/googlecolab/google-colab-cli) and released `google-colab-cli==0.8.1`
- [Google AI plans in Australia](https://one.google.com/intl/en_au/about/google-ai-plans/) and [dynamic Colab limits](https://research.google.com/colaboratory/faq.html)

The released CLI still creates/deletes through the legacy tunnel. This extension
therefore uses the already reviewed explicit public lifecycle; a CLI public-API
listing flag is not assumed to change allocation behaviour.

**Status:** [Native V5E1 run 48060953293](https://github.com/edithatogo/liquid-finetune/actions/runs/48060953293) completed five fresh LoRA updates and checkpoint-three resumption through steps four/five, then failed parameter parity; endpoint-specific release passed. Matched FP32 CPU LoRA/full checkpoint restoration passed in [receiving run 48029766909](https://github.com/edithatogo/liquid-finetune/actions/runs/48029766909). Native RNG and stochastic checkpoint parity remain unqualified. Further bounded execution retains exact-source CPU proof, protected approval, fresh inventory/budget and verified release. No claim of Liquid TPU training support.

## Evidence

- Source baseline: 64db0c24160b417c47f4bdf2e74b4f6ced856c5e (#62 + #63).
- [Actions run 47647407416](https://github.com/edithatogo/liquid-finetune/actions/runs/47647407416): 12 split-isolation tests, 293 config/numerics/distribution tests (includes those 12; 16 warnings), existing pre-commit and clean diff passed.
- [Resolution job](https://github.com/edithatogo/liquid-finetune/actions/runs/47647407416/job/146075400878): 65 packages, Linux/Python 3.12 binary wheels, CPU PyTorch. native-control-requirements.txt is the matching resolver stdout and cat output (65 pins, 1424 SHA256 entries). Not the full Liquid dependency profile; no GPU group or root/ROCm lock changes.
- [Official Colab CLI](https://github.com/googlecolab/google-colab-cli) and [TorchTPU installation](https://pytorch.org/get-started/additional-platforms/). [Unmodified TRL SFT script at v1.9.0](https://github.com/huggingface/trl/blob/v1.9.0/trl/scripts/sft.py).

## Run with your existing authenticated CLI

On a Linux/macOS machine, from a checkout of fork/tpu-baseline-qualification, verify account allocation/compute-unit limits first. No patient data or institutional credentials. Use your approved authentication method; ADC below requires your existing authorized Colab scopes. Do not commit tokens or ADC JSON. No paid allocation without approval.

```bash
uv tool install google-colab-cli
colab --auth=adc sessions
colab --auth=adc usage
# Only after quota/cost approval and checking the session name is unused:
colab --auth=adc new -s lft-native-control --tpu v6e1
colab --auth=adc status -s lft-native-control
colab --auth=adc upload -s lft-native-control fork-qualification/native-control-requirements.txt /content/native-control-requirements.txt
colab --auth=adc ssh -s lft-native-control
```

In the remote shell, use a separate virtual environment, not Colab's preinstalled CUDA environment. Check Linux x86-64 and Python 3.12; ensure uv 0.10.0 is available, install from public packages if needed. Use the official PyTorch CPU index via uv's torch-backend option. Use /content, not /tmp.

```bash
uv venv --python 3.12 /content/lft-native
source /content/lft-native/bin/activate
uv pip sync /content/native-control-requirements.txt --require-hashes --torch-backend cpu --only-binary :all:
uv pip check
python -c 'import torch; print(torch.__version__, torch.accelerator.current_accelerator()); x=torch.randn(2,2,device="tpu"); print(x.mm(x)); assert x.device.type=="tpu"'
python -c 'from accelerate import Accelerator; a=Accelerator(); print(a.device); assert a.device.type=="tpu"'
```

If either device check fails, stop. Do not substitute CPU or patch CUDA checks. Native TorchTPU imports through PyTorch; use its supported diagnostics. Record package inventory, actual TPU type and memory, wall time, and full error if any.

## Existing native TRL script

Choose the public, ungated post-trained [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) checkpoint at f382538cba9c99c6706a608e91c567c7b530b751 (1.73B parameters, BF16, custom remote model code, approximately 3.46 GB weights). Read the model license and pinned remote Python code before executing it. The small [TRL zen test fixture](https://huggingface.co/datasets/trl-internal-testing/zen) at 47aee340f33dd6161e2baa618240b8514666c822 has an existing conversational prompt/completion config with train/test splits; no clinical data. Dataset card does not declare a license; confirm permitted use before download or use an appropriately licensed synthetic fixture instead. This is a mechanics test, not a medical evaluation dataset.

```bash
hf download LiquidAI/LFM3-1.7B --revision f382538cba9c99c6706a608e91c567c7b530b751 --local-dir /content/lfm3
hf download trl-internal-testing/zen --repo-type dataset --revision 47aee340f33dd6161e2baa618240b8514666c822 --local-dir /content/zen
python -m trl.scripts.sft --help
# Verify exact flags and local dataset loading before committing to training.
python -m trl.scripts.sft \
  --model_name_or_path /content/lfm3 --trust_remote_code true \
  --dataset_name /content/zen --dataset_config conversational_prompt_completion \
  --dtype bfloat16 --attn_implementation sdpa --bf16 true \
  --max_length 128 --pad_to_multiple_of 128 --packing false --padding_free false \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
  --dataloader_pin_memory false --gradient_checkpointing false --torch_compile false \
  --optim adamw_torch --learning_rate 2e-4 --max_steps 5 \
  --logging_steps 1 --eval_strategy no --save_strategy steps --save_steps 5 \
  --report_to none --push_to_hub false --seed 42 \
  --use_peft --lora_r 8 --lora_alpha 16 --lora_target_modules all-linear \
  --output_dir /content/lfm3-control-lora
```

The script is existing TRL code (no implementation changes). Start with LoRA. Full SFT: omit the PEFT flags, use learning rate 2e-5 and separate /content/lfm3-control-full output; first check memory budget, as full SFT can exceed single-chip HBM. No quantization, FA2, packing, async/pinned transfers or compiler optimization. Record actual Trainer placement (the independent Accelerator probe alone is insufficient), five completed optimizer updates, finite losses/gradients, changed weights and checkpoint/adapter reload. The v1.9.0 script calls trainer.train() without passing resume_from_checkpoint, so do not claim a resumed step from a flag alone; identify an existing resume-capable entrypoint and qualify it separately. No clinically meaningful accuracy claim from this fixture.

Retrieve logs and checkpoints before stopping, using existing colab download commands (archive directories on the remote if needed); stop the named VM even on failure. The same CLI procedure is the basis for a future manually authorized CI job, not a custom Colab backend.

```bash
# Back on the local terminal:
colab --auth=adc stop -s lft-native-control
```

Then attempt unchanged Liquid at 64db0c2 in its own isolated environment; the known CUDA-only probe and launcher guard remain a source-level concern. Native TRL success is not Liquid success. Do not change source or mark TPU-00 complete until the actual test evidence and residual defects are reviewed. No upstream submissions without express owner permission.

## GitHub Actions: Colab qualification (fork-only)

The [fork-only workflow](../.github/workflows/fork-colab-qualification.yml) is on this qualification branch, not main. GitHub requires workflow_dispatch to exist on the default branch; use an intentional edit of [colab-request.txt](colab-request.txt) instead. No PR/schedule triggers. The initial request is preflight, which installs the pinned CLI and checks syntax/help without secrets or any Colab allocation. Only a change to the request file triggers this workflow; workflow edits alone cannot allocate hardware.

Request-only pushes skip the two full CPU jobs. Every Colab request still runs the credential-free orchestration and evidence-gate tests and pinned CLI checks. Before `preflight` or any hardware mode can pass, the read-only GitHub API must identify a successful CPU workflow push on this fork branch, with both CPU jobs successful in that exact run attempt. Its commit must be an ancestor of the requested commit with an identical Git tree except for `colab-request.txt`; source, workflows and locks are all included. Missing or changed evidence fails before the protected job. Complete API pagination and full Git history prevent a newer request-only commit from hiding the qualified source. No cached success marker authorizes execution.

Push source changes while the request remains `auth`, wait for both CPU jobs to pass, then make the request-only commit. An `auth` to `preflight` edit exercises the real source-evidence check without Google credentials or allocation. `auth` and `release-one` remain exempt from the previous CPU-evidence requirement so read-only inventory and separately authorized cleanup remain available. PR CPU testing is unchanged. This evidence check supplements protected approval, cost opt-in, fresh empty runtime inventory and release verification; it does not approve an allocation.

1. In repository Settings > Environments, create or configure **colab-tpu**. Require a trusted reviewer, restrict deployment to **fork/tpu-baseline-qualification**, and disable admin bypass where available. If you are the sole reviewer, do not enable prevent self-review; otherwise use independent approval. Ensure only trusted collaborators can push to this branch.
2. Generate ADC using the approved research Google account: `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`. Locally verify `colab --auth=adc sessions`. Store the complete ADC JSON only as **environment secret** COLAB_ADC_JSON (e.g. `gh secret set COLAB_ADC_JSON --repo edithatogo/liquid-finetune --env colab-tpu < ~/.config/gcloud/application_default_credentials.json`). Do not paste it in chat, commit it or log it. Revoke/rotate the dedicated research account's token if exposed.
3. To reproduce the working local read-only Colab public API setup without altering the shared ADC, set a separate protected environment secret `COLAB_QUOTA_PROJECT` to the owner-approved existing unbilled research project ID (for example, use `gh secret set COLAB_QUOTA_PROJECT --repo edithatogo/liquid-finetune --env colab-tpu` and enter the project ID at the prompt). The workflow passes it as the documented Python `GOOGLE_CLOUD_QUOTA_PROJECT` environment variable only to the protected command and cleanup. No credential rotation, project creation, billing or IAM change is required for this setting. Leave hardware disarmed until CI independently reports effective quota project present, both API checks OK, HTTP 200 and v5e1 eligibility. CLI 0.8.1 still provisions through the legacy tunnel; successful read-only verification does not resolve legacy 502 or qualify public create/delete. Do not repeat the failed legacy allocation merely because auth succeeds.

   Edit colab-request.txt on this branch to `auth`, commit, and approve the protected job in Actions. The job checks ADC identity with whoami, the Colab usage API and the pinned client’s read-only server assignment inventory. All must succeed. Auth mode reports the active runtime count and, using the pinned CLI's existing read-only `test-public-api` command, fixed public/tunnel API access categories (`ok`, `failed`, `unknown`). It neither allocates nor stops any session. Access failure is not a diagnosis of missing scopes, project quota or capacity; success is not accelerator eligibility or support for public-API create/delete in CLI 0.8.1. Public logs contain no raw session list, credential output or account balance. Every protected request privately checks the existing CLI's compute-unit balance, usage rate and active-assignment count. Hardware requires positive balance, idle rate and empty assignments, in addition to all other gates; zero, malformed, busy or unavailable usage refuses allocation. After each attempted allocation, including failed requests and cleanup fallback, the same read-only query records the account net debit (before minus after, rounded by CLI to 0.01 CU) when both snapshots have positive balance, idle rate and empty assignments; otherwise it records unknown. A negative debit means a net credit, and a zero debit is not proof of no billed cost. This account-level difference is not runtime-attributed billing and may reflect delayed charges or replenishment. No exact balance, rate or raw usage output is printed, persisted or uploaded. Accounting failure does not suppress cleanup or override the allocation outcome. Auth also reports only granted Colab scope class, effective quota-project presence, the HTTP status and allowlisted Google ErrorInfo reason from the official read-only runtime-specs GET, and V5E1, V6E1, T4, A100 and L4 standard-shape eligibility. It also reports public runtime inventory as empty, nonempty or unknown, using the same conservative GET/list validation as the lifecycle probe (incomplete or malformed lists remain unknown). These are point-in-time diagnostics; eligibility does not guarantee provisioning capacity. No project ID, account identity, token, raw error body, or resource mutation.

4. After successful auth, if you explicitly approve Colab compute-unit expenditure and quota, set environment variable **COLAB_ALLOW_TPU=true** and edit colab-request.txt to `v6e1` (or `v5e1`). Approve the protected job. Hardware mode refuses to allocate if the verified initial inventory contains any active runtimes, including an unrelated or possibly orphaned runtime. The native Colab CLI provisions one ephemeral VM and executes the same [native probe](colab-native-probe.py) that can be used from a local CLI; it installs the existing 65-package hash-pinned control stack, checks actual TPU hardware, Accelerate placement and tiny numerical backward pass. It downloads only public dependencies, no patient data or model weights. It does not train LFM3 or validate Liquid's launcher.
5. Disable COLAB_ALLOW_TPU and return the request to `preflight` when finished. Do not rerun a TPU request unless intentionally authorizing another allocation. A single concurrent workflow is allowed; the probe has a 15-minute wall limit, a 600-second idle limit, a 600-second CLI HTTP request timeout and zero CLI assignment retries and an endpoint-specific cleanup/recheck plus an always-run retry. Cancellation or network loss can still leave a VM, so inspect Colab active sessions if a run is interrupted or cleanup is not confirmed. The harness records the numeric CLI exit status, a fixed diagnostic category and allowlisted remote stage markers, never raw logs. If the allocation endpoint cannot be identified uniquely from the CLI state/history, it reports the difference in live server inventories and fails closed without stopping any unidentified runtime. An empty after-inventory is a point-in-time observation, not proof of historical release. Use auth mode to check the current server inventory without allocating. Disable COLAB_ALLOW_TPU pending a fresh owner-approved hardware request.

The first-time or newly entitled research account should open Colab in the browser and accept any outstanding terms before testing allocation; authentication and usage success alone do not establish provisioning entitlement (see googlecolab/google-colab-cli #273). The longer single-request timeout reuses the existing CLI setting documented in #171. The v5e1 screen changes both accelerator and timeout/retry policy, so it cannot isolate either factor.

Local equivalent for the optional hardware probe (after the same quota and cost approval; use sha256sum or shasum -a 256 on macOS):

```bash
uv tool install google-colab-cli==0.8.1
sha=$(sha256sum fork-qualification/native-control-requirements.txt | cut -d' ' -f1)
COLAB_CLI_REQUEST_TIMEOUT=600 COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_RETRY_BACKOFF=0 \
  colab --auth=adc run --tpu v6e1 --timeout 600 fork-qualification/colab-native-probe.py v6e1 "$sha"
```

### Matched tiny LFM3 training control

The same [tiny control](tiny-lfm3-control.py) runs on the CPU and v5e1. It reuses TRL's existing SFT parser, trainer and PEFT config, the pinned Apache-2.0 Optimum Intel random model revision and the exact six invented nonclinical prompt/completion rows. FP32, SDPA, sequence length 64, seed 42, batch 1, five updates per objective, LoRA rank 8/alpha 16 and full SFT. Checkpoint at step 3 of the same planned five-step schedule; resume into a fresh Trainer with explicit resume_from_checkpoint and assert optimizer/scheduler presence, start step 3, completed steps 4 and 5, finite gradients on actual device, updated parameters, reload/inference and resumed-vs-continuous parity (rtol 1e-4, atol 1e-6). This is a mechanical test, not convergence or clinical performance evidence.

Temporary adapter-load compatibility measure (PEFT #4242 and safetensors #988): the existing `PeftModel.load_adapter(..., torch_device="cpu")` argument is applied only to the LoRA model instance during the unchanged Trainer resume call; final adapter reloads use the same explicit argument through `from_pretrained`. CPU staging is file deserialization, not training fallback. All device placement, resumed steps, optimizer/scheduler restoration, loss and parameter parity assertions remain mandatory. The pinned CPU job mocks only PEFT's adapter-loader device discovery as `privateuseone` (not TPU computation), runs the shared control and retains the direct unsupported-device negative control with the actual saved checkpoint. Remove the temporary staging shim when the pinned upstream loader supports out-of-tree devices and native qualification demonstrates that it is no longer needed. The current parity control does not independently establish native TPU RNG restoration: the pinned Transformers Trainer RNG helpers omit the generic/native TPU path. Keep that qualification claim open until a direct device RNG check and a relevant stochastic resume case pass; unchanged Trainer invocation alone is not evidence that every RNG state was restored.

The `serialized_rng_v1` control independently saves/reloads opaque device RNG state after consumption and checks exact uniform/dropout replay against a no-restoration negative. A scoped SFTTrainer subclass uses the supported device-module RNG API at Trainer's existing checkpoint save/restore hooks, after resume batch skipping. LoRA dropout is explicitly 0.05; live adapter/optimizer/scheduler state, actual consumed batches and newly executed resumed losses are checked. Bounded comparison records survive a failed parity assertion; successful receipts require consistent evidence and a zero child exit. Qualify this exact source on the trusted receiving CPU job before one protected native request. Same-process replay does not establish fresh-process restart, and CPU evidence does not qualify native RNG.

CPU: the trusted-push CPU job runs the shared script using the existing pinned environment. Hardware: only after the CPU control passes and owner approves one further allocation, change the protected request to `v5e1-train`. It runs the existing native probe first and then executes the identical control in the installed virtual environment, without a second allocation. The parent Colab kernel relays only allowlisted child stdout/stderr markers, launch status and numeric child exit status. A successful child must supply exactly one schema-validated numeric receipt; it is checked again by the runner before publication. Nonzero child exit or signal, malformed/duplicate receipt, or launch failure fails closed. Both the training marker and validated numeric receipt are required; no raw logs or model weights are uploaded. Credential-free regression tests execute the generated training tail using a real synthetic child and a Jupyter-like Python output stream isolated from inherited OS file descriptors. The existing 15-minute outer limit may expose TPU compile or execution latency; failure is retained, not automatically retried. BF16 and full-size pretrained LFM3 remain separate future gates. No upstream publication.

## Two-tier qualification policy

Tier 1 runs on pushes and PRs targeting this fork's qualification branch, using GitHub-hosted CPU runners with no credentials or hardware allocation; only the trusted-push tiny public random checkpoint control downloads model files. Reuse the existing config/numerics/distribution suite (including split-shard tests), credential-free Colab regressions, hash-pinned native-control installation, one targeted TorchDynamo eager/fullgraph check and meta shape check of the existing loss kernel, and TRL argument parsing. Do not regenerate requirements on every push. These are CPU checks, not TorchTPU or XLA emulation.

Tier 2 uses the existing native Colab request and protected environment, only after explicit quota approval. No torch_xla, JAX, TensorFlow, automatic nightly allocation, new distributed backend or self-hosted runner setup for this single-chip MVP. Add explicit pytest hardware markers when actual hardware tests are introduced; the current standalone probe stays outside the ordinary CPU suite. Real TPU placement, BF16 parity, lowering, LFM3 training, save/reload and resume remain hardware gates. Keep the core branch and upstream contributions free of this harness.

### Fork-only public V5E1 lifecycle experiment

`v5e1-public` is a separate explicitly owner-approved diagnostic, not a training mode. It uses the existing protected ADC/quota setting and official public API, one fresh standard V5E1 spec, a private runtime ID derived from the workflow run/first attempt, one UUID4 request ID, one create POST, bounded operation GETs, verified matching resource GET and exact DELETE. No second allocation, kernel, data or model. Auth refresh replay and HTTP retries/redirects disabled; hardware attempt >1 refused for all modes. Existing usage, spend, inventory, protected environment and exact CPU-source gates remain mandatory. Probe outer 10 min, cleanup outer 120 s plus existing always-run fallback, existing 25 min protected job cap. No unbounded operation wait. Only positive terminal operation identity permits deletion; on ambiguous request or ownership, do not terminate an unidentified runtime, even if a snapshot is empty. If the runner is lost, the owner must reconcile the exact runtime derived from the run ID/attempt (private), public/legacy inventories and any pending operation before further allocation. No proxy token, resource identifiers, raw responses or exact balance retained in public evidence. Runtime deletion is distinct from closing a kernel session; deleting the owned VM releases its sessions. Public-API lifecycle success is not native execution or resolution of a legacy HTTP 502. Retire this diagnostic once released maintained Colab CLI supports the same lifecycle.

### Accelerator-neutral public execution smoke (fork-only)

Only one explicit, separately scoped request at a time: `cpu-public-smoke` (standard NONE), `t4-public-smoke` (standard T4), `a100-public-smoke` (standard A100), `l4-public-smoke` (standard L4), `v5e1-public-smoke` (standard V5E1), or `v6e1-public-smoke` (standard V6E1). The existing `v5e1-public` remains lifecycle-only. Reuse the public create/get/delete and existing ColabRuntime kernel client; no second allocation, no --keep, no credential forwarding or user/clinical dataset. CPU/GPU exercise actual preinstalled PyTorch tensors and backward, each GPU checks the requested device model, TPU reuses hash-pinned native probe. A passing smoke is not Liquid Finetune training. One deliberate allocation per target with 10-minute probe/120s cleanup, protected environment, no automatic retry, positive idle/empty usage and both inventories, exact ownership and release. Strict connection host/HTTPS validation; unrecognized URL fails closed. Only fixed workload markers and measured elapsed stage durations are public. No new dependency. The receiving CPU job now runs the pinned shared repository-standards Presidio/Gitleaks full source/history scan in a separate credential-free step; a blocking result stops exact-source hardware qualification. That scanner is not an anonymization guarantee or a complete vulnerability audit. See harness plan and scope/approval records.

### Provisioning refusal diagnostics

A public create HTTP success can still be followed by terminal RPC 9 (`FAILED_PRECONDITION`). The [Colab create API](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/create) documents a specific reason in operation error details (`google.rpc.ErrorInfo`), and its [runtime tool documentation](https://developers.google.com/colab/api/reference/mcp/tools_list/create_runtime) lists capacity, usage quota and active-runtime limits as possible causes. The probe now distinguishes missing, malformed, ambiguous, recognized and unrecognized ErrorInfo, identifies the Google infrastructure or Colab service domain, and publishes exact reason codes only from the existing fixed allowlist. It can emit a bounded `capacity`, `quota` or `runtime_limit` lexical hint from a valid structured reason constant; these hints are not confirmed interpretations or a claim that any particular synthetic code is actually returned by Google. No raw reason outside the allowlist, operation/resource ID, metadata, message or token is printed. An owner inspecting a known operation locally may use the authenticated [operations.get API](https://developers.google.com/colab/api/reference/rest/v1/operations/get) to inspect the exact reason/domain privately, without creating another runtime. The old T4 refusal remains unknown; do not retry automatically or infer capacity from eligibility. The auth-only public inventory and standard-spec checks are point-in-time and do not establish availability.

A100 and L4 are explicit alternative GPU targets, not fallback policies. Read-only eligibility uses the same runtime-spec response; eligible does not imply live capacity. Request at most the separately approved target, with fresh exact standard spec, positive idle budget and both inventories empty. A refusal does not authorize retry or substitution. The A100/L4 smoke executes the same small CUDA tensor and backward check, with a model-name token assertion (e.g. L4 must not match L40); no fine-tuning, large downloads or altered time limits. Immediate account-net debit is not attributed billed compute.

The V6E1 public smoke reuses the exact existing hash-pinned native TPU probe, passing the explicit V6E1 target and digest. The probe checks actual device type, one chip, expected hardware name, Accelerate placement and a tiny backward computation. It is not a legacy V6E1 allocation retry or LFM3 training. A standard eligible V6E1 spec, positive idle budget, empty inventories and protected approval are required; no substitution or retry. The existing 180-second kernel and 10-minute probe limits remain unchanged. Failure or timeout is not native qualification.

### Bounded GPU availability campaign

G4 is an explicit standard-shape GPU smoke target (`g4-public-smoke`), not a fallback. Verify the provider runtime spec and NVIDIA RTX PRO 6000 device name; reuse the existing tiny CUDA workload. Qualification and PR runs remain disarmed (`auth`). The Colab-domain ErrorInfo reason `NO_RUNTIMES` may be relayed verbatim without identifiers; it indicates provisioning refused, not a proven distinction between pool capacity and account allocation policy.

The owner-authorised window uses the existing protected GitHub Actions runner, one request at a time, at least 30 minutes between requests, rotating G4/T4/L4/A100 for at most eight attempts within four hours. Use a request-only commit on this qualification branch after successful exact-source CPU checks. Do not rerun. Between attempts return the request to `auth`; require a successful read-only idle-budget and inventory check. Continue only after a terminal `NO_RUNTIMES` receipt, exact runtime absence and empty public and legacy inventories. Stop on the first passing workload with verified release, any unknown reason, any cleanup ambiguity, a concurrent owner, an unexpected head, or expiry. Reconcile the original operation on timeout without another create. No persistent repo cron, training, billing, permission, or upstream changes.
