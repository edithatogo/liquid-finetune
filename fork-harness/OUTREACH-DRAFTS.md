# Human-review upstream contribution drafts

Updated 8 December 2026 (Australia/Brisbane). **DRAFTS — not submitted.** Infrastructure work is operational in the fork; full native TPU training and upstream acceptance are open. Human publication only; no external submission or credentials changes authorized. Recheck current policies, duplicate threads and exact receiving base before publishing.

## A. Google Colab CLI Discussion — ready for human review

Destination: https://github.com/googlecolab/google-colab-cli/discussions/new (prefer General or Show and tell; use an existing thread if a better match is found).
Current contribution policy: https://github.com/googlecolab/google-colab-cli/blob/10b320144b073b6fba0d637b873aada12f609e5c/CONTRIBUTING.md — external PRs declined, Discussions preferred.
Related: #260 remains open, head 5d3c4769a7558841037c52254d2a708dbb3eea4b; #273 and colabtools#6377; existing Discussion "Bug: assign ReadTimeout can leave a live orphan assignment; reconcile before retrying". Targeted public Discussions review, not exhaustive. 

**Title:** Protected GitHub Actions with Colab: public API lifecycle, refusal diagnostics and verified teardown

I've been testing small, explicitly approved Colab workloads from GitHub Actions as part of research on native accelerator fine-tuning. I wanted to share a reproducible integration pattern and ask whether it fits the public API migration in #260.

**Environment:** Python 3.12, google-colab-cli 0.8.1, authorized-user Application Default Credentials (ADC) in a protected GitHub environment. A separate existing approved quota project was needed for the public API. With the API enabled and the job-scoped `GOOGLE_CLOUD_QUOTA_PROJECT` configured, the read-only public and tunnel checks returned successfully. No billing or IAM change was needed in this particular setup. This is not a recommendation to place personal credentials in untrusted CI.

Because 0.8.1 still uses legacy provisioning, the fork temporarily exercises the documented public REST lifecycle with the existing authenticated session and CLI kernel client on the **same** runtime. The code is not a replacement CLI.

**Observed results (7 December 2026 UTC):**

| Test | Result |
| --- | --- |
| [CPU](https://github.com/edithatogo/liquid-finetune/actions/runs/47809802980) | PyTorch forward/backward and exact verified release |
| [T4](https://github.com/edithatogo/liquid-finetune/actions/runs/47878857591) | CUDA forward/backward; provisioning 5.43 s, execution phase 10.60 s, release phase 0.87 s; verified exact release |
| [G4](https://github.com/edithatogo/liquid-finetune/actions/runs/47846538923), [L4](https://github.com/edithatogo/liquid-finetune/actions/runs/47859606410), [A100](https://github.com/edithatogo/liquid-finetune/actions/runs/47865872529) | Create HTTP 200 followed by terminal RPC 9, Colab ErrorInfo `NO_RUNTIMES`; no workload or observed owned runtime |
| [V5E1](https://github.com/edithatogo/liquid-finetune/actions/runs/47801859278) | Public create/get/delete passed; no workload in that experiment |
| [V6E1](https://github.com/edithatogo/liquid-finetune/actions/runs/47833728138) | Terminal RPC 4; historical release unverified, subsequent [read-only inventory](https://github.com/edithatogo/liquid-finetune/actions/runs/47833780817) empty |

The first bounded hosted GPU window saw five refusals and then the successful T4 run. Earlier T4 refusals and later T4 success on the same account demonstrate intermittent availability, not a permanently missing configuration toggle. The latest [read-only check](https://github.com/edithatogo/liquid-finetune/actions/runs/47916031454) showed all six standard accelerator types eligible and both inventories empty. Eligibility is not a capacity reservation. The reported immediate account-net changes were 0.00 CU at 0.01 CU precision; these are not runtime-attributed billing receipts.

The safe CI pattern is: credential-free source qualification, an explicitly approved protected job, positive idle usage and empty inventories, one identified create request with a unique request ID, bounded polling, exact runtime identity/specification check, a short workload, exact owned deletion and independent inventory verification. Refusals or uncertain ownership are recorded rather than retried automatically. Raw tokens, runtime identifiers, exact account balances and remote logs are not published.

Related: #260 (public API lifecycle), #273 (legacy allocation failures), and googlecolab/colabtools#6377 (capacity constraints). We are not proposing that `NO_RUNTIMES` proves any particular account policy or that CI should bypass Colab allocation limits.

**Questions**

1. Is this use of the public-created runtime with the existing CLI execution client aligned with the intended supported path in #260?
2. Could the maintained CLI expose terminal RPC status and safe structured ErrorInfo reason codes such as `NO_RUNTIMES`, separating access/eligibility from actual provisioning?
3. Would documentation for a protected, bounded CI example and operation reconciliation after timeout be useful, or is there an existing recommended pattern?

Reproduction: [runbook](https://github.com/edithatogo/liquid-finetune/blob/43b8ae016f57a61779b6a6916c8625f49efa9f3c/fork-qualification/README.md), [temporary lifecycle code](https://github.com/edithatogo/liquid-finetune/blob/43b8ae016f57a61779b6a6916c8625f49efa9f3c/fork-qualification/public-v5e1-lifecycle.py), [versioned experiment register](https://github.com/edithatogo/liquid-finetune/blob/2694c40d92e5f06043611992e461c660ce58f686/fork-harness/experiments.json). Happy to adapt the example to the maintained API and retire the temporary lifecycle code once a suitable release is available.

## B. Liquid maintainer issue — ready for human review

Destination: https://github.com/Liquid4All/liquid-finetune/issues/new
Current main: f773cb715c34320d587f6c456ec0c031330c87c4. Reviewed AGENTS, README, tests/README, pyproject, pre-commit; #62 and #63 overlap with native runtime/data. No matching TPU issue/PR found in targeted searches, not an exhaustive review of all Discussions or organisation policies.

**Title:** Scope inquiry: optional Colab qualification recipe and single-chip native TorchTPU support

Would you be interested in a small optional Colab-backed qualification recipe and, as a separate follow-up, native single-chip TPU support for LFM text SFT/LoRA?

The current CUDA and ROCm profiles should remain unchanged. I would prefer to build on the runtime work in #62 rather than introduce a competing launcher, and preserve the dataset-split handling in #63.

**Evidence so far**

- [Native V5E1 device probe](https://github.com/edithatogo/liquid-finetune/actions/runs/47707997726): actual TorchTPU placement, Accelerate integration and a small numerical backward test, with verified release.
- [Tiny random LFM3 control](https://github.com/edithatogo/liquid-finetune/actions/runs/47728198851): five fresh native LoRA optimizer updates completed, but checkpoint resumption failed before resumed steps. This was an independent TRL/PEFT control, not execution through Liquid Finetune.
- [Matched CPU control](https://github.com/edithatogo/liquid-finetune/actions/runs/47730624563): five-step LoRA and full SFT, checkpoint reload and resumption, with exact within-device resumed parameter parity. CPU staging of adapter deserialization addresses a reproduced device-string rejection in the dependency stack; the workaround is not yet native-qualified.
- [Hosted CPU](https://github.com/edithatogo/liquid-finetune/actions/runs/47809802980) and [T4](https://github.com/edithatogo/liquid-finetune/actions/runs/47878857591) public-API runtime smoke tests executed real forward/backward workloads with exact release. These are infrastructure tests, not end-to-end Liquid training.
- [Receiving fork qualification](https://github.com/edithatogo/liquid-finetune/actions/runs/47845704741): 45 orchestration, 11 lifecycle, 8 evidence and 293 existing Liquid regression tests passed. This does not establish native TPU training or the complete upstream test suite.

**Proposed scope**

1. Optional, minimal Colab example or linked recipe for explicitly approved, bounded qualification workloads, reusing the maintained CLI/public API lifecycle. No automatic spend on PRs, mandatory Colab dependency, patient data, or changes to existing CUDA/ROCm execution.
2. Separately, qualify an isolated native TorchTPU profile (existing Python 3.12 control with torch 2.11, torch-tpu 0.2.0, Accelerate 1.16, Transformers 5.21, TRL 1.9 and PEFT 0.22). Use the existing native trainer/runtime, SDPA and standard AdamW initially. Only modify a genuinely reproduced compatibility boundary.
3. Require actual native Liquid SFT/LoRA execution, checkpoint reload and resumed updates, device placement and numerical checks. Native RNG restoration and stochastic resume, BF16, larger pretrained models, distributed training and vLLM rollouts remain separate qualification gates.

The [fork runbook](https://github.com/edithatogo/liquid-finetune/blob/43b8ae016f57a61779b6a6916c8625f49efa9f3c/fork-qualification/README.md) and [experiment register](https://github.com/edithatogo/liquid-finetune/blob/2694c40d92e5f06043611992e461c660ce58f686/fork-harness/experiments.json) record evidence and limitations. The Colab public lifecycle migration is being worked on upstream in googlecolab/google-colab-cli#260; there is no proposal to vendor our temporary client or research harness.

Would you prefer a linked external recipe first, or a small optional example in this repository? For native TPU support, should a contribution wait for #62 to land, or is there an intended extension point/base you would recommend? I would keep the PRs independent unless a shared minimal change is needed.

## C. Corresponding optional recipe PR — body prepared, patch not yet qualified

**Title:** docs: add an optional protected Colab qualification recipe

**Proposed changes (draft before implementation; do not submit as a completed PR)**

Add a concise, optional example for running a bounded public synthetic workload on an explicitly approved Colab runtime. Reuse the maintained Colab CLI interface where available, or link to the already-qualified external recipe with its precise client-version limitation. Do not introduce a second scheduler or copy the fork's experimental lifecycle implementation into Liquid Finetune.

- Explain prerequisites, credential-free preflight, protected approval, fresh eligibility/usage/inventory checks and verified release.
- Include an existing small synthetic smoke workload or link to the pinned reproduction. Keep CUDA/ROCm profiles, training paths, dependencies and existing default CI unchanged.
- State that CPU and T4 execution have been demonstrated in the external fork, while the public V5E1 result was lifecycle-only and native TPU training remains experimental.

**External supporting evidence (not tests of the proposed diff)**

- [CPU smoke](https://github.com/edithatogo/liquid-finetune/actions/runs/47809802980): passed, exact release.
- [T4 smoke](https://github.com/edithatogo/liquid-finetune/actions/runs/47878857591): passed, exact release.
- [Current fork receiving CPU checks](https://github.com/edithatogo/liquid-finetune/actions/runs/47845704741): passed.
- [Versioned runbook](https://github.com/edithatogo/liquid-finetune/blob/43b8ae016f57a61779b6a6916c8625f49efa9f3c/fork-qualification/README.md) and [register](https://github.com/edithatogo/liquid-finetune/blob/2694c40d92e5f06043611992e461c660ce58f686/fork-harness/experiments.json).

**Required before marking ready for review**

- Maintainer agreement on location and scope, including whether a linked recipe is preferred.
- Clean candidate from then-current receiving main; only approved documentation/example paths. No fork credentials, research harness, raw logs, generated checkpoints or mandatory cloud spending.
- Verify example commands against the maintained CLI release; if relying on a fork-only public lifecycle, clearly describe it as external evidence, not a released CLI feature.
- Run the receiving repository's relevant config/numerics/quantization tests and pre-commit; record exact candidate SHA and outcomes. Validate the documented execution path and release under separately approved scope if claiming candidate-native operation.
- Link the maintainer-approved issue and disclose remaining limitations. No clinical-performance or production-readiness claim.

**Non-goals:** native TPU backend, end-to-end Liquid training certification, continuous hardware allocation, new dependency stack, changes to upstream defaults.

Status: proposed PR text only. No candidate branch, final diff, test results for that diff, issue number, or publication approval yet.

## D. Subsequent native TPU PR — explicitly deferred

**Title:** feat: support single-chip native TorchTPU text SFT and LoRA

**Deferred PR outline — not ready for submission.** Base must be current receiving main or another base explicitly requested by Liquid maintainers. #62 is open at 7af946c6b12cb30923d21f075094611da6b3010e; do not make an upstream submission depend on its unmerged commits without agreement.

The smallest eventual native change should use the existing runtime planning/local trainer and an isolated locked profile, preserve CUDA/ROCm manifests, and fail clearly for unsupported options. Only include changes required by actual native Liquid reproductions. Do not claim a new runtime or dependency patch until the corresponding residual defect has been reproduced.

Acceptance: native V5E1 actual Liquid text SFT/LoRA, five finite optimizer updates, real gradient and parameter placement, changed weights, checkpoint/adapter reload and resumed steps, numerical parity with defined tolerances; full SFT separately if claimed. Native-device RNG restoration and stochastic resume must be independently established before claiming stochastic checkpoint parity. Use existing tests, supported dependencies, immutable fixture/lock and receiving regression/pre-commit checks. Record candidate SHA, inputs, hardware, receipts and known limitations. Separate BF16, pretrained-size, multi-chip, VLM/GRPO and rollout work.

Current blockers: native checkpoint resume after CPU-staged adapter load unqualified; native RNG path unqualified; full Liquid launcher not executed on TPU; no maintainer scope agreement; no final candidate patch.

## E. Maturity and publication checklist

| Area | Current evidence | Remaining gate |
| --- | --- | --- |
| Protected CI infrastructure | CPU and T4 public smoke and release passed; fork PRs 1–5 merged | Maintainer scope and maintained client recipe; no default-spend integration |
| Public TPU | V5E1 lifecycle-only; V6E1 RPC 4, release unverified; later inventories empty | Actual native public-path execution; no historical release claim from a later empty list |
| Native TPU training | Legacy V5E1 probe passed; five fresh LoRA updates | Resume with staging, full SFT, direct native RNG restoration and actual Liquid execution |
| Security | Scoped lint and regression checks passed | Review six default-suppressed workflow findings, artifact/dependency provenance and exact published diff; not full security certification |
| Provenance | Immutable runbook and register; 148 Actions runs/150 attempts at recorded snapshot | Recheck evidence and publication policy; actual billed CU unknown |
| Submission | No external publication receipt; no candidate branch/diff | Human approval and actual issue/PR association; avoid duplicates |

No campaign ownership change, no request-file change, no new allocation, no upstream write. The prior drafts and historical claims remain in Git history.

## F. Optional follow-up: provider usage and training efficiency receipts

**Status:** proposed future issue, independent of the initial Colab recipe and native TPU support. Not submitted. Recheck #62 and current maintainer priorities before opening; no additional requirement on the core training path.

**Proposed title:** Optional provider-usage receipts alongside existing experiment tracking

**Proposed body:** Liquid Finetune already supports W&B and Trackio in `training/utils/logging.py`, Trainer's `report_to` in `training/sft.py`, and a Ray reporting seam in `distribution/runtime.py` (local report is a no-op). Existing Modal/SLURM/KubeRay backends make an optional, provider-aware resource receipt a more useful extension than a Colab-only tracker. The protected Colab lifecycle experiment [47801859278](https://github.com/edithatogo/liquid-finetune/actions/runs/47801859278) measured immediate net account debit 0.00 CU and verified release, without training; this is not actual billed units or throughput. Could an opt-in external usage receipt, correlated with an existing logical training run and individual attempt, complement current metrics? Start with the existing Colab usage command, before allocation and after verified cleanup (including failed attempts), preserve unknown/late/ambiguous billing, and only use official provider data when available. Do not require additional credentials in remote training, expose balances or endpoint identifiers, or add a new tracker/FinOps framework. If a tracker is enabled, attach only sanitized summary fields via its existing interface after accounting; if disabled, retain local sanitized JSON. Do not re-open an ended tracker or pretend missing observations are zero. Do not double-count resumed runs. Scope actual cost adapters for other providers only when justified.

**Acceptance for a later small PR:** receipt links exact code, hardware, run/attempt, outcome and release; provider units, attribution and measurement interval explicit; optional measured duration/steps/tokens and efficiency ratios with valid denominator; unknown values null; tests cover tracker disabled, failed/aborted work, delayed/unknown debit, resume/attempt deduplication and privacy, and do not suppress cleanup failure. Existing training behavior/dependencies unchanged. This is an optional extension, not a blocker to the initial recipe or native TPU qualification.

## G. Dependency contribution disposition

Do not duplicate existing PEFT #4242/Safetensors #988 reports. Retain the scoped CPU staging workaround pending native qualification. Trainer RNG omission was characterized using CPU helper dispatch; direct native stochastic evidence is required before a dependency contribution. No new dependency patch is proposed here.
