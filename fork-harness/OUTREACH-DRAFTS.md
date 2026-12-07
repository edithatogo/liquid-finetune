# Human-review contribution drafts and maturity checklist

Updated 7 December 2026 (Australia/Brisbane). **Not submitted.** Receiving policy and current related work must be rechecked immediately before human publication. Do not submit external PRs where prohibited. No maintainer has approved scope. The fork remains a research/qualification lane, not an upstream patch.

## A. Liquid Finetune maintainer scope inquiry

**Destination:** Liquid4All/liquid-finetune, subject to current contribution rules.

**Proposed title:** Optional protected Colab-backed training and qualification recipe (CPU/GPU/TPU)

**Proposed body**

Would a small optional Colab-backed training example be useful in Liquid Finetune, independent of the ongoing native runtime changes in #62? The existing Google Colab CLI already accepts CPU, GPU and TPU targets, so I would reuse that interface rather than add another backend scheduler or orchestration framework. The proposed example is manual opt-in, has credential-free validation, an isolated protected environment, a single bounded allocation, account-level usage checks and positive runtime release verification. It would use a pinned public/synthetic fixture, not medical data, credentials or model weights in CI artifacts.

Current evidence: [native V5E1 probe](https://github.com/edithatogo/liquid-finetune/actions/runs/47707997726) demonstrated actual TorchTPU placement and forward/backward checks with verified release. [Tiny LoRA run](https://github.com/edithatogo/liquid-finetune/actions/runs/47728198851) completed five native optimizer steps but failed before resumption. [Pinned CPU control](https://github.com/edithatogo/liquid-finetune/actions/runs/47801250453) passes matched tiny LoRA/full SFT checkpoint reload and resume, with exact within-device resumed-parameter parity and existing regression tests. [Protected auth](https://github.com/edithatogo/liquid-finetune/actions/runs/47795773069/attempts/2) establishes the public API quota configuration, and [public lifecycle diagnostic](https://github.com/edithatogo/liquid-finetune/actions/runs/47801859278) establishes one standard V5E1 create/get/delete with empty final public/legacy inventories. It used official public REST with existing Google Auth, not released CLI public provisioning; no kernel/training. The account-level net debit snapshot was 0.00 CU, not attributed billing. The legacy 502 issue remains distinct. Remote CPU/GPU smoke and Liquid launcher end-to-end are not yet verified. Native resume/full SFT, direct device RNG and matched cross-device evidence remain open. No broad CPU/GPU/TPU training-support claim.

I propose two independently reviewable scopes: (1) general optional Colab-backed recipe/qualification, using maintained CLI and safe lifecycle controls with remote CPU smoke and optional one representative GPU smoke if warranted; (2) native TPU compatibility aligned with receiving #62 architecture, only demonstrated residual runtime/dependency changes after native training/resume evidence, preserving CUDA/ROCm locks and #63 split isolation. Would maintainers prefer a linked external recipe first, or a small in-repository example? What should be the supported hardware/CI scope?

**Corresponding PR outline (not ready):** one concise optional recipe/example and documented manual validation path using existing maintained CLI, no new mandatory CI dependency, no secrets or spending on PRs, no wholesale copy of fork workflows/harness. Acceptance: actual remote CPU smoke, exact release and safe cost observation, existing receiving regression/pre-commit pass; optional GPU smoke before explicit verified GPU claim. A separate TPU patch should be based on receiving main after #62/maintainer decision, demonstrate actual native Liquid execution and checkpoint/resume; no speculative new accelerator abstraction. Apply existing clean-worktree patch gate and attribution/licence review. No PR created.

## B. Google Colab CLI Discussion draft

**Destination:** googlecolab/google-colab-cli Discussions or an existing thread if maintainers prefer. [Current CONTRIBUTING](https://github.com/googlecolab/google-colab-cli/blob/3754c41f37bfdafd82023ae6855420853a27306c/CONTRIBUTING.md) says external PRs are not accepted. Avoid duplicate issues or PRs. Existing #260 and #289 cover public API migration; #282 and #292 describe similar legacy GPU allocation failures.

**Proposed title:** Bounded protected GitHub Actions runtime lifecycle: V5E1 legacy allocation failures and public API success

**Proposed body**

We have been qualifying ephemeral Colab accelerator workloads in GitHub Actions with CLI 0.8.1, using an isolated protected ADC and approved quota project. [Earlier V5E1 native probe](https://github.com/edithatogo/liquid-finetune/actions/runs/47707997726) demonstrated actual native TorchTPU device placement and backward numerical checks and verified release. The shared tiny training control reached five native LoRA steps, but native resume remains open; this is not a claim of complete training support.

Three independent single legacy assignment requests returned HTTP 502 before remote execution (240.926, 240.785, 240.940 s; [first](https://github.com/edithatogo/liquid-finetune/actions/runs/47731913106), [second](https://github.com/edithatogo/liquid-finetune/actions/runs/47744512802), [third](https://github.com/edithatogo/liquid-finetune/actions/runs/47792930251)). All had empty initial inventory, zero assignment retries and 600-second HTTP timeout. No endpoint was identified, subsequent inventories were empty, historical release and spending remain unknown. Similar timing is not proof of a particular provider timeout. The third experiment did not propagate the successful Mac quota configuration; we stopped identical legacy requests.

The read-only public API initially returned HTTP 403 SERVICE_DISABLED despite full scope. With an existing authorized unbilled project, API enabled and job-scoped GOOGLE_CLOUD_QUOTA_PROJECT, [protected auth](https://github.com/edithatogo/liquid-finetune/actions/runs/47795773069/attempts/2) reproduced both API checks OK, HTTP 200 and V5E1 eligibility without ADC rotation. Since released CLI 0.8.1 still uses legacy create/delete, we qualified one fork-only official REST lifecycle using existing Google Auth session, no extra dependency or training: [run](https://github.com/edithatogo/liquid-finetune/actions/runs/47801859278) create HTTP 200, terminal operation success, exact V5E1 identity GET, delete HTTP 200, exact GET 404, empty public and legacy inventories. Observed net account debit 0.00 CU at two-decimal CLI precision; delayed cost/attribution unknown. This is evidence for alternate public provisioning, not a fix to legacy allocation or proof of remote execution through the public path. We intend to retire the diagnostic once the maintained public lifecycle is released.

Operational pattern: credential-free CPU/source qualification, trusted protected environment and explicit spend gate; fresh positive-balance/idle/empty checks and both inventories; one identified create with UUID4 request ID, bounded operation polling, no automatic mutation replay; exact owned deletion and independent server verification, before/after usage; fail closed if ownership/operation/release uncertain. No raw credential, proxy token, endpoint identifier, exact balance, model weight or clinical data in public logs. [Fork runbook](https://github.com/edithatogo/liquid-finetune/blob/fork/tpu-baseline-qualification/fork-qualification/README.md) and [versioned experiment register](https://github.com/edithatogo/liquid-finetune/blob/fork/contribution-harness/fork-harness/experiments.json) preserve exact provenance and limitations.

Does this protected ephemeral pattern fit planned #260/#289 support, and is there a preferred maintained way to attach the existing CLI execution path to a public-created runtime without allocating a second VM? We can provide sanitized evidence; no competing client or external PR proposed.

## C. Maturity and reproducibility checklist

| Area | Evidence now | Gate before a reusable contribution |
| --- | --- | --- |
| Transport | Legacy native success historically; three legacy 502 failures; public V5E1 lifecycle success | Adopt released maintained public lifecycle or qualified same-runtime execution; retire temporary diagnostic |
| Hardware matrix | Hosted CPU actual controls; historical native V5E1; GPU path upstream | One actual remote CPU smoke; optional representative GPU smoke before explicit verified GPU claim; actual V5E1 training/resume |
| Lifecycle | No keep; CLI finally + exact release verification; public identified operation/GET/delete/empty lists | Runner-loss recovery procedure, reconcile pending operation/identity; avoid historical workflow reruns; never stop unrelated sessions |
| Budget | Positive/idle/empty guard; live public debit 0.00 at snapshot | Observed costs per useful test, delayed-charge reconciliation, owner-approved explicit limits; no misleading zero-cost or hard spend-cap claims |
| Security | Protected environment, pinned action refs, isolated HOME, no raw logs or secrets in PR, synthetic fixture | Check receiving branch protections, dependency provenance/hash pins and review any artifacts; do not forward secrets to remote code |
| Numerical | Pinned FP32 tiny matched CPU LoRA/full SFT exact resume, native placement/LoRA partial | Same-runtime native resume/full SFT, cross-device tolerances, independent native RNG restoration, BF16 and full-size only after gates |
| Documentation | Canonical JSON, PLAN, historical EXPERIMENTS, Mac permission receipt, README and this draft | Compact public recipe with clear prerequisites, cost/release recovery, exact revisions, reproducible commands, acceptance tests, limitations and licences |
| Receiving PR | Targeted fork CPU tests passed; no upstream candidate or external publication | Maintainer scope, clean receiving-main branch, original policies, full relevant tests/pre-commit, patch budget, human review |

Flow (qualification, not an automated retry policy):

```mermaid
flowchart TD
 A[Explicit request and CPU source proof] --> B[Protected auth and usage gate]
 B --> C{Empty inventories and eligible spec?}
 C -->|No| D[Refuse; record evidence]
 C -->|Yes| E[One identified allocation]
 E --> F{Terminal ownership verified?}
 F -->|No| G[Fail closed; manual reconciliation]
 F -->|Yes| H[Bounded workload when authorized]
 H --> I[Exact owned runtime deletion]
 I --> J{Release verified?}
 J -->|No| G
 J -->|Yes| K[After usage snapshot and evidence receipt]
 K --> L[Disarm; read-only inventory]
```

For lifecycle-only experiment 47801859278 the workload node is skipped. No public kernel or training validation from this run. A released maintained client should provide the shared lifecycle for CPU/GPU/TPU; do not generalize the temporary diagnostic into a new framework. No automatic retry or recurring hardware expenditure. Retain known unknowns. Independent remote CPU smoke and GPU optional test require explicit scoped approval; do not select V6E1 merely because eligible. Prefer a single useful combined smoke/training workload on an owned runtime after the lifecycle is qualified, release when done, no repeated installation for avoidable experiments.

## D. Dependency contribution disposition

Do not duplicate existing PEFT #4242/Safetensors #988 reports. Retain existing scoped CPU adapter deserialization until the upstream correction qualifies. Trainer RNG omission is characterized in CPU helper dispatch; actual native/stochastic evidence is required before a claim or candidate. PEFT requires triage approval. No external issue, comment, Discussion, PR, or publication is authorized by these drafts.
