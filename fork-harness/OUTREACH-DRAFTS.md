# Human-review upstream contributions — concise publication candidates

Updated 8 December 2026 (Australia/Brisbane). **Mixed publication state.**
Liquid issue [#64](https://github.com/Liquid4All/liquid-finetune/issues/64) was
published on explicit owner instruction, with AI-assistance disclosure. Colab
Discussion remains a draft; no upstream PR opened. The one-off issue submission
does not alter the standing publication rule in [AGENTS.md](AGENTS.md). The initial Colab infrastructure is operational
in this fork, not a released CLI feature or qualified native Liquid TPU backend.
Read the short proposed posts separately from the evidence and reviewer notes
below. Recheck duplicate Discussions and policy immediately before publication.

## A. Colab CLI Discussion — proposed post

Destination: https://github.com/googlecolab/google-colab-cli/discussions/new
(prefer General/Show and tell, or relevant existing Discussion).

**Title:** Using Colab's public runtime API for reproducible, bounded GitHub Actions workloads

I've been exploring Colab for occasional accelerator-backed research and CI,
particularly native TPU qualification. In parallel with the public lifecycle
work in #260, I have tested an experimental protected GitHub Actions recipe
that uses the documented runtime API and the existing CLI kernel client on
the same runtime (Python 3.12, CLI 0.8.1).

The [CPU](https://github.com/edithatogo/liquid-finetune/actions/runs/47809802980)
and [T4](https://github.com/edithatogo/liquid-finetune/actions/runs/47878857591)
tests ran actual PyTorch forward/backward computation and verified release.
Public V5E1 create/delete also passed (no computation in that experiment).
An API-enabled, authorized quota project with job-scoped
`GOOGLE_CLOUD_QUOTA_PROJECT` resolved initial API access in this setup.

Related to #273 and googlecolab/colabtools#6377, eligible G4, T4, L4 and
A100 requests returned terminal RPC 9 with Colab-domain `NO_RUNTIMES`.
T4 later succeeded. Eligibility is not a capacity reservation, and this
does not identify whether shared capacity or allocation policy caused
the refusals.

The recipe also addresses the failure boundary raised in Discussions #141
and #309: explicit approval, a unique request/runtime ID, bounded polling,
exact runtime identity, and independently checked cleanup; after an
ambiguous timeout, record the outcome and reconcile before proceeding
rather than creating another runtime. No privileged secrets in untrusted
PR workflows or attempts to bypass allocation limits.

**Would a small, documented opt-in CI example be useful, and what is the
preferred maintained execution interface as #260 evolves?** A secondary
improvement could expose terminal structured ErrorInfo reasons without
publishing private response metadata.

[Pinned runbook and reproducer](https://github.com/edithatogo/liquid-finetune/blob/43b8ae016f57a61779b6a6916c8625f49efa9f3c/fork-qualification/README.md).
A separate [optional credential-free preflight](https://github.com/edithatogo/repository-standards/pull/389)
is now merged in our standards repository. It reuses the pinned contract
checks; it is disabled by default and has not been independently replayed.
It is not a claim of portable live Colab execution. The goal is a supported,
bounded lifecycle with reliable ownership and teardown, not guaranteed capacity.

I would be happy to adapt the example to the maintained CLI and retire the
temporary client, not maintain a competing lifecycle implementation.

## B. Liquid Finetune issue — published

Published: [Liquid #64](https://github.com/Liquid4All/liquid-finetune/issues/64)
(8 December 2026; maintainer scope response pending). The body below was posted
with an additional disclosure: _Drafting and experimental tooling were
AI-assisted; the linked evidence distinguishes native probes from qualified
Liquid execution._

**Title:** Proposal: optional native single-chip TorchTPU support for text SFT and LoRA

Would there be interest in single-chip native TorchTPU support for LFM text
SFT and LoRA? The runtime contracts proposed in #62 appear to provide an
appropriate foundation, building on the native single-GPU Trainer work
in #34/#41. I would preserve the CUDA/ROCm profiles and the split-isolation
behavior proposed in #63.

Preliminary, independently scoped compatibility experiments:

- [V5E1 native probe](https://github.com/edithatogo/liquid-finetune/actions/runs/47707997726):
  device placement, Accelerate and numerical backward computation passed.
- [Tiny random LFM3 LoRA control](https://github.com/edithatogo/liquid-finetune/actions/runs/47728198851):
  five native optimizer updates completed using TRL/PEFT, not the Liquid
  launcher; checkpoint resume failed.
- [Matched CPU control](https://github.com/edithatogo/liquid-finetune/actions/runs/47730624563):
  LoRA and full SFT reload/resume passed with exact within-device parameter
  parity under the deterministic control.

Adapter deserialization on an out-of-tree device overlaps with
huggingface/peft#4242, huggingface/peft#4243 and safetensors/safetensors#988.
I would qualify a supported dependency fix first, rather than add a
Liquid-specific loading workaround. The PEFT proposal awaits reopening
after maintainer approval; it has not merged. Native TPU resume and RNG restoration
are still outstanding.

The initial scope would be only the isolated TorchTPU environment and
genuinely necessary runtime compatibility changes, reusing the existing
trainer. No new trainer, scheduler, CI/CD or mandatory cloud dependency,
and no changes to existing CUDA/ROCm locks. BF16, distributed execution,
VLM, GRPO and larger-model performance are outside the initial scope.
The optional Colab qualification recipe can remain external.

**Would you welcome a narrowly scoped contribution, and is #62 the preferred
architectural foundation once available on the receiving base?**

[Versioned experiment evidence](https://github.com/edithatogo/liquid-finetune/blob/2694c40d92e5f06043611992e461c660ce58f686/fork-harness/experiments.json).

## C. Corresponding Liquid PR — minimal code-only candidate contract

**Deferred, not a completed patch.** The first upstream PR should address
one observed residual native-runtime compatibility defect, not add a
Colab recipe, research harness, CI workflow or new training abstraction.
The final title must describe the actual verified change; the provisional
scope is `feat: support native single-chip TorchTPU text SFT/LoRA` only if
both are actually qualified. Avoid claiming a feature if the patch fixes
only one boundary.

Provisional PR body (complete the fields from the actual candidate, not
from prior generic smoke tests):

- **Related issue:** [Liquid #64](https://github.com/Liquid4All/liquid-finetune/issues/64); maintainer agreement still pending.
- **Problem:** smallest native Liquid reproducer at exact receiving SHA;
  observed error or numerical discrepancy; owning module and dependency.
- **Change:** reuse existing runtime/trainer and supported dependency
  APIs. Add only necessary product code, targeted regression test and
  strictly necessary isolated dependency declaration/lock if demonstrated.
- **Validation:** actual RED/GREEN reproducer, native device placement,
  finite gradients/updates, save/reload/resume and declared tolerances as
  relevant to the claim; normal upstream config/numerics and applicable
  data/distribution/quantization tests and pre-commit on exact head.
  Native RNG restoration/stochastic parity is a distinct acceptance gate.
- **Limitations:** hardware availability, FP32/single-chip scope, remaining
  qualification and any unsupported modes; no clinical/production or
  performance claim.

**Patch admission** (internal, not a public PR body): no changes to
`.github/`, CI/CD, workflow settings, permissions, privacy/scanner gates,
quality configuration, generated research artefacts, general dependencies
or unrelated refactors. Keep existing default CUDA/ROCm profiles and
locks unchanged. No vendored upstream patch; qualify released fixes or a
maintainer-approved experimental dependency revision before proposing
application changes. No base on an unmerged upstream PR without agreement.
Record exact allowlisted files only after reproduction and inspect each
commit plus final diff with the existing [patch gate](check_patch.py).
Read upstream contribution instructions; review actual tests, security,
dependency rights, suppressed findings and exact head before human
publication. If there is no residual application defect, do not create
an application-code PR.

## D. Independent Colab optional workflow — repository-standards

The Colab recipe and optional workflow belong outside Liquid's upstream
patch. [Repository-standards PR #389](https://github.com/edithatogo/repository-standards/pull/389) is a separately merged
F04 increment (receiving main `7c1d806b338d5b0e5dab5b4a1c06e6bf36471c51`): opt-in manual credential-free replay of the pinned existing
qualification tests. It adds no active cloud credentials or runtime
allocation, and modifies no existing CI. It references F04, standards
#19/#21/#371 and the current fork evidence. Exact-head PR validation and receiving security/privacy and reconciliation
runs succeeded. Separate deliberate manual replay is still required; do not
call this a portable live workflow. The pre-existing PR-target observer
startup failures remain distinct from the successful receiving run. Live portability remains held until the maintained
interface, dependency hashes, protected environment, explicit expenditure
scope, recovery and consumer qualification are reviewed. Existing fork
campaign remains untouched.

```mermaid
flowchart TD
    A[Colab Discussion: supported lifecycle and CI guidance] --> B[Optional external recipe and standards preflight]
    B --> C{Separate live consumer qualification}
    C -->|Not approved or unresolved| H[Hold live portability]
    D[Liquid issue: agreed TPU scope] --> E[Reproduce native residual defect]
    E --> F{Existing dependency fix or runtime support?}
    F -->|Yes| G[Qualify upstream fix; no redundant Liquid patch]
    F -->|No| I[Minimal Liquid code and targeted regression]
    G --> J{Actual native Liquid qualification}
    I --> J
    J -->|Not qualified| K[Retain evidence and hold submission]
    J -->|Qualified| L[Human-reviewed exact patch]
```

The two lanes are independent; no cloud infrastructure change is a
prerequisite to accepting a minimal qualified Liquid patch.

## E. Cross-reference and evidence notes (for human review, not post body)

### Maintainer and prior work

| Reference                                                                                                                                                                                                                                                                                                                   | Observed relevance and disposition                                                                                                                                                                                                                                                                                                                                                                                                                  |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Colab CLI CONTRIBUTING](https://github.com/googlecolab/google-colab-cli/blob/main/CONTRIBUTING.md)                                                                                                                                                                                                                         | External PRs currently declined; use Discussions, not a CLI PR.                                                                                                                                                                                                                                                                                                                                                                                     |
| [Colab CLI #260](https://github.com/googlecolab/google-colab-cli/pull/260)                                                                                                                                                                                                                                                  | Open public lifecycle migration; adapt rather than duplicate.                                                                                                                                                                                                                                                                                                                                                                                       |
| [Colab CLI #273](https://github.com/googlecolab/google-colab-cli/issues/273), [Colab tools #6377](https://github.com/googlecolab/colabtools/issues/6377)                                                                                                                                                                    | Legacy allocation and general capacity context; not proof of a specific account policy.                                                                                                                                                                                                                                                                                                                                                             |
| [Discussion #141](https://github.com/googlecolab/google-colab-cli/discussions/141), [#309](https://github.com/googlecolab/google-colab-cli/discussions/309)                                                                                                                                                                 | Orphan/timeout reconciliation precedents. Prefer an existing relevant thread or cross-reference, not another duplicate bug.                                                                                                                                                                                                                                                                                                                         |
| [Public create API](https://developers.google.com/colab/api/reference/rest/v1beta/runtimes/create), [operations.get](https://developers.google.com/colab/api/reference/rest/v1/operations/get), [ErrorInfo](https://developers.google.com/colab/api/reference/rest/Shared.Types/ErrorInfo)                                  | Separate HTTP create acceptance from terminal operation status; retain only safe reason/domain and exact ownership/release evidence.                                                                                                                                                                                                                                                                                                                |
| [Liquid #34](https://github.com/Liquid4All/liquid-finetune/pull/34), [#41](https://github.com/Liquid4All/liquid-finetune/pull/41), [#62](https://github.com/Liquid4All/liquid-finetune/pull/62)                                                                                                                             | Native local Trainer precedent and open backend-neutral runtime proposal. Do not add a parallel runtime.                                                                                                                                                                                                                                                                                                                                            |
| [Liquid #23](https://github.com/Liquid4All/liquid-finetune/pull/23), [#54](https://github.com/Liquid4All/liquid-finetune/pull/54), [#57](https://github.com/Liquid4All/liquid-finetune/pull/57), [#59](https://github.com/Liquid4All/liquid-finetune/pull/59), [#63](https://github.com/Liquid4All/liquid-finetune/pull/63) | Isolated ROCm and LFM3 lineage; open dataset-split fix. Do not carry unrelated retrieval/LFM3 changes into TPU patch.                                                                                                                                                                                                                                                                                                                               |
| [PEFT #4242](https://github.com/huggingface/peft/issues/4242), [PR #4243](https://github.com/huggingface/peft/pull/4243), [Safetensors #988](https://github.com/safetensors/safetensors/issues/988)                                                                                                                         | Prior device deserialization issue; #4243 closed by triage, unmerged. [Maintainer approved the original author](https://github.com/huggingface/peft/issues/4242#issuecomment-7481226949), who requested reopening after revising the fallback to catch only invalid-device errors. #4252/#4263/#4266 also closed unmerged. Do not duplicate or assume a released fix. Qualify a supported/reviewed upstream revision on TPU before patching Liquid. |
| [Standards PR #389](https://github.com/edithatogo/repository-standards/pull/389), [#19](https://github.com/edithatogo/repository-standards/issues/19), [#21](https://github.com/edithatogo/repository-standards/issues/21)                                                                                                  | Independent opt-in preflight and existing F04 evidence contract; no live consumer or policy rollout.                                                                                                                                                                                                                                                                                                                                                |

Receiving upstream Liquid main observed `f773cb715c34320d587f6c456ec0c031330c87c4`; open
#62 head `7af946c6b12cb30923d21f075094611da6b3010e`, #63 head
`325c006e4ec09723d4506abf97595f982d6efb1b`. PEFT #4243 observed
closed/unmerged (author-specific triage approval and reopening request, 8 December), head `e14760dba327f56d094e6404e8381fd1b67f01f1`. Before the one-off submission of Liquid #64, targeted author/TPU issue/PR
searches returned zero matches. Public Discussion review
found #141 and #309 but is not exhaustive; recheck in signed-in UI.
No maintainer consent or release of an open fix inferred.

### Minimal credential-free reproduction

The pinned fork runbook provides the full source and protected live
procedure. For a reviewer who only wants the contract checks, use a
disposable checkout of the reviewed public commit
`43b8ae016f57a61779b6a6916c8625f49efa9f3c` with Python 3.12, Bash, Git and GNU timeout:

```bash
git clone https://github.com/edithatogo/liquid-finetune.git
cd liquid-finetune
git checkout --detach 43b8ae016f57a61779b6a6916c8625f49efa9f3c
python --version
python -B fork-qualification/test_colab_ci.py -v
python -B fork-qualification/test_public_lifecycle.py -v
python -B fork-qualification/test_cpu_qualification.py -v
```

Inspect the pinned source before executing. These suites fake the
external boundary; no CLI authentication, package installs or GPU
allocation. Historical receiving [47845704741](https://github.com/edithatogo/liquid-finetune/actions/runs/47845704741)
passed 45 orchestration, 11 lifecycle, 8 evidence and 293 Liquid regression
tests (16 warnings; six default-suppressed lint findings not independently
reviewed). Do not describe this as a security certification or full upstream
suite. The recipe is not a supported released CLI feature.

### Claim-specific limits and publication checks

- Hosted CPU/T4 compute and exact release; [V5E1 lifecycle](https://github.com/edithatogo/liquid-finetune/actions/runs/47801859278)
  only; [V6E1](https://github.com/edithatogo/liquid-finetune/actions/runs/47833728138)
  RPC 4, unverified historical release despite later empty inventory.
- [G4](https://github.com/edithatogo/liquid-finetune/actions/runs/47846538923),
  [L4](https://github.com/edithatogo/liquid-finetune/actions/runs/47859606410),
  [A100](https://github.com/edithatogo/liquid-finetune/actions/runs/47865872529)
  NO_RUNTIMES. Immediate account-net debit 0.00 CU is not billing, nor
  evidence of cost-free workloads.
- Native fresh LoRA not end-to-end Liquid training; native checkpoint,
  stochastic RNG, full SFT, BF16 and larger models remain open.
- Human reviewer checks current policy/duplicates, exact links and claim
  evidence, redaction/licences, relevant security findings, final scope,
  title, body, destination and base/head. Disclose AI-assisted drafting
  and code/test assistance accurately as required; human author reviews
  and takes responsibility before sending. Only Liquid #64 was submitted
  on explicit owner instruction with disclosure; no broader publication
  approval inferred. No Colab Discussion or upstream PR submitted.
- No secret material, account balances, private identifiers or raw logs;
  no copied untrusted PR code or new permissions.

## F. Optional follow-up: provider usage and training efficiency receipts

**Status:** proposed future issue, independent of the initial Colab recipe and native TPU support. Not submitted. Recheck #62 and current maintainer priorities before opening; no additional requirement on the core training path.

**Proposed title:** Optional provider-usage receipts alongside existing experiment tracking

**Proposed body:** Liquid Finetune already supports W&B and Trackio in `training/utils/logging.py`, Trainer's `report_to` in `training/sft.py`, and a Ray reporting seam in `distribution/runtime.py` (local report is a no-op). Existing Modal/SLURM/KubeRay backends make an optional, provider-aware resource receipt a more useful extension than a Colab-only tracker. The protected Colab lifecycle experiment [47801859278](https://github.com/edithatogo/liquid-finetune/actions/runs/47801859278) measured immediate net account debit 0.00 CU and verified release, without training; this is not actual billed units or throughput. Could an opt-in external usage receipt, correlated with an existing logical training run and individual attempt, complement current metrics? Start with the existing Colab usage command, before allocation and after verified cleanup (including failed attempts), preserve unknown/late/ambiguous billing, and only use official provider data when available. Do not require additional credentials in remote training, expose balances or endpoint identifiers, or add a new tracker/FinOps framework. If a tracker is enabled, attach only sanitized summary fields via its existing interface after accounting; if disabled, retain local sanitized JSON. Do not re-open an ended tracker or pretend missing observations are zero. Do not double-count resumed runs. Scope actual cost adapters for other providers only when justified.

**Acceptance for a later small PR:** receipt links exact code, hardware, run/attempt, outcome and release; provider units, attribution and measurement interval explicit; optional measured duration/steps/tokens and efficiency ratios with valid denominator; unknown values null; tests cover tracker disabled, failed/aborted work, delayed/unknown debit, resume/attempt deduplication and privacy, and do not suppress cleanup failure. Existing training behavior/dependencies unchanged. This is an optional extension, not a blocker to the initial recipe or native TPU qualification.

## G. Dependency contribution disposition

Track the existing PEFT issue #4242, PR #4243 and Safetensors issue #988
rather than duplicate them. #4243 is closed/unmerged and awaits reopening
following author-specific triage approval. Other proposals #4252, #4263
and #4266 closed unmerged. Approval does not extend to us. Confirm receiving versions and actual native
reproducer before selecting a fix. The CPU-staged workaround remains
provisional pending native checkpoint qualification. Trainer RNG omission
was characterised using CPU helper dispatch, not native stochastic
restoration. No new dependency or application patch is proposed by this
documentation update.
