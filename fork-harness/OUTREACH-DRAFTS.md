# Human-review contribution drafts

Prepared 7 December 2026 (Australia/Brisbane). **Not submitted.** Recheck repository policies, related work and evidence immediately before any owner-approved publication. The fork's human-only publication gate remains in force. No maintainer has yet approved the scope of an accelerator CI contribution.

## Liquid Finetune issue draft

**Destination:** Liquid4All/liquid-finetune, subject to its current contribution policy.

**Title:** Optional accelerator-backed qualification aligned with the native runtime in #62

### Proposed body

I am qualifying the existing Liquid models and training stack on a single Google TPU, building on the ExecutionPlan, Runtime and native Trainer work in #62. The goal is to extend the existing implementation where measured compatibility gaps remain.

Would a small, optional accelerator-backed qualification example be useful alongside that runtime work? My fork currently keeps all Colab orchestration and research evidence separate from the upstream-aligned source. The example could document a manual, explicitly approved hardware check with a small pinned synthetic fixture, while ordinary pull requests retain credential-free CPU tests.

The current evidence establishes native TorchTPU execution, actual tensor placement, backward numerical checks and verified runtime release through Google Colab CLI and GitHub Actions ([successful v5e1 probe](https://github.com/edithatogo/liquid-finetune/actions/runs/47707997726)). A later native tiny LFM3 LoRA run completed five optimizer steps with finite gradients and loss checks, then failed before checkpoint-resumed updates ([run](https://github.com/edithatogo/liquid-finetune/actions/runs/47728198851)). The matched CPU LoRA and full-SFT controls pass checkpoint reload and exact resumed-parameter parity ([CPU evidence](https://github.com/edithatogo/liquid-finetune/actions/runs/47730624563)).

Native checkpoint resumption and full SFT are still open gates. PEFT/Safetensors adapter deserialization has an independently reproduced compatibility issue; the fork uses PEFT's existing `torch_device="cpu"` argument only to stage serialized adapter data ([PEFT #4242](https://github.com/huggingface/peft/issues/4242), [Safetensors #988](https://github.com/safetensors/safetensors/issues/988)). That workaround has passed the CPU control but has not yet reached its native test because the latest hardware request failed at provisioning. Native RNG restoration also needs explicit qualification. These results do not establish that Liquid's own launcher already supports TPU.

If this direction fits the project, I would keep the contribution small and aligned with #62: first a reproducible opt-in qualification example, then only demonstrated runtime or isolated TPU-environment changes. #63 supplies the dataset split-isolation work already used in the experimental fork baseline. Root CUDA/ROCm dependency resolution, default GPU workflows and the existing training loop would stay within their established architecture. The proposed example would exclude medical datasets, credentials, agent scaffolding, automatic hardware spending and the fork's experiment register.

Do maintainers prefer an in-repository example after #62 lands, or a linked external recipe while the runtime and native checkpoint gates are being qualified?

### Corresponding PR disposition

No PR candidate has been opened or represented as ready. #62 is still unmerged, maintainers have not welcomed a scope, and native resume/Liquid execution remain unqualified. A candidate must be based on the receiving architecture at that time, preserve source attribution, and satisfy the existing patch gate and hardware evidence requirements. Do not cherry-pick the fork CI/harness wholesale.

## Google Colab CLI Discussion draft

**Destination:** googlecolab/google-colab-cli Discussions; choose the current appropriate category manually. The policy at `e8c602a92302388b72ee2af14549ece191826757` prefers Discussions and does not accept external PRs.

**Title:** Working native TorchTPU checks from GitHub Actions through Colab CLI

### Proposed body

Sharing a working use of Colab CLI for a small, hardware-backed GitHub Actions qualification lane. The CLI's existing ADC authentication and ephemeral `run` support let us test the native TorchTPU stack on a Colab v5e1 runtime, with no additional orchestration service.

The [successful run](https://github.com/edithatogo/liquid-finetune/actions/runs/47707997726) verified the real TPU device, Accelerate placement, a small forward/backward numerical check and server-side release of the exact allocated runtime. The workflow uses CLI 0.8.1, Python 3.12 and a separate hash-pinned environment with CPU PyTorch 2.11.0, TorchTPU 0.2.0 and libtpu 0.0.54. CPU-wheel PyTorch is the native TorchTPU installation choice here; computation was checked on the TPU itself.

We subsequently ran five native LoRA optimizer steps on a public tiny random LFM3 fixture. Checkpoint resumption remains under investigation, so this is an integration report rather than a claim of complete LFM3 or Liquid Finetune TPU support. The experiment uses six invented nonclinical rows and publishes only sanitized stage markers and validated numeric receipts.

The useful operational pattern was: credential-free CPU/preflight checks first; a protected GitHub environment with owner approval and an explicit expenditure variable; a fresh server-side runtime inventory; one approved allocation with a 600-second HTTP timeout, zero assignment retries and a 15-minute execution bound; then endpoint-specific release verification. Authentication-only mode can query the active-runtime count without allocating or terminating anything.

Two lessons may help other users. First, the remote command executes through a notebook kernel, so an isolated child Python process needed explicit stdout relay to expose its bounded diagnostics. Second, failed provisioning can leave no identifiable endpoint. We retain the original failure, compare read-only server inventories and avoid treating an empty snapshot as proof of historical release or zero cost. Two independently authorized requests returned HTTP 502 before remote execution, at 240.926 and 240.785 seconds respectively ([first](https://github.com/edithatogo/liquid-finetune/actions/runs/47731913106), [second](https://github.com/edithatogo/liquid-finetune/actions/runs/47744512802)). Both had successful authentication and empty initial server inventory, a single bounded assignment request with retries disabled, and no remote training markers. A later read-only [inventory check](https://github.com/edithatogo/liquid-finetune/actions/runs/47744625267) observed zero active runtimes. The repeated timing is not proof of a specific server-side timeout or account entitlement issue. We have stopped identical requests pending new provider or availability evidence. Earlier v6e1 failures and v5e1 success also used different timeout/retry settings, so we cannot attribute their difference to accelerator type alone.

The fork-only [runbook](https://github.com/edithatogo/liquid-finetune/blob/fork/tpu-baseline-qualification/fork-qualification/README.md) and [versioned experiment register](https://github.com/edithatogo/liquid-finetune/blob/fork/contribution-harness/fork-harness/experiments.json) contain the reproducible context and limitations. No credentials, endpoint identifiers, model weights or raw remote diagnostics are published. Compute-unit consumption was not measured; these are not cost or speed benchmarks.

The upcoming public-API transition discussed in #289 is on our requalification checklist. Thanks for providing a CLI that makes this kind of explicit, bounded hardware qualification possible. If a different documented pattern is preferred for the 1.0 authentication/quota-project transition, that would be useful to reflect in the example.

## Dependency contribution disposition

Do not duplicate the existing PEFT/Safetensors reports. Retain the released control and scoped loading argument until an upstream correction is qualified. A Transformers RNG report or patch needs a minimal reproducer on current upstream and an actual relevant native checkpoint case; the current source observation alone is not a ready contribution. PEFT also requires explicit triage approval before a PR, including a draft. No external issue, comment, Discussion or PR is authorized by this document.
