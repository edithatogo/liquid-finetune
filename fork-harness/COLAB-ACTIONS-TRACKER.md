# TPU-04: consolidate Google Colab / GitHub Actions integration and qualification evidence

**Ready-to-file issue text; not a GitHub issue.** On 8 December 2026 the fork API reported `has_issues: false`, no existing issues; explicit create attempt rejected HTTP 410 "Issues has been disabled in this repository." Repository settings not changed. Enable Issues in the fork settings and file this text once; replace this note with the resulting issue URL and cross-reference it from PLAN.md. Do not duplicate the experiment ledger.

## Scope and disposition

Canonical infrastructure closeout and handover for the demonstrated fork-only Colab/GitHub Actions implementation. Native LFM training is tracked separately by [upstream Liquid #64](https://github.com/Liquid4All/liquid-finetune/issues/64). This record does not authorize hardware allocation, retry campaigns, settings changes, consumer rollout or external publication.

## Implementation and receipts

| Change | Result |
| --- | --- |
| [Fork #1](https://github.com/edithatogo/liquid-finetune/pull/1) | Credential-free workflow security gate, merged |
| [Fork #2](https://github.com/edithatogo/liquid-finetune/pull/2) | Read-only public inventory, eligibility and structured refusal diagnostics, merged |
| [Fork #3](https://github.com/edithatogo/liquid-finetune/pull/3) | Explicit alternative GPU smoke targets, budget and release boundaries, merged |
| [Fork #4](https://github.com/edithatogo/liquid-finetune/pull/4) | Public V6E1 native smoke mode, merged |
| [Fork #5](https://github.com/edithatogo/liquid-finetune/pull/5) | G4 and allowlisted Colab NO_RUNTIMES diagnostics, merged |
| [Receiving source/runbook](https://github.com/edithatogo/liquid-finetune/blob/43b8ae016f57a61779b6a6916c8625f49efa9f3c/fork-qualification/README.md), [47845704741](https://github.com/edithatogo/liquid-finetune/actions/runs/47845704741) | Exact-source qualification passed: 45 orchestration, 11 lifecycle, 8 evidence, 293 core regression tests; 16 warnings; six default-suppressed qualification workflow findings not independently reviewed |
| [repository-standards #389](https://github.com/edithatogo/repository-standards/pull/389), [receiving run 48020752642](https://github.com/edithatogo/repository-standards/actions/runs/48020752642) | Optional central workflow merged at 7c1d806b338d5b0e5dab5b4a1c06e6bf36471c51; receiving reconciliation passed. Manual preflight disabled; no independent replay or portable live consumer qualification |

The protected fork procedure uses the existing exact-source CPU proof gate, approved credentials/secret storage, explicit cost opt-in, fresh budget/empty inventory, serialized bounded allocation, structured safe diagnostics, exact ownership and verified teardown. No secret in untrusted PR jobs; no automatic fallback or repeated allocation.

## Evidence and limitations

- [Canonical experiment register](experiments.json), [Conductor plan](PLAN.md), [local quota-project receipt branch](https://github.com/edithatogo/liquid-finetune/tree/fork/colab-local-permission-receipt). Register snapshot: 148 visible runs, 150 attempts, including failures and distinct Mac observations; do not count them as independent scientific replicates.
- [Auth and quota configuration](https://github.com/edithatogo/liquid-finetune/actions/runs/47801903384), [CPU real compute/release](https://github.com/edithatogo/liquid-finetune/actions/runs/47809802980), [T4 real compute/release](https://github.com/edithatogo/liquid-finetune/actions/runs/47878857591), [public V5E1 create/get/delete](https://github.com/edithatogo/liquid-finetune/actions/runs/47801859278) lifecycle only.
- [V6E1 timeout](https://github.com/edithatogo/liquid-finetune/actions/runs/47833728138) RPC 4, no native execution, historical release unverified; later inventory empty. [G4](https://github.com/edithatogo/liquid-finetune/actions/runs/47846538923), [L4](https://github.com/edithatogo/liquid-finetune/actions/runs/47859606410), [A100](https://github.com/edithatogo/liquid-finetune/actions/runs/47865872529) RPC 9 NO_RUNTIMES; eligibility is not guaranteed capacity. [Auth-only inventory](https://github.com/edithatogo/liquid-finetune/actions/runs/47916031454) empty at observation time.
- [Native V5E1 probe](https://github.com/edithatogo/liquid-finetune/actions/runs/47707997726), [fresh tiny LFM3 LoRA control](https://github.com/edithatogo/liquid-finetune/actions/runs/47728198851) five native updates but resume failed, [matched CPU resume](https://github.com/edithatogo/liquid-finetune/actions/runs/47730624563). None constitutes native Liquid application qualification.
- Immediate account net debit is not attributed billing. Full dependency/advisory audit and default-suppressed lint review remain separate. Standards PR-target observer startup failures [48017357269](https://github.com/edithatogo/repository-standards/actions/runs/48017357269) and [48018224274](https://github.com/edithatogo/repository-standards/actions/runs/48018224274) unrepaired; retry rejected 403; receiving reconciliation passed without weakening CI.

## Upstream convergence

- [Colab CLI #260](https://github.com/googlecolab/google-colab-cli/pull/260), [#273](https://github.com/googlecolab/google-colab-cli/issues/273), [capacity #6377](https://github.com/googlecolab/colabtools/issues/6377), [Discussions #141](https://github.com/googlecolab/google-colab-cli/discussions/141) and [#309](https://github.com/googlecolab/google-colab-cli/discussions/309). CLI contribution policy prefers Discussions; [draft A](OUTREACH-DRAFTS.md#a-colab-cli-discussion--proposed-post) remains unpublished; prefer maintained lifecycle over temporary client.
- [Liquid #62](https://github.com/Liquid4All/liquid-finetune/pull/62), [#63](https://github.com/Liquid4All/liquid-finetune/pull/63), [#64](https://github.com/Liquid4All/liquid-finetune/issues/64), [PEFT #4242](https://github.com/huggingface/peft/issues/4242), [#4243](https://github.com/huggingface/peft/pull/4243), [Safetensors #988](https://github.com/safetensors/safetensors/issues/988). Watch branches, release tags, open/closed issues/PRs, actual diffs, source/tests/locks and maintainer guidance; update plan only on material changes.
- Reuse the existing upstream-watch task, reactivated hourly on 8 December; read-only upstream, PLAN-only material updates with branch lease, no other actions.

## Completion and follow-up

- [x] Fork orchestration/diagnostic PRs merged; real hosted CPU/T4 compute and exact release.
- [x] Optional central workflow source merged; receiving checks verified.
- [ ] File this cross-reference issue once Issues is enabled in the fork.
- [ ] Human-post Colab Discussion; converge with maintained CLI when available.
- [ ] Separately qualify optional central replay if needed; live portability needs its own authorization and security/cost review.
- [ ] Preserve continuous upstream/dependency convergence and historical receipts.
- [ ] Transfer to native checkpoint, stochastic RNG and actual Liquid text SFT/LoRA qualification under #64. Do not make a speculative product PR.

Infrastructure implementation is complete for the demonstrated scope; this tracker remains open for adoption/outreach, not a claim of complete TPU training support. Preserve Velma's campaign ownership and disarmed request file; no new allocations or source changes to the qualification lane until coordinated.
