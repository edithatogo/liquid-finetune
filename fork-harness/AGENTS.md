# Fork-only contribution rules

Read upstream AGENTS.md, README.md, tests/README.md, pyproject.toml, .pre-commit-config.yaml and the current contribution policies/templates before work. These rules supplement, never replace, upstream instructions. Ponytail ultra: reuse before writing; fix root causes; no speculative abstraction, broad refactor, style churn, agent scaffolding or feature creep.

## Authority and isolation

- Upstream publication is **human-only and disabled by default**: no issue, comment, PR, review request, email, push to upstream or dependency repository from an agent. Do not grant write credentials to agents for external repositories; use a fork-scoped credential and read-only upstream access. Human approval must name destination, exact head/base SHAs, title, body and artifact evidence. Follow any stricter upstream AI-contribution policy; never evade or misrepresent authorship.
- Keep `main` clean and synchronized with upstream. Use `fork/*` for harness, Conductor, Colab, research and dependency experiments. Use clean `contrib/*` branches from current upstream main for eventual patch candidates. Do not merge a fork-only branch into a contribution branch. Cherry-pick only reviewed, single-purpose feature commits; preserve other authors' lineage. No force push to shared branches.
- Keep this harness in a separate worktree. Load this file in agent context before any task; add an ignored, local AGENTS.override.md only for compatible harnesses, never overwrite tracked upstream rules. Use the repository-local git exclude file for conductor/, .agents/, AGENTS.override.md and any experiment checkout. Do not copy fork artifacts into a candidate branch.
- Never commit research datasets, model weights, tokens, run logs, Colab workflow, dependency submodules, policy/skills, generated diagrams, or local state to an upstream candidate. Use appropriately licensed public/synthetic data; no patient-identifiable data or institutional secrets on Colab.

## Before changing code

1. Refresh upstream refs and the open/closed issue/PR search, including TPU, TorchTPU, torch_tpu, XLA, accelerator, ROCm, trainer, runtime and target-profile terms. Read overlapping PRs and discussion. Known Liquid precedents: #62 (runtime modernization), #28 (agent skills), #41 and #34 (native training), #23 and #30 (ROCm profiles), #54/#57/#59 (LFM3), #63 (dataset splitting). Recheck status and head SHAs; do not imply these support TPU.
2. Record one user-visible behavior, root cause or compatibility need; one minimal acceptance test; explicit non-goals; exact approved file allowlist; target base; dependencies and related issue/PR URLs. No duplicate issue. Prefer existing discussion when maintainers invite it. No issue per Conductor task; no repeated pings.
3. Try an existing release, then a released fix or explicit upstream commit. Reproduce in the lowest relevant dependency before changing it. No dependency fork without demonstrated need. No third-party write without separate human authorization and compliance with its contribution policy.

## Before a candidate is reviewable

- One independently useful change; normally at most 8 files, 200 non-test/non-lock changed lines, 400 total non-lock changed lines. These are OUR conservative ceilings, not upstream rules. Generated envs/tpu/uv.lock is separately reviewed. Split only into meaningful changes; if a justified patch exceeds a limit, stop for human review, do not bypass the gate.
- Run a focused reproducer before/after, normal `uv run pytest tests/config tests/numerics -q`, relevant distribution/data tests, `uv run pre-commit run --all-files`, and relevant real-hardware E2E tests. Report exact head, commands, results and limitations; no synthetic pass claimed as hardware proof. Check root and ROCm manifests/locks unchanged.
- From a clean contribution worktree, fetch upstream main and run `python /path/to/harness/fork-harness/check_patch.py <full-upstream-main-sha> <approved-exact-paths...>`. Run from the target repo, not the harness worktree. This checks final diff and each commit for scope, ancestry, forbidden paths, binary changes, symlinks/gitlinks, and final patch budgets/whitespace. It does not authorize publication, prove semantic relevance, check secrets comprehensively or enforce remote permissions.
- Human reviewer checks cumulative diff, tests, security/licences, original contribution rules, current upstream state, and a concise PR draft: behavior, rationale, tests, limitations and relevant links. No automatic issue creation or PR creation; no outbound until explicit approval. Subsequent upstream PRs wait for predecessor merge and rebase onto receiving main.
- Transformers currently restricts first-time contributors' use of agents to create issues/PRs and autonomous agent submissions. Re-read https://github.com/huggingface/transformers/blob/main/CONTRIBUTING.md and all other target repo policies; if not permitted, keep private evidence only.

## Reviewable context

Use this policy plus one active Conductor track and its small scope record, not the whole project history. Store research, credentials and review receipts outside candidate commits. The plan in PLAN.md is fork-only and supersedes the earlier abstract-accelerator track proposal; no feature implementation is authorized by this document.
