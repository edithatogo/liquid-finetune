"""Check a clean, linear Liquid Finetune patch; never publish anything."""

import subprocess
import sys

PREFIXES = ("src/liquid_finetune/", "tests/", "job_configs/", "envs/tpu/")
LOCK = "envs/tpu/uv.lock"


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def inspect(base, head, allowed):
    args = ("--no-renames", base, head, "--")
    entries = git("diff", "--raw", "-z", *args).split("\0")[:-1]
    for metadata, path in zip(entries[::2], entries[1::2]):
        modes = metadata.split()[:2]
        require(path in allowed, f"Unapproved path: {path}")
        require(
            not any(m.lstrip(":") in ("120000", "160000") for m in modes),
            f"Symlink or gitlink: {path}",
        )
    stats = {}
    for entry in git("diff", "--numstat", "-z", *args).split("\0")[:-1]:
        added, removed, path = entry.split("\t", 2)
        require(added != "-" and removed != "-", f"Binary diff: {path}")
        stats[path] = int(added) + int(removed)
    return stats


def main():
    require(len(sys.argv) >= 3, "Usage: check_patch.py BASE_SHA PATH [PATH ...]")
    base, *paths = sys.argv[1:]
    allowed = set(paths)
    require(
        all(p == "README.md" or p.startswith(PREFIXES) for p in allowed),
        "Only approved source, tests, examples, README and TPU profile paths allowed",
    )
    require(not git("status", "--porcelain"), "Dirty worktree")
    require(
        base == git("rev-parse", "refs/remotes/upstream/main").strip(),
        "Base must equal fetched upstream/main",
    )
    head = git("rev-parse", "HEAD").strip()
    commits = git("rev-list", "--reverse", f"{base}..{head}").splitlines()
    require(
        commits and not git("rev-list", "--merges", f"{base}..{head}").strip(),
        "Expected a nonempty linear patch without merge commits",
    )
    require(
        subprocess.call(["git", "merge-base", "--is-ancestor", base, head]) == 0,
        "Patch does not descend from base",
    )
    for commit in commits:
        inspect(commit + "^", commit, allowed)
    stats = inspect(base, head, allowed)
    require(stats, "Empty final diff")
    require(len(stats) <= 8, "More than 8 changed files; split or seek human review")
    require(
        sum(v for p, v in stats.items() if not p.startswith("tests/") and p != LOCK)
        <= 200,
        "More than 200 non-test, non-lock changed lines",
    )
    require(
        sum(v for p, v in stats.items() if p != LOCK) <= 400,
        "More than 400 non-lock changed lines",
    )
    git("diff", "--check", base, head)
    print(
        f"PATCH SHAPE PASS {base}..{head}; {len(stats)} files. Not publication approval."
    )


if __name__ == "__main__":
    main()
