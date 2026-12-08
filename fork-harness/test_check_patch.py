import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GATE = Path(__file__).with_name("check_patch.py").resolve()


class PatchGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "Test")
        self.write("README.md", "base\n")
        self.commit()
        self.base = self.git("rev-parse", "HEAD").strip()
        self.git("update-ref", "refs/remotes/upstream/main", self.base)

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.repo, text=True)

    def write(self, path, text):
        p = self.repo / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "fixture")

    def gate(self, *paths, base=None):
        return subprocess.run(
            [sys.executable, str(GATE), base or self.base, *paths],
            cwd=self.repo,
            capture_output=True,
            text=True,
        )

    def change(self, path="src/liquid_finetune/device.py", text="x = 1\n"):
        self.write(path, text)
        self.commit()
        return path

    def test_focused_patch(self):
        path = self.change()
        self.assertEqual(self.gate(path).returncode, 0)

    def test_unapproved_path(self):
        self.change()
        self.assertNotEqual(self.gate("README.md").returncode, 0)

    def test_forbidden_harness_even_if_listed(self):
        path = self.change("fork-harness/AGENTS.md")
        self.assertNotEqual(self.gate(path).returncode, 0)

    def test_protected_root_lock_even_if_listed(self):
        path = self.change("uv.lock")
        self.assertNotEqual(self.gate(path).returncode, 0)

    def test_historical_unapproved_file(self):
        path = self.change()
        self.change("conductor/plan.md")
        self.git("rm", "-q", "conductor/plan.md")
        self.commit()
        self.assertNotEqual(self.gate(path).returncode, 0)

    def test_large_diff(self):
        path = self.change(text="x = 1\n" * 201)
        self.assertNotEqual(self.gate(path).returncode, 0)

    def test_dirty_tree(self):
        path = self.change()
        self.write("README.md", "dirty\n")
        self.assertNotEqual(self.gate(path).returncode, 0)

    def test_stale_base(self):
        path = self.change()
        self.git("update-ref", "refs/remotes/upstream/main", "HEAD")
        self.assertNotEqual(self.gate(path).returncode, 0)

    def test_binary_file(self):
        path = "tests/fixture.bin"
        self.write(path, "a\x00b")
        self.commit()
        self.assertNotEqual(self.gate(path).returncode, 0)

    def test_symlink(self):
        path = "tests/link"
        (self.repo / "tests").mkdir()
        (self.repo / path).symlink_to("../README.md")
        self.commit()
        self.assertNotEqual(self.gate(path).returncode, 0)


if __name__ == "__main__":
    unittest.main()
