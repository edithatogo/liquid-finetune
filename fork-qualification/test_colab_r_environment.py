"""Credential-free tests of the fixed R bootstrap's input and failure boundaries."""

import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    "colab_r_environment", Path(__file__).with_name("colab-r-environment.py")
)
environment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(environment)


class Response(io.BytesIO):
    def __init__(self, data, url):
        super().__init__(data)
        self.status = 200
        self.url = url


class ManifestTests(unittest.TestCase):
    def test_reviewed_manifest_preserves_complete_old_lock_and_exact_versions(self):
        manifest, entries, digest = environment.load_manifest()
        self.assertEqual(len(manifest["conda_packages"]), 111)
        self.assertEqual(len(entries), 115)
        self.assertEqual(sum(p["size"] for p in entries), 324091280)
        self.assertEqual(manifest["versions"], environment.EXPECTED_VERSIONS)
        self.assertEqual(len(digest), 64)
        self.assertEqual(
            manifest["explicit_sha256"],
            "215dfe3f2992ce9a61021b4403fc3c2a05b11b6a0a5823487565da4638d5c8ae",
        )

    def test_rejects_unsafe_archive_sources(self):
        manifest, _, _ = environment.load_manifest()
        entry = manifest["conda_packages"][0]
        for url in (
            "http://conda.anaconda.org/conda-forge/linux-64/a.conda",
            "https://secret@conda.anaconda.org/conda-forge/linux-64/a.conda",
            "https://conda.anaconda.org:443/conda-forge/linux-64/a.conda",
            "https://conda.anaconda.org/conda-forge/linux-64/../a.conda",
            "https://unreviewed.example/conda-forge/linux-64/a.conda",
            entry["url"] + "?token=secret",
            entry["url"] + "#secret",
        ):
            with self.subTest(url=url), self.assertRaises(environment.BootstrapError):
                environment._archive(dict(entry, url=url))

    def test_source_version_and_name_cannot_select_other_code(self):
        manifest, _, _ = environment.load_manifest()
        source = manifest["source_packages"][0]
        for entry in (
            dict(source, version="latest"),
            dict(source, url=source["url"].replace("1.5.2", "1.5.3")),
            dict(source, name="arbitrary"),
            dict(source, size=True),
            dict(source, sha256="not-a-hash"),
        ):
            with self.assertRaises(environment.BootstrapError):
                environment._archive(entry, source=True)

    def test_tampered_lock_is_rejected_before_network(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "lock"
            path.write_bytes(environment.EXPLICIT.read_bytes() + b"# modified\n")
            with patch.object(environment, "EXPLICIT", path):
                with self.assertRaisesRegex(
                    environment.BootstrapError, "manifest:hash"
                ):
                    environment.load_manifest()

    def test_duplicate_json_keys_are_rejected(self):
        with self.assertRaises(environment.BootstrapError):
            json.loads(
                '{"version":1,"version":2}',
                object_pairs_hook=environment._unique_object,
            )


class DownloadTests(unittest.TestCase):
    def entry(self, data=b"pinned-content"):
        return {
            "url": environment.SOURCE_URLS["jsonlite"],
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    def test_only_verified_bytes_become_installable_archive(self):
        data = b"pinned-content"
        entry = self.entry(data)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "package.tar.gz"
            opener = SimpleNamespace(open=lambda *a, **k: Response(data, entry["url"]))
            with patch.object(
                environment.urllib.request, "build_opener", return_value=opener
            ):
                self.assertEqual(
                    environment._download(entry, path, time.monotonic() + 2), len(data)
                )
            self.assertEqual(path.read_bytes(), data)
            self.assertFalse(path.with_name(path.name + ".partial").exists())

    def test_bad_hash_truncation_and_oversize_never_publish_partial_archive(self):
        entry = self.entry()
        for data, code in (
            (b"different-data", "hash"),
            (b"short", "size"),
            (b"x" * 99, "size"),
        ):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "package.tar.gz"
                opener = SimpleNamespace(
                    open=lambda *a, **k: Response(data, entry["url"])
                )
                with patch.object(
                    environment.urllib.request, "build_opener", return_value=opener
                ):
                    with self.assertRaisesRegex(
                        environment.BootstrapError, "download:" + code
                    ):
                        environment._download(entry, path, time.monotonic() + 2)
                self.assertFalse(path.exists())
                self.assertFalse(path.with_name(path.name + ".partial").exists())

    def test_redirect_or_different_origin_fails_without_revealing_it(self):
        entry = self.entry()
        with tempfile.TemporaryDirectory() as temp:
            opener = SimpleNamespace(
                open=lambda *a, **k: Response(
                    b"pinned-content", "https://secret.example/"
                )
            )
            with patch.object(
                environment.urllib.request, "build_opener", return_value=opener
            ):
                with self.assertRaisesRegex(
                    environment.BootstrapError, "download:unsafe_source"
                ):
                    environment._download(
                        entry, Path(temp) / "archive", time.monotonic() + 2
                    )
        with self.assertRaises(environment.BootstrapError):
            environment.NoRedirect().redirect_request(
                None, None, 302, "secret", {}, "https://secret.example/"
            )

    def test_provider_exception_message_is_not_exposed(self):
        opener = SimpleNamespace(
            open=lambda *a, **k: (_ for _ in ()).throw(OSError("secret-token"))
        )
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(
                environment.urllib.request, "build_opener", return_value=opener
            ):
                with self.assertRaises(environment.BootstrapError) as raised:
                    environment._download(
                        self.entry(), Path(temp) / "archive", time.monotonic() + 2
                    )
            self.assertEqual(str(raised.exception), "download:network")


class ExecutionTests(unittest.TestCase):
    def test_workspace_must_be_fresh_and_have_no_symlink_parent(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root = environment._workspace(parent / "fresh")
            with self.assertRaises(environment.BootstrapError):
                environment._workspace(root)
            (parent / "alias").symlink_to(root, target_is_directory=True)
            with self.assertRaises(environment.BootstrapError):
                environment._workspace(parent / "alias" / "child")

    def test_subprocess_environment_drops_inherited_secrets_and_forces_single_threads(
        self,
    ):
        with patch.dict(
            os.environ, {"COLAB_ADC_JSON": "secret", "R_PROFILE_USER": "/secret"}
        ):
            env = environment.subprocess_environment(Path("/owned/runtime"))
        self.assertNotIn("COLAB_ADC_JSON", env)
        self.assertNotIn("secret", json.dumps(env))
        self.assertEqual(env["R_PROFILE_USER"], "/dev/null")
        self.assertEqual(env["OPENBLAS_NUM_THREADS"], "1")
        self.assertEqual(env["R_GC_MEM_GROW"], "0")

    def test_owned_child_timeout_is_a_fixed_error_and_is_reaped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = environment._workspace(Path(temp) / "fresh")
            with self.assertRaisesRegex(
                environment.BootstrapError, "environment:timeout"
            ):
                environment._run(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    root,
                    environment.subprocess_environment(root),
                    time.monotonic() + 0.1,
                    "environment",
                )

    def test_extraction_rejects_link_instead_of_executing_it(self):
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "mamba.tar.bz2"
            with tarfile.open(archive, "w:bz2") as output:
                member = tarfile.TarInfo("bin/micromamba")
                member.type = tarfile.SYMTYPE
                member.linkname = "/secret"
                output.addfile(member)
            with self.assertRaisesRegex(
                environment.BootstrapError, "micromamba:archive"
            ):
                environment._extract_bootstrap(archive, Path(temp) / "mamba", "0" * 64)

    def simulate(self, root, versions):
        commands = []

        def extract(archive, target, expected):
            target.write_bytes(b"simulated-micromamba")

        def run(command, base, env, deadline, stage):
            commands.append((stage, command))
            log = base / "logs" / (stage + ".log")
            if stage == "environment":
                (base / "prefix" / "bin").mkdir(parents=True)
                (base / "prefix" / "bin" / "Rscript").write_bytes(b"simulated-rscript")
            elif stage in ("statmod", "limma", "jsonlite"):
                lib = base / "library" / stage / "libs"
                lib.mkdir(parents=True)
                (lib / (stage + ".so")).write_bytes(b"simulated-library")
            log.write_text(
                json.dumps(versions) if stage == "versions" else "simulated\n"
            )
            return log

        with (
            patch.object(environment.platform, "system", return_value="Linux"),
            patch.object(environment.platform, "machine", return_value="x86_64"),
            patch.object(
                environment, "_download", side_effect=lambda e, p, d: e["size"]
            ),
            patch.object(environment, "_extract_bootstrap", side_effect=extract),
            patch.object(environment, "_run", side_effect=run),
        ):
            result = environment.prepare(root)
        return result, commands

    def test_success_simulation_keeps_installs_offline_and_versions_exact(self):
        with tempfile.TemporaryDirectory() as temp:
            result, commands = self.simulate(
                Path(temp) / "fresh", copy.deepcopy(environment.EXPECTED_VERSIONS)
            )
        self.assertEqual(result["versions"], environment.EXPECTED_VERSIONS)
        self.assertEqual(result["download_bytes"], 324091280)
        self.assertEqual(
            [stage for stage, command in commands],
            ["environment", "statmod", "limma", "jsonlite", "versions"],
        )
        self.assertIn("--offline", commands[0][1])
        self.assertIn("--file", commands[0][1])
        self.assertNotIn("install.packages", json.dumps(commands))

    def test_version_mismatch_cannot_produce_a_success_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            versions = dict(environment.EXPECTED_VERSIONS, R="4.6.0")
            with self.assertRaisesRegex(
                environment.BootstrapError, "versions:version_mismatch"
            ):
                self.simulate(Path(temp) / "fresh", versions)


if __name__ == "__main__":
    unittest.main()
