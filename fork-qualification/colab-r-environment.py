"""Bounded, daemon-free exact R environment for fixed synthetic qualification.

The only network inputs are this reviewed manifest's versioned package archives.
Every byte is hashed before an offline explicit install. Private subprocess logs
stay under the caller-owned workspace; exceptions expose fixed categories only.
"""

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request


MANIFEST = Path(__file__).with_name("colab-r-environment.json")
EXPLICIT = Path(__file__).with_name("colab-r-linux-64.explicit")
EXPECTED_VERSIONS = {
    "R": "4.5.2",
    "limma": "3.66.0",
    "jsonlite": "2.0.0",
    "statmod": "1.5.2",
}
MAX_SECONDS = 420
MAX_DOWNLOAD_BYTES = 330_000_000
MAX_LOG_BYTES = 8 << 20
DOWNLOAD_WORKERS = 4
SOURCE_URLS = {
    "statmod": "https://cran.r-project.org/src/contrib/statmod_1.5.2.tar.gz",
    "limma": "https://bioconductor.posit.co/packages/3.22/bioc/src/contrib/limma_3.66.0.tar.gz",
    "jsonlite": "https://cran.r-project.org/src/contrib/jsonlite_2.0.0.tar.gz",
}
MICROMAMBA_URL = (
    "https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.10.0-0.tar.bz2"
)


class BootstrapError(ValueError):
    """Only allowlisted stage and reason values leave private execution."""

    def __init__(self, stage, code):
        stages = {
            "platform",
            "manifest",
            "workspace",
            "download",
            "micromamba",
            "environment",
            "statmod",
            "limma",
            "jsonlite",
            "versions",
        }
        codes = {
            "unsupported",
            "invalid",
            "unsafe_source",
            "size",
            "hash",
            "network",
            "timeout",
            "filesystem",
            "archive",
            "exit",
            "output_limit",
            "version_mismatch",
        }
        self.stage = stage if stage in stages else "manifest"
        self.code = code if code in codes else "invalid"
        super().__init__(self.stage + ":" + self.code)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise BootstrapError("download", "unsafe_source")


def _digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            value.update(part)
    return value.hexdigest()


def _remaining(deadline, stage):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise BootstrapError(stage, "timeout")
    return seconds


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise BootstrapError("manifest", "invalid")
        value[key] = item
    return value


def _valid_hash(value, length=64):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{%d}" % length, value)


def _archive(entry, *, source=False, micromamba=False):
    try:
        url = entry["url"]
        parsed = urllib.parse.urlsplit(url)
        if (
            parsed.scheme != "https"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port is not None
            or parsed.query
            or parsed.fragment
        ):
            raise BootstrapError("manifest", "unsafe_source")
        if source:
            valid = SOURCE_URLS.get(entry["name"]) == url
            valid = valid and EXPECTED_VERSIONS[entry["name"]] == entry["version"]
        elif micromamba:
            valid = url == MICROMAMBA_URL and entry["version"] == "2.10.0"
        else:
            valid = parsed.hostname == "conda.anaconda.org" and re.fullmatch(
                r"/(?:conda-forge|bioconda)/(?:linux-64|noarch)/[A-Za-z0-9_.-]+\.(?:conda|tar\.bz2)",
                parsed.path,
            )
        if not valid:
            raise BootstrapError("manifest", "unsafe_source")
        size = entry["bytes" if micromamba else "size"]
        if type(size) is not int or not 0 < size <= 100_000_000:
            raise BootstrapError("manifest", "size")
        if not _valid_hash(entry["sha256"]):
            raise BootstrapError("manifest", "hash")
        if not source and not micromamba and not _valid_hash(entry["md5"], 32):
            raise BootstrapError("manifest", "hash")
        return dict(entry, size=size, filename=parsed.path.rsplit("/", 1)[-1])
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, BootstrapError):
            raise
        raise BootstrapError("manifest", "invalid") from None


def load_manifest():
    try:
        raw = MANIFEST.read_bytes()
        if len(raw) > 100_000:
            raise BootstrapError("manifest", "size")
        value = json.loads(raw, object_pairs_hook=_unique_object)
        if (
            value["schema_version"] != 1
            or type(value["schema_version"]) is not int
            or value["platform"] != "linux-64"
            or value["versions"] != EXPECTED_VERSIONS
            or len(value["conda_packages"]) != 111
            or [p["name"] for p in value["source_packages"]]
            != ["statmod", "limma", "jsonlite"]
        ):
            raise BootstrapError("manifest", "invalid")
        if _digest(EXPLICIT) != value["explicit_sha256"]:
            raise BootstrapError("manifest", "hash")
        packages = [_archive(p) for p in value["conda_packages"]]
        sources = [_archive(p, source=True) for p in value["source_packages"]]
        bootstrap = _archive(value["micromamba"], micromamba=True)
        if not _valid_hash(bootstrap["binary_sha256"]):
            raise BootstrapError("manifest", "hash")
        entries = [bootstrap, *packages, *sources]
        if len({p["filename"] for p in entries}) != len(entries):
            raise BootstrapError("manifest", "invalid")
        lock = EXPLICIT.read_text().splitlines()
        declared = [line for line in lock if line and not line.startswith(("#", "@"))]
        expected = [p["url"] + "#" + p["md5"] for p in packages]
        if lock.count("@EXPLICIT") != 1 or sorted(declared) != sorted(expected):
            raise BootstrapError("manifest", "invalid")
        total = sum(p["size"] for p in entries)
        if total != value["download_bytes"] or total > MAX_DOWNLOAD_BYTES:
            raise BootstrapError("manifest", "size")
        return value, entries, hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if isinstance(exc, BootstrapError):
            raise
        raise BootstrapError("manifest", "invalid") from None


def _workspace(root):
    root = Path(root).absolute()
    if len(root.parts) < 3 or root.exists() or root.is_symlink():
        raise BootstrapError("workspace", "invalid")
    if not root.parent.is_dir() or any(p.is_symlink() for p in root.parents):
        raise BootstrapError("workspace", "invalid")
    try:
        root.mkdir(mode=0o700)
        for name in ("archives", "bin", "logs", "scratch", "library", "home"):
            (root / name).mkdir(mode=0o700)
    except OSError:
        raise BootstrapError("workspace", "filesystem") from None
    return root


def subprocess_environment(root):
    """Return a fresh allowlist, never inherited account/credential variables."""
    return {
        "PATH": str(root / "prefix" / "bin") + ":/usr/bin:/bin",
        "HOME": str(root / "home"),
        "TMPDIR": str(root / "scratch"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "R_LIBS_USER": str(root / "library"),
        "R_LIBS_SITE": str(root / "library"),
        "R_ENVIRON_USER": "/dev/null",
        "R_PROFILE_USER": "/dev/null",
        "R_MAKEVARS_USER": "/dev/null",
        "R_GC_MEM_GROW": "0",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MAKEFLAGS": "-j2",
        "MAMBA_ROOT_PREFIX": str(root / "mamba-root"),
        "MAMBA_NO_BANNER": "1",
    }


def _download(entry, destination, deadline):
    part = destination.with_name(destination.name + ".partial")
    try:
        # Respect the host's configured HTTPS transport (including managed
        # egress proxies); no origin authentication or ambient headers are used.
        opener = urllib.request.build_opener(NoRedirect())
        request = urllib.request.Request(
            entry["url"], headers={"User-Agent": "colab-r-qualification/1"}
        )
        digest = hashlib.sha256()
        count = 0
        with (
            opener.open(
                request, timeout=min(20, _remaining(deadline, "download"))
            ) as response,
            part.open("xb") as output,
        ):
            if response.status != 200 or response.url != entry["url"]:
                raise BootstrapError("download", "unsafe_source")
            while True:
                _remaining(deadline, "download")
                block = response.read(min(1 << 20, entry["size"] - count + 1))
                if not block:
                    break
                count += len(block)
                if count > entry["size"]:
                    raise BootstrapError("download", "size")
                digest.update(block)
                output.write(block)
        if count != entry["size"]:
            raise BootstrapError("download", "size")
        if digest.hexdigest() != entry["sha256"]:
            raise BootstrapError("download", "hash")
        part.rename(destination)
        return count
    except Exception as exc:
        if isinstance(exc, BootstrapError):
            raise
        raise BootstrapError("download", "network") from None
    finally:
        part.unlink(missing_ok=True)


def _run(command, root, env, deadline, stage):
    """Bound wall time/output and kill the complete owned process group."""
    _remaining(deadline, stage)
    log = root / "logs" / (stage + ".log")
    process = None
    try:
        with log.open("xb") as output:
            process = subprocess.Popen(
                command,
                cwd=root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while process.poll() is None:
                if log.stat().st_size > MAX_LOG_BYTES:
                    raise BootstrapError(stage, "output_limit")
                try:
                    process.wait(timeout=min(0.2, _remaining(deadline, stage)))
                except subprocess.TimeoutExpired:
                    continue
            if log.stat().st_size > MAX_LOG_BYTES:
                raise BootstrapError(stage, "output_limit")
            if process.returncode != 0:
                raise BootstrapError(stage, "exit")
        return log
    except OSError:
        raise BootstrapError(stage, "filesystem") from None
    finally:
        if process is not None:
            # Also reap children left in this owned group by an exited leader.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)


def _extract_bootstrap(archive, target, expected):
    try:
        with tarfile.open(archive, "r:bz2") as source:
            members = [m for m in source.getmembers() if m.name == "bin/micromamba"]
            if (
                len(members) != 1
                or not members[0].isfile()
                or members[0].size > 30_000_000
            ):
                raise BootstrapError("micromamba", "archive")
            stream = source.extractfile(members[0])
            with target.open("xb") as output:
                while block := stream.read(1 << 20):
                    output.write(block)
        if _digest(target) != expected:
            raise BootstrapError("micromamba", "hash")
        target.chmod(0o700)
    except (OSError, tarfile.TarError):
        raise BootstrapError("micromamba", "archive") from None


VERSION_CODE = """
versions <- c(R=as.character(getRversion()),
  limma=as.character(packageVersion('limma')),
  jsonlite=as.character(packageVersion('jsonlite')),
  statmod=as.character(packageVersion('statmod')))
for (name in c('limma','jsonlite','statmod')) {
  stopifnot(normalizePath(find.package(name)) ==
    normalizePath(file.path(Sys.getenv('R_LIBS_USER'),name)))
}
cat(jsonlite::toJSON(as.list(versions),auto_unbox=TRUE),'\\n',sep='')
"""


def prepare(root):
    """Create a new exact environment; return only bounded execution metadata."""
    started = time.monotonic()
    deadline = started + MAX_SECONDS
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise BootstrapError("platform", "unsupported")
    manifest, entries, manifest_sha256 = load_manifest()
    root = _workspace(root)
    env = subprocess_environment(root)
    with concurrent.futures.ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = [
            pool.submit(
                _download, entry, root / "archives" / entry["filename"], deadline
            )
            for entry in entries
        ]
        try:
            downloaded = sum(future.result() for future in futures)
        except Exception:
            for future in futures:
                future.cancel()
            raise
    bootstrap = manifest["micromamba"]
    mamba = root / "bin" / "micromamba"
    _extract_bootstrap(
        root / "archives" / entries[0]["filename"], mamba, bootstrap["binary_sha256"]
    )
    lock = root / "local.explicit"
    lock.write_text(
        "@EXPLICIT\n"
        + "".join(
            (root / "archives" / Path(p["url"]).name).as_uri() + "#" + p["md5"] + "\n"
            for p in manifest["conda_packages"]
        )
    )
    base = [str(mamba), "--no-rc", "--root-prefix", str(root / "mamba-root")]
    prefix = root / "prefix"
    _run(
        base
        + [
            "create",
            "--offline",
            "--yes",
            "--quiet",
            "--prefix",
            str(prefix),
            "--file",
            str(lock),
        ],
        root,
        env,
        deadline,
        "environment",
    )
    for package in manifest["source_packages"]:
        archive = root / "archives" / Path(package["url"]).name
        _run(
            base
            + [
                "run",
                "--prefix",
                str(prefix),
                "R",
                "CMD",
                "INSTALL",
                "--library=" + str(root / "library"),
                str(archive),
            ],
            root,
            env,
            deadline,
            package["name"],
        )
    rscript = prefix / "bin" / "Rscript"
    version_log = _run(
        [str(rscript), "--vanilla", "-e", VERSION_CODE], root, env, deadline, "versions"
    )
    try:
        if version_log.stat().st_size > 4096:
            raise BootstrapError("versions", "output_limit")
        versions = json.loads(version_log.read_text(), object_pairs_hook=_unique_object)
        if versions != EXPECTED_VERSIONS:
            raise BootstrapError("versions", "version_mismatch")
    except (OSError, ValueError) as exc:
        if isinstance(exc, BootstrapError):
            raise
        raise BootstrapError("versions", "invalid") from None
    libraries = list((root / "library").iterdir())
    if {item.name for item in libraries} != {"limma", "jsonlite", "statmod"} or any(
        item.is_symlink() or not item.is_dir() for item in libraries
    ):
        raise BootstrapError("versions", "invalid")
    return {
        "rscript": str(rscript),
        "prefix": str(prefix),
        "library": str(root / "library"),
        "subprocess_env": env,
        "versions": versions,
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "download_bytes": downloaded,
        "manifest_sha256": manifest_sha256,
        "rscript_sha256": _digest(rscript),
        "shared_library_sha256": {
            name: _digest(root / "library" / name / "libs" / (name + ".so"))
            for name in ("limma", "jsonlite", "statmod")
        },
    }


def main():
    try:
        if len(sys.argv) != 2:
            raise BootstrapError("workspace", "invalid")
        receipt = prepare(Path(sys.argv[1]))
        # Local command omits filesystem paths and environment values.
        for key in ("rscript", "prefix", "library", "subprocess_env"):
            receipt.pop(key)
        print(json.dumps(dict(status="passed", **receipt), sort_keys=True))
        return 0
    except BootstrapError as exc:
        print(json.dumps({"status": "failed", "stage": exc.stage, "error": exc.code}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
