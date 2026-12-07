"""Fork-only hardware qualification; also runnable with colab run locally."""

import hashlib
import pathlib
import subprocess
import sys
import urllib.request

# Use the exact previously resolved public-wheel lock; verify against the runner.
LOCK = (
    "https://raw.githubusercontent.com/edithatogo/liquid-finetune/"
    "315510a7656ea00ebe6f7a649492244a1da30ca8/"
    "fork-qualification/native-control-requirements.txt"
)
print("TPU_PROBE_STAGE=remote_started", flush=True)
mode, expected_sha = sys.argv[1:]
assert mode in ("v5e1", "v6e1")
with urllib.request.urlopen(LOCK, timeout=60) as response:
    data = response.read()
assert hashlib.sha256(data).hexdigest() == expected_sha
print("TPU_PROBE_STAGE=lock_verified", flush=True)
requirements = pathlib.Path("/content/native-control-requirements.txt")
requirements.write_bytes(data)
venv = "/content/lft-native"

subprocess.run([sys.executable, "-m", "pip", "install", "uv==0.10.0"], check=True)
uv = [sys.executable, "-m", "uv"]
subprocess.run([*uv, "venv", "--python", "3.12", venv], check=True)
print("TPU_PROBE_STAGE=venv_created", flush=True)
python = f"{venv}/bin/python"
subprocess.run(
    [
        *uv,
        "pip",
        "sync",
        "--python",
        python,
        "--require-hashes",
        "--torch-backend",
        "cpu",
        "--only-binary",
        ":all:",
        str(requirements),
    ],
    check=True,
)
subprocess.run([*uv, "pip", "check", "--python", python], check=True)
print("TPU_PROBE_STAGE=dependencies_installed", flush=True)
print("TPU_PROBE_STAGE=device_check_started", flush=True)
subprocess.run(
    [
        python,
        "-c",
        "import sys, torch; from accelerate import Accelerator; "
        "assert torch.accelerator.is_available(); "
        "assert torch.accelerator.current_accelerator().type == 'tpu'; "
        "assert torch.accelerator.device_count() == 1; "
        "assert sys.argv[1][:-1] in torch.tpu.get_device_properties().name.lower(); "
        "assert Accelerator().device.type == 'tpu'; "
        "x = torch.ones((2, 2), device='tpu', requires_grad=True); "
        "(x @ x).sum().backward(); "
        "assert x.grad.device.type == 'tpu'; "
        "assert torch.allclose(x.grad.cpu(), torch.full((2, 2), 4.0))",
        mode,
    ],
    check=True,
)
print("TPU_PROBE_STAGE=device_check_passed", flush=True)
print("TPU_PROBE_OK", flush=True)
