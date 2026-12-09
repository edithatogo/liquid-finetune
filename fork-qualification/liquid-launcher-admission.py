"""Reproduce the unchanged Liquid GPU admission gate without model weights."""

import contextlib
import hashlib
import importlib.metadata
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import urllib.request

SOURCE = "6217b3cc75dafa44228b5cac2ce5daa296d08b24"
ARCHIVE_SHA = "0ddff712262eb01fd1b1a17a9feeeeb3e7f3edea01c0a4e5253b9ca275a4159a"
OVERLAY_SHA = "b9c5f56eee5c48ee710e9591cabdc3e71c49a6eb9454d993677064ba25fc6c36"
STAGES = {
    f"LIQUID_ADMISSION_STAGE={s}"
    for s in ("source", "environment", "device", "launcher")
}
CONFIG = """{
  "job_name": "native-admission", "model_name": "./lfm3-no-weights", "training_type": "sft",
  "dataset": {"type": "sft", "train_path": "./train.jsonl", "val_path": "./validation.jsonl"},
  "training_config": {
    "max_steps": 1, "max_length": 64, "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 1, "use_cpu": false, "bf16": false, "fp16": false,
    "packing": false, "padding_free": false, "gradient_checkpointing": false,
    "torch_compile": false, "use_liger_kernel": false, "dataloader_pin_memory": false,
    "dataloader_num_workers": 0, "eval_strategy": "no", "save_strategy": "no",
    "tracker": "none"
  },
  "peft_config": {"use_peft": true, "r": 8, "lora_alpha": 16,
    "lora_dropout": 0, "target_modules": "all-linear", "task_type": "CAUSAL_LM"}
}"""


def relay(command, mode, timeout=180, **kwargs):
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=timeout, **kwargs
    )
    lines = result.stdout.splitlines()
    for stage in sorted(STAGES.intersection(lines)):
        print(stage, flush=True)
    marker = f"LIQUID_ADMISSION={mode}_gpu_gate_reproduced"
    assert result.returncode == 0
    assert [line for line in lines if line.startswith("LIQUID_ADMISSION=")] == [marker]
    print(marker, flush=True)


def check(mode, work, source):
    work, source = Path(work), Path(source)
    overlay = Path(__file__).with_name("liquid-source-requirements.txt").read_bytes()
    assert hashlib.sha256(overlay).hexdigest() == OVERLAY_SHA
    lock = (source / "fork-qualification/native-control-requirements.txt").read_text()

    def normalize(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    expected = {
        normalize(n): v
        for n, v in re.findall(
            r"^([\w.-]+)==([^\s;\\]+)", lock + overlay.decode(), re.M
        )
    }
    packages = list(importlib.metadata.distributions())
    actual = {normalize(p.metadata["Name"]): p.version for p in packages}
    assert len(packages) == len(expected) == 68 and actual == expected
    print("LIQUID_ADMISSION_STAGE=environment", flush=True)
    import torch

    if mode == "tpu":
        importlib.import_module("torch_tpu")
        assert torch.accelerator.is_available()
        assert torch.accelerator.current_accelerator().type == "tpu"
        assert torch.accelerator.device_count() == 1
        assert "v5e" in torch.tpu.get_device_properties().name.lower()
        value = torch.tensor([1.0, 2.0], dtype=torch.float32, device="tpu")
        assert value.device.type == "tpu"
        assert torch.equal((value + 1).cpu(), torch.tensor([2.0, 3.0]))
    else:
        assert mode == "cpu" and not torch.accelerator.is_available()
    assert torch.version.cuda is None and not torch.cuda.is_available()
    print("LIQUID_ADMISSION_STAGE=device", flush=True)
    import liquid_finetune
    from liquid_finetune.distribution.plan import probe_runtime

    assert (
        Path(liquid_finetune.__file__).resolve()
        == source / "src/liquid_finetune/__init__.py"
    )
    facts = probe_runtime()
    assert facts["accelerator_family"] == "cpu" and facts["accelerator_count"] == 0
    print("LIQUID_ADMISSION_STAGE=launcher", flush=True)
    output, code = io.StringIO(), 0
    sys.argv = ["liquid-finetune", "run", str(work / "config.json")]
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        try:
            liquid_finetune.main()
        except SystemExit as error:
            code = error.code
    lines = output.getvalue().splitlines()
    assert type(code) is int and code == 1
    assert lines.count("Local training requires a supported GPU accelerator.") == 1
    assert (
        lines.count("✓ Schema validated") == 2 and "Launching liquid-finetune" in lines
    )
    assert not list((work / "lfm3-no-weights").iterdir())
    assert not any(p.is_file() for p in (work / "output").rglob("*"))
    print(f"LIQUID_ADMISSION={mode}_gpu_gate_reproduced", flush=True)


def run(mode, destination):
    if sys.flags.optimize:
        raise RuntimeError("Assertions must be enabled")
    assert mode in {"cpu", "tpu"}
    work = Path(destination).resolve()
    work.mkdir(parents=True)
    url = f"https://codeload.github.com/edithatogo/liquid-finetune/tar.gz/{SOURCE}"
    with urllib.request.urlopen(url, timeout=45) as response:
        data = response.read(2_000_001)
    assert len(data) == 1_979_942 and hashlib.sha256(data).hexdigest() == ARCHIVE_SHA
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(work, filter="data")
    source = work / f"liquid-finetune-{SOURCE}"
    (work / "lfm3-no-weights").mkdir()
    (work / "config.json").write_text(CONFIG)
    row = '{"messages": [{"role": "user", "content": "Say hello."}, {"role": "assistant", "content": "Hello."}]}\n'
    for name, indices in (("train", range(6)), ("validation", range(6, 8))):
        (work / f"{name}.jsonl").write_text(
            "".join(row.replace("Say hello.", f"Say hello {i}.") for i in indices)
        )
    print("LIQUID_ADMISSION_STAGE=source", flush=True)
    env = os.environ.copy()
    for key in (
        "LIQUID_RAY_ADDRESS",
        "RAY_ADDRESS",
        "LIQUID_LAUNCHER",
        "LIQUID_TARGET_PROFILE",
        "LIQUID_RAY_NUM_WORKERS",
        "LIQUID_NUM_WORKERS",
        "PYTHONOPTIMIZE",
    ):
        env.pop(key, None)
    env.update(
        PYTHONPATH=str(source / "src"),
        LIQUID_FINETUNE_DIR=str(source),
        OUTPUT_DIR=str(work / "output"),
        HF_HOME=str(work / "hf"),
        HF_HUB_CACHE=str(work / "hf/hub"),
        HF_DATASETS_CACHE=str(work / "hf/datasets"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        WANDB_DISABLED="true",
        NO_COLOR="1",
        TERM="dumb",
        TORCH_DEVICE_BACKEND_AUTOLOAD="1" if mode == "tpu" else "0",
    )
    os.environ.clear()
    os.environ.update(env)
    sys.path.insert(0, str(source / "src"))
    os.chdir(work)
    check(mode, work, source)


if __name__ == "__main__":
    try:
        mode, destination = sys.argv[1:]
        run(mode, destination)
    except Exception:
        print("LIQUID_ADMISSION_ERROR=failed", flush=True)
        raise SystemExit(1) from None
