"""Matched, synthetic LFM3 control: existing TRL trainer, no custom training loop."""

import hashlib
import json
import math
import os
from pathlib import Path
import sys
from contextlib import nullcontext
from functools import partial
from unittest.mock import patch

MODEL = "optimum-intel-internal-testing/tiny-random-lfm3"
REVISION = "ee037c801258b00ba28d9af237839e33443137f9"
DATA_SHA = "db00326eab65285fe6885ebb90b615102431603feea437e6ad9e6bf898720aca"
PREFIX = "TINY_LFM3_RECEIPT "
COMPARISON = "TINY_LFM3_COMPARISON "
PROTOCOL = "serialized_rng_v1"


def validate_receipt(r, device, diagnostic_lines=None):
    """Accept only fixed public metadata, bounded finite numbers and success flags."""
    assert set(r) == {
        "model_revision",
        "data_sha256",
        "device",
        "dtype",
        "lora",
        "full",
        "protocol",
    }
    assert r["protocol"] == PROTOCOL
    assert (r["model_revision"], r["data_sha256"], r["device"], r["dtype"]) == (
        REVISION,
        DATA_SHA,
        device,
        "float32",
    )
    for name in ("lora", "full"):
        v = r[name]
        assert set(v) == {
            "losses",
            "resumed_losses",
            "steps",
            "resume_start",
            "resumed_steps",
            "finite_gradients",
            "checkpoint_reload",
            "optimizer_restored",
            "scheduler_restored",
            "weight_updates",
            "resume_weight_updates",
            "resume_max_abs_delta",
            "device_rng_restored",
            "adapter_restored",
            "batch_parity",
        }
        assert type(v["steps"]) is int and v["steps"] == 5
        assert type(v["resume_start"]) is int and v["resume_start"] == 3
        assert v["resumed_steps"] == [4, 5]
        for key in (
            "finite_gradients",
            "checkpoint_reload",
            "optimizer_restored",
            "scheduler_restored",
            "weight_updates",
            "resume_weight_updates",
            "device_rng_restored",
            "batch_parity",
        ):
            assert v[key] is True
        assert v["adapter_restored"] is (True if name == "lora" else None)
        for key in ("losses", "resumed_losses"):
            assert isinstance(v[key], list) and len(v[key]) == (
                5 if key == "losses" else 2
            )
            assert all(
                type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1e6
                for x in v[key]
            )
        x = v["resume_max_abs_delta"]
        assert type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1e6
    if diagnostic_lines is not None:
        records = [
            json.loads(s[len(COMPARISON) :]) for s in comparisons(diagnostic_lines)
        ]
        assert {v["phase"] for v in records} == {"lora", "full"}
        for v in records:
            phase = r[v["phase"]]
            assert v["batch_parity"] is True
            assert v["losses"] == phase["losses"][3:]
            assert v["resumed_losses"] == phase["resumed_losses"]
            assert v["max_parameter_delta"] == phase["resume_max_abs_delta"]
            assert v["max_loss_delta"] == max(
                abs(a - b) for a, b in zip(v["losses"], v["resumed_losses"])
            )
    return r


def comparisons(lines):
    """Validate the complete bounded diagnostic set before releasing any record."""
    assert len(lines) <= 2
    result, seen = [], set()
    for line in lines:
        assert line.startswith(COMPARISON) and len(line) <= 4096
        v = json.loads(line[len(COMPARISON) :])
        assert set(v) == {
            "protocol",
            "phase",
            "device",
            "losses",
            "resumed_losses",
            "max_parameter_delta",
            "max_loss_delta",
            "batch_parity",
            "device_rng_restored",
            "adapter_restored",
        }
        assert v["protocol"] == PROTOCOL and v["device"] == "tpu"
        assert v["phase"] in ("lora", "full") and v["phase"] not in seen
        seen.add(v["phase"])
        assert type(v["batch_parity"]) is bool and v["device_rng_restored"] is True
        assert v["adapter_restored"] is (True if v["phase"] == "lora" else None)
        for key in ("losses", "resumed_losses"):
            assert isinstance(v[key], list) and len(v[key]) == 2
        assert all(
            type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1e6
            for x in v["losses"]
            + v["resumed_losses"]
            + [v["max_parameter_delta"], v["max_loss_delta"]]
        )
        result.append(COMPARISON + json.dumps(v, sort_keys=True, allow_nan=False))
    return result


def check_rng(torch, rng, device, work):
    """Exercise serialized device state independently of the Trainer checkpoint."""
    entry, cpu_entry = rng.get_rng_state(), torch.get_rng_state()
    path = work / "rng-probe.pt"

    def draw():
        uniform = torch.rand(256, device=device)
        dropout = torch.nn.functional.dropout(torch.ones(256, device=device), p=0.05)
        assert uniform.device.type == dropout.device.type == device
        return uniform.cpu(), dropout.cpu()

    try:
        rng.manual_seed(42)
        torch.rand(17, device=device).cpu()  # Check restoration after consumption.
        saved = rng.get_rng_state()
        assert (
            saved.device.type == "cpu" and saved.dtype == torch.uint8 and saved.numel()
        )
        torch.save(saved, path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        expected = draw()
        advanced = rng.get_rng_state()
        without_restore = draw()
        assert not torch.equal(expected[0], without_restore[0])
        assert not torch.equal(saved, advanced)
        rng.set_rng_state(saved)
        assert torch.equal(rng.get_rng_state(), saved)
        replay = draw()
        assert all(torch.equal(a, b) for a, b in zip(expected, replay))
        assert torch.equal(rng.get_rng_state(), advanced)
        if device == "tpu":
            assert torch.equal(torch.get_rng_state(), cpu_entry)
        print(f"TINY_LFM3_RNG={device}_serialized_replay_passed", flush=True)
    finally:
        rng.set_rng_state(entry)
        torch.set_rng_state(cpu_entry)
        path.unlink(missing_ok=True)


def stage(name):
    print(f"TINY_LFM3_STAGE={name}", flush=True)


def report_failure(error):
    # Do not publish exception text, paths, or any runtime credentials.
    name = type(error).__name__
    if name not in [
        "AssertionError",
        "RuntimeError",
        "NotImplementedError",
        "ValueError",
        "TypeError",
        "AttributeError",
        "ImportError",
        "ModuleNotFoundError",
        "OSError",
        "ConnectionError",
        "TimeoutError",
        "KeyError",
        "IndexError",
        "HTTPError",
        "HfHubHTTPError",
        "RepositoryNotFoundError",
        "LocalEntryNotFoundError",
        "EntryNotFoundError",
        "OutOfMemoryError",
        "SafetensorError",
    ]:
        name = "Other"
    message = str(error).lower()
    if name == "SafetensorError" and any(
        message.endswith(f"device {device} is invalid")
        for device in ("tpu", "tpu:0", "privateuseone", "privateuseone:0")
    ):
        category = "adapter_device_unsupported"
    elif name == "NotImplementedError" or any(
        s in message
        for s in (
            "not implemented",
            "no kernel",
            "could not run",
            "unsupported operation",
        )
    ):
        category = "unsupported_operation"
    elif "out of memory" in message or name == "OutOfMemoryError":
        category = "out_of_memory"
    elif any(
        s in message
        for s in (
            "same device",
            "device type",
            "device mismatch",
            "expected all tensors",
        )
    ):
        category = "device_mismatch"
    elif name in ("ImportError", "ModuleNotFoundError"):
        category = "dependency_import"
    elif name in (
        "ConnectionError",
        "TimeoutError",
        "HTTPError",
        "HfHubHTTPError",
        "RepositoryNotFoundError",
        "LocalEntryNotFoundError",
        "EntryNotFoundError",
    ):
        category = "download_or_network"
    elif name == "AssertionError":
        category = "assertion"
    else:
        category = "other"
    print(f"TINY_LFM3_ERROR={name}", flush=True)
    print(f"TINY_LFM3_ERROR_CATEGORY={category}", flush=True)
    tb = error.__traceback__
    line = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == __file__:
            line = tb.tb_lineno
        tb = tb.tb_next
    if line is not None:
        print(f"TINY_LFM3_LINE={line}", flush=True)


def run_control(device, work):
    stage("setup")
    assert device in ("cpu", "tpu")
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        HF_HOME=str(work / "hf"),
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        WANDB_DISABLED="true",
    )
    stage("imports")
    import torch
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, TrainerCallback, set_seed
    from trl import SFTTrainer, get_peft_config, get_quantization_config
    from trl.scripts.sft import make_parser

    stage("device_check")
    assert torch.version.cuda is None
    if device == "tpu":
        assert torch.accelerator.current_accelerator().type == "tpu"
        assert torch.accelerator.device_count() == 1
    rng = torch if device == "cpu" else torch.get_device_module(device)
    check_rng(torch, rng, device, work)

    class CheckpointTrainer(SFTTrainer):
        def _save_rng_state(self, output_dir):
            super()._save_rng_state(output_dir)
            torch.save(rng.get_rng_state(), Path(output_dir) / "device_rng.pt")

        def _load_rng_state(self, checkpoint):
            super()._load_rng_state(checkpoint)
            saved = torch.load(
                Path(checkpoint) / "device_rng.pt",
                map_location="cpu",
                weights_only=True,
            )
            rng.set_rng_state(saved)
            assert torch.equal(rng.get_rng_state(), saved)
            self.device_rng_restored = True

        def training_step(self, model, inputs, num_items_in_batch=None):
            batch = hashlib.sha256()
            for key, value in sorted(inputs.items()):
                value = value.detach().cpu().contiguous()
                batch.update(str((key, str(value.dtype), tuple(value.shape))).encode())
                batch.update(value.view(torch.uint8).numpy().tobytes())
            self.batch_hashes.append(batch.hexdigest())
            loss = super().training_step(model, inputs, num_items_in_batch)
            self.executed_losses.append(loss.detach().float().cpu().item())
            return loss

    model_dir = work / "model"
    stage("model_download")
    snapshot_download(MODEL, revision=REVISION, local_dir=model_dir, token=False)
    stage("data_load")
    data_dir = work / "data"
    data_dir.mkdir()
    rows = "".join(
        json.dumps(
            {"prompt": f"Synthetic key {key} equals", "completion": f" {color}."},
            separators=(",", ":"),
        )
        + "\n"
        for key, color in zip(
            "ABCDEF", ("blue", "green", "red", "yellow", "purple", "orange")
        )
    )
    assert hashlib.sha256(rows.encode()).hexdigest() == DATA_SHA
    (data_dir / "train.jsonl").write_text(rows)
    dataset = load_dataset(str(data_dir))["train"]

    class Audit(TrainerCallback):
        def __init__(self, phase, checkpoint=None):
            self.phase = phase
            self.checkpoint = checkpoint
            self.start = None
            self.steps = []
            self.grad_checks = 0
            self.optimizer_restored = False
            self.scheduler_restored = False
            self.adapter_restored = None

        def on_train_begin(
            self,
            args,
            state,
            control,
            optimizer=None,
            lr_scheduler=None,
            model=None,
            **kwargs,
        ):
            self.start = state.global_step
            if self.checkpoint is not None:
                if self.phase.startswith("lora"):
                    torch.testing.assert_close(
                        get_peft_model_state_dict(model),
                        load_file(
                            self.checkpoint / "adapter_model.safetensors", device="cpu"
                        ),
                        rtol=0,
                        atol=0,
                        check_device=False,
                    )
                    self.adapter_restored = True
                saved = torch.load(
                    self.checkpoint / "optimizer.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                assert saved["state"]
                for value in saved["state"].values():
                    assert value["step"].item() == state.global_step == 3
                    assert {"exp_avg", "exp_avg_sq"} <= value.keys()
                torch.testing.assert_close(
                    optimizer.state_dict(), saved, rtol=0, atol=0, check_device=False
                )
                # Moments follow the model device; AdamW step scalars may stay on CPU.
                assert all(
                    value[key].device.type == device
                    for value in optimizer.state.values()
                    for key in ("exp_avg", "exp_avg_sq")
                )
                self.optimizer_restored = True
                torch.testing.assert_close(
                    lr_scheduler.state_dict(),
                    torch.load(
                        self.checkpoint / "scheduler.pt",
                        map_location="cpu",
                        weights_only=True,
                    ),
                    rtol=0,
                    atol=0,
                    check_device=False,
                )
                self.scheduler_restored = True

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            stage(self.phase + "_gradient_check")
            grads = [
                p.grad
                for p in model.parameters()
                if p.requires_grad and p.grad is not None
            ]
            assert grads and all(g.device.type == device for g in grads)
            assert all(
                torch.isfinite(g.detach().float().cpu()).all().item() for g in grads
            )
            self.grad_checks += 1

        def on_step_end(self, args, state, control, **kwargs):
            self.steps.append(state.global_step)
            stage(self.phase + "_step_done")

    def train(name, resume=False):
        phase = name + ("_resume" if resume else "_fresh")
        stage(phase + "_args")
        out = work / (name + ("-resumed" if resume else ""))
        options = [
            "--model_name_or_path",
            str(model_dir),
            "--dataset_name",
            str(data_dir),
            "--trust_remote_code",
            "true",
            "--dtype",
            "float32",
            "--attn_implementation",
            "sdpa",
            "--use_cpu",
            str(device == "cpu").lower(),
            "--bf16",
            "false",
            "--fp16",
            "false",
            "--max_length",
            "64",
            "--pad_to_multiple_of",
            "64",
            "--packing",
            "false",
            "--padding_free",
            "false",
            "--per_device_train_batch_size",
            "1",
            "--gradient_accumulation_steps",
            "1",
            "--dataloader_pin_memory",
            "false",
            "--gradient_checkpointing",
            "false",
            "--torch_compile",
            "false",
            "--optim",
            "adamw_torch",
            "--max_steps",
            "5",
            "--logging_steps",
            "1",
            "--logging_nan_inf_filter",
            "false",
            "--eval_strategy",
            "no",
            "--save_strategy",
            "steps",
            "--save_steps",
            "3",
            "--report_to",
            "none",
            "--push_to_hub",
            "false",
            "--seed",
            "42",
            "--learning_rate",
            "2e-4" if name == "lora" else "2e-5",
            "--output_dir",
            str(out),
            "--use_peft",
            str(name == "lora").lower(),
        ]
        if name == "lora":
            options += [
                "--lora_r",
                "8",
                "--lora_alpha",
                "16",
                "--lora_dropout",
                "0.05",
                "--lora_target_modules",
                "all-linear",
            ]
        _, args, model_args, _ = make_parser().parse_args_and_config(
            args=options, fail_with_unknown_args=True
        )
        args.model_init_kwargs = dict(
            revision=model_args.model_revision,
            trust_remote_code=args.trust_remote_code,
            attn_implementation=model_args.attn_implementation,
            dtype=model_args.dtype,
        )
        set_seed(42)
        checkpoint = work / name / "checkpoint-3"
        audit = Audit(phase, checkpoint if resume else None)
        stage(phase + "_init")
        trainer = CheckpointTrainer(
            model=model_args.model_name_or_path,
            args=args,
            train_dataset=dataset,
            quantization_config=get_quantization_config(model_args),
            peft_config=get_peft_config(model_args),
            callbacks=[audit],
        )
        trainer.batch_hashes, trainer.executed_losses = [], []
        trainer.device_rng_restored = False
        assert trainer.accelerator.device.type == device
        assert trainer.accelerator.num_processes == 1
        if resume:
            assert (checkpoint / "trainer_state.json").is_file()
            assert (checkpoint / "optimizer.pt").is_file()
            assert (checkpoint / "scheduler.pt").is_file()
        stage(phase + "_train")
        # Temporary adapter file I/O staging for PEFT #4242 / safetensors #988.
        # Scope to this model instance and this resume call only; the original
        # Trainer still restores model, optimizer, scheduler and RNG state.
        restore = nullcontext()
        if resume and name == "lora":
            stage("lora_resume_adapter_cpu_staging")
            restore = patch.object(
                trainer.model,
                "load_adapter",
                partial(trainer.model.load_adapter, torch_device="cpu"),
            )
        with restore:
            trainer.train(resume_from_checkpoint=str(checkpoint) if resume else None)
        stage(phase + "_verify")
        assert trainer.state.global_step == 5
        assert audit.start == (3 if resume else 0)
        assert audit.steps == (list(range(4, 6)) if resume else list(range(1, 6)))
        assert audit.grad_checks == len(audit.steps)
        assert all(p.device.type == device for p in trainer.model.parameters())
        assert all(
            p.dtype == torch.float32
            for p in trainer.model.parameters()
            if p.requires_grad
        )
        logged = [e for e in trainer.state.log_history if "loss" in e]
        assert [e["step"] for e in logged] == list(range(1, 6))
        losses = trainer.executed_losses
        assert len(losses) == len(audit.steps)
        assert all(math.isfinite(x) for x in losses)
        audit.batch_hashes = trainer.batch_hashes
        audit.device_rng_restored = trainer.device_rng_restored
        stage(phase + "_save")
        trainer.save_model(str(out))
        return losses, audit

    def load_model(name, path):
        base = AutoModelForCausalLM.from_pretrained(
            model_dir if name == "lora" else path,
            trust_remote_code=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        return (
            PeftModel.from_pretrained(base, path, torch_device="cpu")
            if name == "lora"
            else base
        ).eval()

    def parameters(model):
        return {
            n: p.detach().float().cpu().clone() for n, p in model.named_parameters()
        }

    def delta(left, right):
        assert left.keys() == right.keys()
        return max((left[n] - right[n]).abs().max().item() for n in left)

    receipt = dict(
        model_revision=REVISION,
        data_sha256=DATA_SHA,
        device=device,
        dtype="float32",
        protocol=PROTOCOL,
    )
    for name in ("lora", "full"):
        losses, fresh = train(name)
        resumed_losses, audit = train(name, resume=True)
        stage(name + "_reload")
        continuous = load_model(name, work / name)
        restarted = load_model(name, work / (name + "-resumed"))
        middle = load_model(name, work / name / "checkpoint-3")
        a, b, mid = parameters(continuous), parameters(restarted), parameters(middle)
        assert delta(mid, b) > 0
        if name == "lora":
            assert any(
                torch.count_nonzero(p).item() for n, p in a.items() if "lora_B" in n
            )
        else:
            initial = parameters(load_model(name, model_dir))
            assert delta(initial, a) > 0
        stage(name + "_parity")
        batch_parity = fresh.batch_hashes[3:] == audit.batch_hashes
        comparison = dict(
            protocol=PROTOCOL,
            phase=name,
            device=device,
            losses=losses[3:],
            resumed_losses=resumed_losses,
            max_parameter_delta=delta(a, b),
            max_loss_delta=max(abs(a - b) for a, b in zip(losses[3:], resumed_losses)),
            batch_parity=batch_parity,
            device_rng_restored=audit.device_rng_restored,
            adapter_restored=audit.adapter_restored,
        )
        print(
            COMPARISON + json.dumps(comparison, sort_keys=True, allow_nan=False),
            flush=True,
        )
        assert batch_parity and audit.device_rng_restored
        # Compare resumed and uninterrupted paths on the same device/dtype.
        for n in a:
            torch.testing.assert_close(a[n], b[n], rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(
            torch.tensor(losses[3:]), torch.tensor(resumed_losses), rtol=1e-4, atol=1e-6
        )
        stage(name + "_inference")
        with torch.no_grad():
            for model in (continuous, restarted):
                logits = model.to(device)(
                    input_ids=torch.tensor([[1, 2, 3]], device=device), use_cache=False
                ).logits
                assert (
                    logits.device.type == device
                    and torch.isfinite(logits.float().cpu()).all().item()
                )
        receipt[name] = dict(
            losses=losses,
            resumed_losses=resumed_losses,
            steps=5,
            resume_start=3,
            resumed_steps=[4, 5],
            finite_gradients=True,
            checkpoint_reload=True,
            optimizer_restored=audit.optimizer_restored,
            scheduler_restored=audit.scheduler_restored,
            adapter_restored=audit.adapter_restored,
            device_rng_restored=audit.device_rng_restored,
            batch_parity=batch_parity,
            weight_updates=True,
            resume_weight_updates=True,
            resume_max_abs_delta=delta(a, b),
        )
        print(f"TINY_LFM3_STAGE={name}_passed", flush=True)

    print(
        PREFIX
        + json.dumps(
            validate_receipt(receipt, device), sort_keys=True, allow_nan=False
        ),
        flush=True,
    )


def relay_training(python, script, work):
    """Forward only approved child diagnostics through the parent kernel stream."""
    import re
    import subprocess

    safe_marker = re.compile(
        r"TINY_LFM3_STAGE=(setup|imports|device_check|model_download|data_load|"
        r"(lora|full)_(fresh|resume)_(args|init|train|gradient_check|step_done|verify|save)|"
        r"(lora|full)_(reload|parity|inference|passed)|lora_resume_adapter_cpu_staging)"
        r"|TINY_LFM3_ERROR=(AssertionError|RuntimeError|NotImplementedError|ValueError|"
        r"TypeError|AttributeError|ImportError|ModuleNotFoundError|OSError|ConnectionError|"
        r"TimeoutError|KeyError|IndexError|HTTPError|HfHubHTTPError|RepositoryNotFoundError|"
        r"LocalEntryNotFoundError|EntryNotFoundError|OutOfMemoryError|SafetensorError|Other)"
        r"|TINY_LFM3_ERROR_CATEGORY=(unsupported_operation|device_mismatch|out_of_memory|"
        r"dependency_import|download_or_network|assertion|adapter_device_unsupported|other)"
        r"|TINY_LFM3_RNG=tpu_serialized_replay_passed"
        r"|TINY_LFM3_LINE=[1-9][0-9]{0,3}"
    )
    print("TINY_LFM3_CHILD=launch_started", flush=True)
    try:
        child = subprocess.Popen(
            [python, "-u", script, "tpu", work],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, ValueError):
        print("TINY_LFM3_CHILD=launch_failed", flush=True)
        raise SystemExit(1) from None
    print("TINY_LFM3_CHILD=launched", flush=True)
    receipt = None
    receipt_count = 0
    diagnostic_lines = []
    with child:
        # Relay progress as it arrives. Unrecognised child output is discarded.
        for raw in child.stdout:
            line = raw.rstrip("\r\n")
            if line.startswith(PREFIX):
                receipt_count += 1
                if receipt_count == 1 and len(line) <= 4096:
                    try:
                        receipt = validate_receipt(
                            json.loads(line[len(PREFIX) :]), "tpu"
                        )
                    except (
                        AssertionError,
                        ValueError,
                        TypeError,
                        KeyError,
                        OverflowError,
                        RecursionError,
                    ):
                        receipt = None
            elif line.startswith(COMPARISON):
                if len(diagnostic_lines) < 3:
                    diagnostic_lines.append(line if len(line) <= 4096 else "invalid")
            elif safe_marker.fullmatch(line):
                print(line, flush=True)
        rc = child.wait()
    print(f"TINY_LFM3_CHILD_EXIT={rc}", flush=True)
    validated = None
    try:
        validated = comparisons(diagnostic_lines)
        if not rc and receipt is not None:
            validate_receipt(receipt, "tpu", validated)
    except Exception:  # Any parse/schema failure invalidates the success evidence.
        receipt = None
    for line in validated or []:
        print(line, flush=True)
    if rc:
        # POSIX signals are negative subprocess return codes. Preserve the
        # raw code above, and use conventional 128+signal as the CLI status.
        raise SystemExit(rc if rc > 0 else 128 - rc)
    if receipt_count != 1 or receipt is None:
        print("TINY_LFM3_CHILD=receipt_invalid", flush=True)
        raise SystemExit(1)
    print(PREFIX + json.dumps(receipt, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    if mode in ("receipt", "diagnostics"):
        try:
            output = Path(path).read_text().splitlines()
            diagnostic_lines = comparisons(
                [s for s in output if s.startswith(COMPARISON)]
            )
            if mode == "diagnostics":
                for line in diagnostic_lines:
                    print(line)
            else:
                lines = [s for s in output if s.startswith(PREFIX)]
                assert len(lines) == 1 and len(lines[0]) <= 4096
                assert [s for s in output if s.startswith("TINY_LFM3_CHILD_EXIT=")] == [
                    "TINY_LFM3_CHILD_EXIT=0"
                ]
                print(
                    PREFIX
                    + json.dumps(
                        validate_receipt(
                            json.loads(lines[0][len(PREFIX) :]), "tpu", diagnostic_lines
                        ),
                        sort_keys=True,
                        allow_nan=False,
                    )
                )
        except Exception:  # Never publish unvalidated log content or exception text.
            raise SystemExit(
                "Invalid or missing tiny LFM3 receipt; no raw output published."
            ) from None
    else:
        try:
            run_control(mode, path)
        except Exception as error:
            report_failure(error)
            raise SystemExit(1) from None
