"""CPU-only dispatch characterization; no native device or training is emulated.

Run in the existing hash-pinned control environment with backend autoload disabled.
Exercise installed checkpoint helpers, real CPU RNG and real serialization.
Only out-of-tree accelerator discovery and its RNG module are mocked.
"""

import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch


def characterize():
    assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
    expected = {"torch": "2.11.0+cpu", "transformers": "5.21.0", "accelerate": "1.16.0"}
    assert all(importlib.metadata.version(k) == v for k, v in expected.items())

    import torch
    from accelerate.checkpointing import load_accelerator_state, save_accelerator_state
    from accelerate.state import PartialState
    from accelerate.utils import get_torch_accelerator_backend
    from transformers import Trainer
    from transformers.training_args import ParallelMode

    assert torch.accelerator.current_accelerator() is None
    assert not torch.cuda.is_available()
    assert not hasattr(torch.accelerator, "random")  # This is the pinned 2.11 API path.
    PartialState(cpu=True)  # Required by Accelerate's real logger.

    # These two helpers only use args; skip construction that would initialize a device.
    trainer = object.__new__(Trainer)
    trainer.args = SimpleNamespace(
        world_size=1, process_index=0, parallel_mode=ParallelMode.NOT_PARALLEL
    )
    sentinel = torch.tensor(
        [17, 29], dtype=torch.uint8
    )  # A call sentinel, not simulated TPU RNG.
    backend = SimpleNamespace(
        get_rng_state=Mock(return_value=sentinel), set_rng_state=Mock()
    )
    real_get_device_module = torch.get_device_module

    with (
        tempfile.TemporaryDirectory(
            prefix="trainer-rng-", dir=os.environ.get("RUNNER_TEMP", ".")
        ) as work,
        patch.object(
            torch.accelerator,
            "current_accelerator",
            return_value=torch.device("privateuseone"),
        ),
        patch.object(torch.accelerator, "is_available", return_value=True),
        patch.object(
            torch,
            "get_device_module",
            side_effect=lambda device: backend
            if device == "privateuseone"
            else real_get_device_module(device),
        ),
    ):
        assert get_torch_accelerator_backend() == ("privateuseone", torch.accelerator)
        trainer_dir = str(Path(work) / "trainer")
        trainer._save_rng_state(trainer_dir)
        expected_draw = torch.rand(4)
        trainer._load_rng_state(trainer_dir)
        assert torch.equal(torch.rand(4), expected_draw)  # Real CPU state was restored.
        backend.get_rng_state.assert_not_called()
        backend.set_rng_state.assert_not_called()

        accelerator_dir = Path(work) / "accelerate"
        accelerator_dir.mkdir()
        save_accelerator_state(
            str(accelerator_dir), [], [], [], [], process_index=0, step=3
        )
        backend.get_rng_state.assert_called_once_with()
        restored = load_accelerator_state(
            str(accelerator_dir), [], [], [], [], process_index=0
        )
        assert restored["step"] == 3
        backend.set_rng_state.assert_called_once()
        assert torch.equal(backend.set_rng_state.call_args.args[0], sentinel)

    return {
        "status": "characterized",
        "scope": "cpu_checkpoint_dispatch",
        "versions": expected,
        "backend": "mock_privateuseone",
        "trainer_cpu_rng_restored": True,
        "trainer_generic_rng_get_calls": 0,
        "trainer_generic_rng_set_calls": 0,
        "accelerate_generic_rng_get_calls": 1,
        "accelerate_generic_rng_set_calls": 1,
        "native_hardware_tested": False,
        "training_executed": False,
    }


if __name__ == "__main__":
    try:
        # Keep only the fixed receipt; never publish serialized state or library logs.
        with (
            open(os.devnull, "w") as quiet,
            contextlib.redirect_stdout(quiet),
            contextlib.redirect_stderr(quiet),
        ):
            receipt = characterize()
    except Exception as error:
        kind = type(error).__name__
        if kind not in (
            "AssertionError",
            "AttributeError",
            "TypeError",
            "RuntimeError",
            "ImportError",
            "KeyError",
            "ValueError",
            "OSError",
        ):
            kind = "Other"
        line = None
        tb = error.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == __file__:
                line = tb.tb_lineno
            tb = tb.tb_next
        print(
            "TRAINER_RNG_CONTROL="
            + json.dumps(
                {
                    "status": "failed",
                    "scope": "cpu_checkpoint_dispatch",
                    "error": kind,
                    "line": line,
                },
                sort_keys=True,
            )
        )
        raise SystemExit(1) from None
    print(
        "TRAINER_RNG_CONTROL="
        + json.dumps(receipt, sort_keys=True, separators=(",", ":"))
    )
