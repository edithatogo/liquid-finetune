import pytest

from liquid_finetune.distribution.plan import resolve_execution


pytestmark = pytest.mark.configs


def _job(training_type="grpo", *, vllm_mode="colocate", **overrides):
    job = {
        "training_type": training_type,
        "model_name": "LFM2-1.2B",
        "training_config": {"vllm_mode": vllm_mode},
    }
    job.update(overrides)
    return job


RUNTIME = {
    "accelerator_family": "cuda",
    "accelerator_count": 1,
    "supported_dtypes": ["float32", "float16", "bfloat16"],
    "features": {},
}


@pytest.mark.parametrize("training_type", ["grpo", "vlm_grpo"])
def test_grpo_uses_local_path_only_for_one_gpu_colocate(training_type):
    assert resolve_execution(_job(training_type), RUNTIME).launcher == "local"
    assert (
        resolve_execution(_job(training_type, vllm_mode="server"), RUNTIME).launcher
        == "ray"
    )
    assert (
        resolve_execution(
            _job(training_type, grpo_rollout={"tensor_parallel_size": 2}),
            RUNTIME,
        ).launcher
        == "ray"
    )


def test_grpo_respects_explicit_ray_dispatch(monkeypatch):
    monkeypatch.setenv("LIQUID_LAUNCHER", "ray")
    assert resolve_execution(_job(), RUNTIME).launcher == "ray"


def test_grpo_respects_ray_worker_count(monkeypatch):
    monkeypatch.setenv("LIQUID_NUM_WORKERS", "2")
    runtime = {**RUNTIME, "accelerator_count": 2}
    assert resolve_execution(_job(), runtime).launcher == "ray"


@pytest.mark.parametrize(
    "training_type",
    ["sft", "dpo", "kto", "embedding", "colbert", "vlm_sft", "vlm_dpo"],
)
def test_all_synchronous_training_types_use_direct_one_gpu_path(training_type):
    assert resolve_execution(_job(training_type), RUNTIME).launcher == "local"


@pytest.mark.parametrize("training_type", ["moe_sft", "moe_dpo"])
def test_moe_training_uses_direct_path_without_expert_parallelism(training_type):
    assert (
        resolve_execution(
            _job(
                training_type,
                model_name="LFM2-8B-A1B",
                training_config={"moe_training": {"expert_parallel_size": 1}},
            ),
            RUNTIME,
        ).launcher
        == "local"
    )


def test_expert_parallelism_requires_distributed_runtime():
    with pytest.raises(ValueError, match="must be divisible"):
        resolve_execution(
            _job(
                "moe_sft",
                model_name="LFM2-8B-A1B",
                training_config={"moe_training": {"expert_parallel_size": 2}},
            ),
            RUNTIME,
        )


@pytest.mark.parametrize(
    "training_type,family,dataset_type,rejected",
    [
        ("sft", "tpu", None, False),
        ("grpo", "tpu", None, True),
        ("sft", "cpu", None, True),
        ("sft", "tpu", "vlm_sft", True),
    ],
)
def test_local_tpu_revalidates_plan_before_tokenizer(
    monkeypatch, tmp_path, training_type, family, dataset_type, rejected
):
    import importlib
    from types import SimpleNamespace

    module = importlib.import_module("liquid_finetune.distribution.local_trainer")
    facts = {**RUNTIME, "accelerator_family": family}
    if family == "cpu":
        facts.update(accelerator_count=0, supported_dtypes=["float32"])
    job = _job(
        training_type,
        dataset=([], []),
        dataset_type=dataset_type,
        training_config={"output_dir": str(tmp_path)},
    )
    cached_facts = (
        {**RUNTIME, "accelerator_family": "tpu"} if family == "cpu" else RUNTIME
    )
    job["_execution_plan"] = resolve_execution(job, cached_facts).to_dict()
    tokenizers, contexts = [], []
    monkeypatch.setattr(module, "probe_runtime", lambda: facts)
    monkeypatch.setattr(module, "normalize_visible_devices", lambda: None)
    monkeypatch.setattr(module, "set_seed", lambda seed: None)
    monkeypatch.setattr(
        module,
        "local_runtime",
        lambda: SimpleNamespace(device=SimpleNamespace(type=family)),
    )
    monkeypatch.setattr(
        module, "load_preprocessing_tokenizer", lambda *args: tokenizers.append(True)
    )
    monkeypatch.setattr(module, "worker_main", lambda context: contexts.append(context))
    monkeypatch.setattr(
        module, "hydrate_missing_ray_metrics", lambda result, path: result
    )

    if rejected:
        with pytest.raises(ValueError):
            module.local_trainer(job)
        assert tokenizers == contexts == []
    else:
        module.local_trainer(job)
        assert tokenizers == [True]
        assert len(contexts) == 1
        assert contexts[0].plan.device == contexts[0].runtime.device.type == "tpu"
        assert contexts[0].plan.launcher == "local"
