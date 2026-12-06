# Native LFM3 control on Colab (fork only)

**Status:** dependency resolution and baseline CPU tests passed; Colab commands below are a staged, unexecuted hardware procedure, not a claim of TPU training support. No new trainer, patch, dependency fork, or upstream submission.

## Evidence

- Source baseline: 64db0c24160b417c47f4bdf2e74b4f6ced856c5e (#62 + #63).
- [Actions run 47647407416](https://github.com/edithatogo/liquid-finetune/actions/runs/47647407416): 12 split-isolation tests, 293 config/numerics/distribution tests (includes those 12; 16 warnings), existing pre-commit and clean diff passed.
- [Resolution job](https://github.com/edithatogo/liquid-finetune/actions/runs/47647407416/job/146075400878): 65 packages, Linux/Python 3.12 binary wheels, CPU PyTorch. native-control-requirements.txt is the matching resolver stdout and cat output (65 pins, 1424 SHA256 entries). Not the full Liquid dependency profile; no GPU group or root/ROCm lock changes.
- [Official Colab CLI](https://github.com/googlecolab/google-colab-cli) and [TorchTPU installation](https://pytorch.org/get-started/additional-platforms/). [Unmodified TRL SFT script at v1.9.0](https://github.com/huggingface/trl/blob/v1.9.0/trl/scripts/sft.py).

## Run with your existing authenticated CLI

On a Linux/macOS machine, from a checkout of fork/tpu-baseline-qualification, verify account allocation/compute-unit limits first. No patient data or institutional credentials. Use your approved authentication method; ADC below requires your existing authorized Colab scopes. Do not commit tokens or ADC JSON. No paid allocation without approval.

```bash
uv tool install google-colab-cli
colab --auth=adc sessions
colab --auth=adc usage
# Only after quota/cost approval and checking the session name is unused:
colab --auth=adc new -s lft-native-control --tpu v6e1
colab --auth=adc status -s lft-native-control
colab --auth=adc upload -s lft-native-control fork-qualification/native-control-requirements.txt /content/native-control-requirements.txt
colab --auth=adc ssh -s lft-native-control
```

In the remote shell, use a separate virtual environment, not Colab's preinstalled CUDA environment. Check Linux x86-64 and Python 3.12; ensure uv 0.10.0 is available, install from public packages if needed. Use the official PyTorch CPU index via uv's torch-backend option. Use /content, not /tmp.

```bash
uv venv --python 3.12 /content/lft-native
source /content/lft-native/bin/activate
uv pip sync /content/native-control-requirements.txt --require-hashes --torch-backend cpu --only-binary :all:
uv pip check
python -c 'import torch; print(torch.__version__, torch.accelerator.current_accelerator()); x=torch.randn(2,2,device="tpu"); print(x.mm(x)); assert x.device.type=="tpu"'
python -c 'from accelerate import Accelerator; a=Accelerator(); print(a.device); assert a.device.type=="tpu"'
```

If either device check fails, stop. Do not substitute CPU or patch CUDA checks. Native TorchTPU imports through PyTorch; use its supported diagnostics. Record package inventory, actual TPU type and memory, wall time, and full error if any.

## Existing native TRL script

Choose the public, ungated post-trained [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) checkpoint at f382538cba9c99c6706a608e91c567c7b530b751 (1.73B parameters, BF16, custom remote model code, approximately 3.46 GB weights). Read the model license and pinned remote Python code before executing it. The small [TRL zen test fixture](https://huggingface.co/datasets/trl-internal-testing/zen) at 47aee340f33dd6161e2baa618240b8514666c822 has an existing conversational prompt/completion config with train/test splits; no clinical data. Dataset card does not declare a license; confirm permitted use before download or use an appropriately licensed synthetic fixture instead. This is a mechanics test, not a medical evaluation dataset.

```bash
hf download LiquidAI/LFM3-1.7B --revision f382538cba9c99c6706a608e91c567c7b530b751 --local-dir /content/lfm3
hf download trl-internal-testing/zen --repo-type dataset --revision 47aee340f33dd6161e2baa618240b8514666c822 --local-dir /content/zen
python -m trl.scripts.sft --help
# Verify exact flags and local dataset loading before committing to training.
python -m trl.scripts.sft \
  --model_name_or_path /content/lfm3 --trust_remote_code true \
  --dataset_name /content/zen --dataset_config conversational_prompt_completion \
  --dtype bfloat16 --attn_implementation sdpa --bf16 true \
  --max_length 128 --pad_to_multiple_of 128 --packing false --padding_free false \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
  --dataloader_pin_memory false --gradient_checkpointing false --torch_compile false \
  --optim adamw_torch --learning_rate 2e-4 --max_steps 5 \
  --logging_steps 1 --eval_strategy no --save_strategy steps --save_steps 5 \
  --report_to none --push_to_hub false --seed 42 \
  --use_peft --lora_r 8 --lora_alpha 16 --lora_target_modules all-linear \
  --output_dir /content/lfm3-control-lora
```

The script is existing TRL code (no implementation changes). Start with LoRA. Full SFT: omit the PEFT flags, use learning rate 2e-5 and separate /content/lfm3-control-full output; first check memory budget, as full SFT can exceed single-chip HBM. No quantization, FA2, packing, async/pinned transfers or compiler optimization. Record actual Trainer placement (the independent Accelerator probe alone is insufficient), five completed optimizer updates, finite losses/gradients, changed weights and checkpoint/adapter reload. The v1.9.0 script calls trainer.train() without passing resume_from_checkpoint, so do not claim a resumed step from a flag alone; identify an existing resume-capable entrypoint and qualify it separately. No clinically meaningful accuracy claim from this fixture.

Retrieve logs and checkpoints before stopping, using existing colab download commands (archive directories on the remote if needed); stop the named VM even on failure. The same CLI procedure is the basis for a future manually authorized CI job, not a custom Colab backend.

```bash
# Back on the local terminal:
colab --auth=adc stop -s lft-native-control
```

Then attempt unchanged Liquid at 64db0c2 in its own isolated environment; the known CUDA-only probe and launcher guard remain a source-level concern. Native TRL success is not Liquid success. Do not change source or mark TPU-00 complete until the actual test evidence and residual defects are reviewed. No upstream submissions without express owner permission.
