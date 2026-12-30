# Qwen3-VL Tiny-RS for Remote Sensing

[Training code](https://github.com/chagmgang/Qwen-VL-Series-Finetune) · [Models and datasets](https://huggingface.co/collections/KevinCha/qwen3-vl-tiny-rs-2b-instruct) · [Original TinyRS repository](https://github.com/aybora/TinyRS/tree/main) · [TinyRS-R1 paper](https://arxiv.org/abs/2505.12099)

We adapt Qwen3-VL-2B-Instruct and Qwen3-VL-8B-Instruct to satellite and aerial imagery using the supervised training stages of [TinyRS](https://github.com/aybora/TinyRS). We study how adding **12,605 detailed image–caption pairs** to the original pretraining set affects scene classification, visual question answering and visual grounding.

Both model sizes undergo caption pretraining and supervised instruction fine-tuning (SFT). The 2B experiments also include a baseline without caption pretraining, a comparison with the same number of optimizer updates, and chain-of-thought (CoT) fine-tuning. The released checkpoints cover supervised training only. The GRPO stage of the original TinyRS-R1 pipeline is outside this release.

## Datasets

| Dataset | Purpose | Files used in these experiments |
| --- | --- | --- |
| [KevinCha/VHM_VersaD_append](https://huggingface.co/buckets/KevinCha/VHM_VersaD_append) | Caption pretraining | `list_pretrain_corrected.json` and `list_pretrain_corrected_custom_repeat_1.json` |
| [KevinCha/VHM_dataset_sft](https://huggingface.co/buckets/KevinCha/VHM_dataset_sft) | Instruction tuning and CoT fine-tuning | `list_sft_oversampled.json` and `list_sft_reasoning_oversampled.json` |
| [KevinCha/scorers_datasets_eval](https://huggingface.co/buckets/KevinCha/scorers_datasets_eval) | Evaluation | `scorers_datasets_eval.zip` contains classification, RSVQA, visual grounding and LHRS-Bench data |

The original caption set contains 1,390,405 pairs. The augmented set includes each additional pair once, bringing the total to 1,403,010. Both manifests are included in the caption bucket. Use the augmented manifest directly without concatenating the two files.

## Models

Each checkpoint link opens a full model on Hugging Face. For a first comparison, try the **2B original** and **2B augmented** SFT checkpoints on the same evaluation split.

| Size | Caption pretraining | Pretrained checkpoint | Instruction-tuned checkpoint | Reasoning checkpoint |
| --- | --- | --- | --- | --- |
| 2B | None | [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | [SFT](https://huggingface.co/KevinCha/Qwen3-VL-2B-Instruct-SFT) | [SFT-CoT](https://huggingface.co/KevinCha/Qwen3-VL-2B-Instruct-SFT-CoT) |
| 2B | Original | [PRETRAINo](https://huggingface.co/KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo) | [PRETRAINo-SFT](https://huggingface.co/KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT) | [PRETRAINo-SFT-CoT](https://huggingface.co/KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT-CoT) |
| 2B | Augmented | [PRETRAIN1a](https://huggingface.co/KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a) | [PRETRAIN1a-SFT](https://huggingface.co/KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT) | [PRETRAIN1a-SFT-CoT](https://huggingface.co/KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT-CoT) |
| 2B | Original, fixed steps | [PRETRAINo-max-step](https://huggingface.co/KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step) | [SFT](https://huggingface.co/KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT) | [SFT-CoT](https://huggingface.co/KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT-CoT) |
| 8B | Original | [PRETRAINo](https://huggingface.co/KevinCha/Qwen3-VL-8B-Instruct-PRETRAINo) | [PRETRAINo-SFT](https://huggingface.co/KevinCha/Qwen3-VL-8B-Instruct-PRETRAINo-SFT) | — |
| 8B | Augmented | [PRETRAINa](https://huggingface.co/KevinCha/Qwen3-VL-8B-Instruct-PRETRAINa) | [PRETRAINa-SFT](https://huggingface.co/KevinCha/Qwen3-VL-8B-Instruct-PRETRAINa-SFT) | — |

The 8B base model is [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct). The augmented 8B scripts use `PRETRAIN1a` in their filenames and `PRETRAINa` in the published model IDs. The fixed-step 2B scripts use `max-steps` in filenames and `max-step` on the Hub. In `PRETRAINo`, the final character is a lowercase letter *o*.

## Installation

Clone the repository and check out the revision that includes the training scripts and evaluation client. Run the remaining commands in Bash from the repository root.

```bash
git clone https://github.com/chagmgang/Qwen-VL-Series-Finetune.git
cd Qwen-VL-Series-Finetune
git checkout --detach 2711c163266c1bd2fc1ba79c597e7ff56029673c
```

For evaluation only, skip to [Evaluation](#evaluation). For training, use Linux x86-64, Python 3.11 and an NVIDIA driver compatible with CUDA 12.8.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
hf version
```

The training scripts use FlashAttention 2 and DeepSpeed. Install FlashAttention after PyTorch, with a compatible CUDA toolkit and C++ compiler available.

```bash
python -m pip install flash-attn --no-build-isolation
python -c 'import torch, flash_attn; print(torch.cuda.device_count(), torch.cuda.is_bf16_supported())'
```

## Data preparation

Download only the stages you plan to run. For SFT from a published checkpoint, the instruction bucket is sufficient. For evaluation alone, go directly to [Evaluation](#evaluation).

```bash
# Caption pretraining, approximately 186.6 GB
hf buckets sync hf://buckets/KevinCha/VHM_VersaD_append ./VHM_VersaD

# SFT and CoT, approximately 49.7 GB
hf buckets sync hf://buckets/KevinCha/VHM_dataset_sft ./VHM_dataset_sft
```

The training scripts expect the local caption directory to be named `VHM_VersaD`. Extract each TAR file in its parent directory to preserve the relative paths in the JSON manifests. Reserve additional disk space for the extracted images and checkpoints.

```bash
for archive in VHM_VersaD/*/*.tar VHM_dataset_sft/*/*.tar; do
    [ -f "$archive" ] || continue
    tar -xf "$archive" -C "$(dirname "$archive")" || break
done
```

For example, the first SFT image should resolve to `VHM_dataset_sft/DOIR-RSVG/716_13741.jpg`. Each training record pairs an image path with alternating `human` and `gpt` turns. CoT records include `<reasoning>` and `<answer>` tags in the assistant response.

## Training

The [training scripts](https://github.com/chagmgang/Qwen-VL-Series-Finetune/tree/2711c163266c1bd2fc1ba79c597e7ff56029673c/scripts) fine-tune the language model, vision encoder and multimodal merger. The default configuration uses one node with eight GPUs, BF16, gradient checkpointing and DeepSpeed ZeRO-3 with CPU offload. Four examples per GPU and four gradient accumulation steps give an effective batch size of 128.

### SFT from a released checkpoint

To reproduce the 2B comparison without running caption pretraining, download the SFT data and run the following commands. Each script loads its own published pretraining checkpoint and trains for one epoch on the same 151,588 instruction examples.

```bash
# Original captions
bash scripts/finetune-test-zero3-offload-2B-TinyRS-R1-PRETRAINo-SFT.sh

# Original captions plus 12,605 additional pairs
bash scripts/finetune-test-zero3-offload-2B-TinyRS-R1-PRETRAIN1a-SFT.sh
```

The resulting models are saved under `benchmark/TinyRS-R1-2B-PRETRAINo-SFT/` and `benchmark/TinyRS-R1-2B-PRETRAIN1a-SFT/`. For the 8B comparison, use the corresponding scripts with `8B` in place of `2B`.

## Evaluation

Run [`evaluation/eval_tiny_rs.py`](https://github.com/chagmgang/Qwen-VL-Series-Finetune/blob/2711c163266c1bd2fc1ba79c597e7ff56029673c/evaluation/eval_tiny_rs.py) against a vLLM server. The example below evaluates **2B PRETRAIN1a-SFT** on all 12 splits using two terminals on the same machine. Start both terminals in the repository root.

### Terminal 1 — Start vLLM

Use a BF16-capable GPU and a separate [vLLM environment](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/). Leave the server running while you prepare the data and run the client.

```bash
python3.11 -m venv .venv-vllm
source .venv-vllm/bin/activate
python3 -m pip install uv
uv pip install vllm --torch-backend=auto

MODEL=KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT
vllm serve "$MODEL" \
    --served-model-name "$MODEL" \
    --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 --max-model-len 16384
```

### Terminal 2 — Prepare the data and run the evaluation

Create a lightweight client environment and extract the [evaluation archive](https://huggingface.co/buckets/KevinCha/scorers_datasets_eval). The directory passed to `--data_root` should contain `cls_AID.json` and the other split files.

```bash
python3.11 -m venv .venv-eval
source .venv-eval/bin/activate
python3 -m pip install "huggingface-hub==2.8.0" openai numpy pandas pillow tqdm

hf buckets sync hf://buckets/KevinCha/scorers_datasets_eval ./eval
python3 -m zipfile -e eval/scorers_datasets_eval.zip eval
```

Once vLLM is ready, check the model ID and run the evaluator. Set `--model_path` to the exact ID used for `--served-model-name`. The evaluator uses this ID to select the task prompts.

```bash
curl -fsS http://127.0.0.1:8000/v1/models

MODEL=KevinCha/Qwen3-VL-2B-Instruct-PRETRAIN1a-SFT
python3 evaluation/eval_tiny_rs.py \
    --vllm_url http://127.0.0.1:8000/v1 \
    --model_path "$MODEL" \
    --data_root ./eval/scorers_datasets_eval \
    --output_dir ./eval/results \
    --temperature 0 \
    --max_new_tokens 4096
```

The script runs all **22,305 examples** across five scene classification splits, five RSVQA splits, DIOR-RSVG and LHRS-Bench. This revision ignores `--limit`.

For each split, the client saves raw predictions (`*_eval.jsonl`) and scored records (`*_eval.json`) in `eval/results/`. It reports accuracy for classification, RSVQA and LHRS-Bench, and precision at IoU ≥ 0.5 for DIOR-RSVG.

For the original-caption baseline, restart vLLM and rerun the client with `MODEL=KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-SFT` in both terminals. For the fixed-step baseline, use `KevinCha/Qwen3-VL-2B-Instruct-PRETRAINo-max-step-SFT`.

For a local checkpoint, use its directory as the first argument to `vllm serve` and keep the corresponding published ID for `--served-model-name` and `--model_path`. Use a separate `--output_dir` to avoid overwriting results for that ID.

## Acknowledgements

We thank the authors of [TinyRS](https://github.com/aybora/TinyRS) for the training and evaluation setup, [VHM](https://github.com/opendatalab/VHM) for the remote sensing data, [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) for the base models, [Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune) for the training framework, and [ScoreRS](https://github.com/NJU-LHRS/ScoreRS) for the evaluation resources.
