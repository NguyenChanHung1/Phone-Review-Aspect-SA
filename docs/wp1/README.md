# WP1 · Pipeline, LLM prompting and LLM fine-tuning

[Results notebook](results.ipynb) · [Report draft](report.md) · [Four slide drafts](slides.md)

Figures: [examples in the prompt](shots_curve.png) · [three-hop against zero-shot](three_hop_effect.png) · [fine-tuning](fine_tuning.png)

The notebook holds every table and figure of the draft. It reads the committed JSON scores and needs neither the dataset nor a GPU.
To run it again from the repository root, which also rewrites the figures:

```sh
uv run --no-project --with nbconvert --with ipykernel --with pandas --with matplotlib \
    jupyter nbconvert --to notebook --execute --inplace docs/wp1/results.ipynb
```

## Runs behind the scores

| Model and prompt | Result folder |
|---|---|
| Qwen3-8B, zero-shot | [3002ee76-seed0](../../results/llm-prompting/3002ee76-seed0) |
| Qwen3-8B, few-shot, k = 10 | [5a31cb11-seed0](../../results/llm-prompting/5a31cb11-seed0) |
| Qwen3-8B, three-hop | [4438380c-seed0](../../results/llm-prompting/4438380c-seed0) |
| Qwen3-14B, zero-shot | [4c83992a-seed0](../../results/llm-prompting/4c83992a-seed0) |
| Qwen3-14B, few-shot, k = 10 | [5c850c1c-seed0](../../results/llm-prompting/5c850c1c-seed0) |
| Qwen3-14B, three-hop | [891d6ecd-seed0](../../results/llm-prompting/891d6ecd-seed0) |
| Qwen3-8B, fine-tuned for one epoch | [27a6c28f-seed0](../../results/llm-sft/27a6c28f-seed0) |

The few-shot runs with k = 1, 3, 5 and 20 were scored on dev only.
The paired bootstrap comparisons are in [results/compare](../../results/compare).

## Run the models again

The repository README explains how to serve the models, in [LLM prompting](../../README.md#llm-prompting) and [LLM fine-tuning](../../README.md#llm-fine-tuning).
Answers, predictions and LoRA weights are not in git, so a fresh checkout needs a GPU for the steps below. We used an RTX 4060 Ti with 16 GB.

```sh
# Serve the model first: scripts/serve_llm.sh Qwen/Qwen3-14B-AWQ
uv run python scripts/run.py --method llm-prompting --set model=Qwen/Qwen3-14B-AWQ --set prompt=few-shot --set k=10

# Fine-tuning, with no model server running
uv run --script scripts/sft_train.py --until-epoch 1
```

To compare two runs, for example zero-shot with three-hop on the 14B model:

```sh
uv run python scripts/compare.py --split test --final \
    --a results/llm-prompting/4c83992a-seed0/test.json \
    --b results/llm-prompting/891d6ecd-seed0/test.json \
    --out results/compare/rq5-14b-zero-shot-vs-three-hop-test.json
```
