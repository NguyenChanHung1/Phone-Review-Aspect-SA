# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "accelerate==1.16.0",
#     "gptqmodel==7.15.0",
#     "optimum==2.3.1",
#     "peft==0.22.0",
#     "phone-rv-aspect-sa",
#     "torch==2.16.0",
#     "transformers==5.27.1",
#     "triton>=3.8.0",
# ]
#
# [tool.uv.sources]
# phone-rv-aspect-sa = { path = "..", editable = true }
# ///
"""Fine-tune a 4-bit AWQ chat model on the train split with LoRA (SFT).

The quantized weights stay frozen; only the LoRA matrices are trained. The
learning-rate schedule is laid out over --epochs, but training stops after
--until-epoch, so you can score an epoch before paying for the next one:

    uv run --script scripts/sft_train.py --max-steps 50     # speed test, saves nothing
    uv run --script scripts/sft_train.py --until-epoch 1
    uv run --script scripts/sft_train.py --until-epoch 2 --resume

uv installs the packages listed above in an environment of their own, so they
do not touch the repository's. Training needs the whole GPU: stop
scripts/serve_llm.sh first. HF_HOME and HF_HUB_OFFLINE are read from the
environment or .env.

Each run is a folder checkpoints/llm-sft/<name>/ (not in git):

    sft.json          settings, train size, git commit, losses of each epoch
    checkpoint-<n>/   adapter and optimizer state after n steps
    epoch-<e>         link to the checkpoint at the end of epoch e
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

from phone_aspect_sa.data import load_split
from phone_aspect_sa.methods.llm_prompting.client import setting
from phone_aspect_sa.methods.llm_sft.method import CHECKPOINTS_DIR, RUN_FILE
from phone_aspect_sa.methods.llm_sft.prompts import IGNORE_INDEX, training_example
from phone_aspect_sa.runner import git_state

for _name in ("HF_HOME", "HF_HUB_OFFLINE"):  # before transformers reads them
    if setting(_name):
        os.environ[_name] = setting(_name)
os.environ["USE_HUB_KERNELS"] = "NO"  # else transformers downloads optional GPU code from the Hub

import gptqmodel  # noqa: E402, F401  before the model loads: importing it halfway through fails
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    AwqConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_callback import PrinterCallback, ProgressCallback  # noqa: E402

# Attention only. With LoRA on the MLP layers too, the outputs of the last MLP
# grew a hundredfold within an epoch and training diverged, also at half the rate.
LORA_LAYERS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="qwen3-8b-awq-r16", help="run name (default: %(default)s)")
    parser.add_argument("--until-epoch", type=int, default=1, help="stop after this epoch (default: %(default)s)")
    parser.add_argument("--resume", action="store_true", help="continue the run from its last checkpoint")
    parser.add_argument("--max-steps", type=int, help="speed test: stop after this many steps and save nothing")
    group = parser.add_argument_group("hyperparameters, fixed when the run starts (--resume reads them from sft.json)")
    group.add_argument("--model", default="Qwen/Qwen3-8B-AWQ")
    group.add_argument("--epochs", type=int, default=3, help="length of the learning-rate schedule")
    group.add_argument("--lr", type=float, default=1e-4)
    group.add_argument("--max-grad-norm", type=float, default=0.3, help="clip the gradient to this norm")
    group.add_argument("--rank", type=int, default=16)
    group.add_argument("--alpha", type=int, default=32)
    group.add_argument("--dropout", type=float, default=0.05)
    group.add_argument("--batch-size", type=int, default=8, help="reviews on the GPU at once")
    group.add_argument("--grad-accum", type=int, default=2, help="batches per weight update")
    group.add_argument("--seed", type=int, default=0)
    group.add_argument("--checkpointing", action=argparse.BooleanOptionalAction, default=True,
                       help="gradient checkpointing: less memory, slower")
    return parser.parse_args()


HYPERPARAMETERS = (
    "model", "epochs", "lr", "max_grad_norm", "rank", "alpha", "dropout", "batch_size", "grad_accum", "seed", "checkpointing",
)


def collate(rows: list[dict]) -> dict[str, torch.Tensor]:
    """Pad a batch on the right to its longest example."""
    length = max(len(r["input_ids"]) for r in rows)

    def pad(key: str, value: int) -> torch.Tensor:
        return torch.tensor([r[key] + [value] * (length - len(r[key])) for r in rows])

    # The pad id is masked out, so its value does not matter.
    mask = [[1] * len(r["input_ids"]) + [0] * (length - len(r["input_ids"])) for r in rows]
    return {"input_ids": pad("input_ids", 0), "labels": pad("labels", IGNORE_INDEX), "attention_mask": torch.tensor(mask)}


class Progress(TrainerCallback):
    """Progress bar up to the step where this call stops, with the loss beside it."""

    def __init__(self, stop_step: int) -> None:
        self.stop_step = stop_step
        self.warm_step = stop_step // 10  # the first steps also compile kernels
        self.bar = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.bar = tqdm(total=self.stop_step, initial=state.global_step, desc="training", unit="step", dynamic_ncols=True)

    def on_step_end(self, args, state, control, **kwargs):
        self.bar.update(state.global_step - self.bar.n)
        if state.global_step == self.warm_step:
            self.warm_time = time.time()
        if state.global_step >= self.stop_step:
            control.should_training_stop = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.bar.set_postfix(epoch=f"{state.epoch:.2f}", loss=f"{float(logs['loss']):.4f}", lr=f"{float(logs['learning_rate']):.1e}")

    def on_epoch_end(self, args, state, control, **kwargs):
        if args.eval_strategy != "no":
            self.bar.write("end of epoch: computing the dev loss, then saving")

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        self.bar.write(f"epoch {state.epoch:.0f}: dev loss {metrics['eval_loss']:.4f}")

    def on_train_end(self, args, state, control, **kwargs):
        self.bar.close()


class Diverged(Exception):
    """Training went unstable, so its weights are not worth saving."""


class StopIfDiverged(TrainerCallback):
    """Raise Diverged on a NaN or infinite value, or when the loss climbs far above its lowest.

    One update with a NaN gradient turns every weight into NaN, and the run
    cannot recover.
    """

    FACTOR = 5  # two logged losses in a row this many times the lowest one

    def __init__(self) -> None:
        self.lowest = math.inf
        self.high = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        # The Trainer hides a NaN loss from the log, but not a NaN gradient.
        for key in ("loss", "grad_norm", "eval_loss"):
            if key in logs and not math.isfinite(logs[key]):
                raise Diverged(f"{key} is {logs[key]} at step {state.global_step}")
        if "loss" in logs:
            loss = float(logs["loss"])
            self.high = self.high + 1 if loss > self.FACTOR * self.lowest else 0
            self.lowest = min(self.lowest, loss)
            if self.high == 2:
                raise Diverged(f"loss {loss:.4f} at step {state.global_step}, after a lowest of {self.lowest:.4f}")


class Record(TrainerCallback):
    """After each epoch: link epoch-<e> to its checkpoint and update sft.json."""

    def __init__(self, folder, info: dict) -> None:
        self.folder, self.info = folder, info
        self.start = time.time()

    def on_save(self, args, state, control, **kwargs):
        epoch = round(state.epoch)
        link = self.folder / f"epoch-{epoch}"
        link.unlink(missing_ok=True)
        link.symlink_to(f"checkpoint-{state.global_step}")
        dev_loss = next((h["eval_loss"] for h in reversed(state.log_history) if "eval_loss" in h), None)
        train = [h["loss"] for h in state.log_history if "loss" in h and epoch - 1 < h["epoch"] <= epoch]
        self.info["history"].append({
            "epoch": epoch,
            "step": state.global_step,
            "train_loss": sum(train) / len(train) if train else None,
            "dev_loss": dev_loss,
            "seconds": round(time.time() - self.start),
        })
        self.start = time.time()
        write_json(self.folder / RUN_FILE, self.info)


def write_json(path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_model(args: argparse.Namespace):
    """The frozen AWQ model, with trainable LoRA matrices beside its attention layers."""
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float16,
        device_map={"": 0},
        # The default kernel is for inference only and has no gradients.
        quantization_config=AwqConfig(backend="auto_trainable"),
    )
    model.config.use_cache = False
    if args.checkpointing:
        model.enable_input_require_grads()  # the frozen embeddings would cut the gradient
    lora = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=LORA_LAYERS, task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()  # half-precision weights cannot absorb small updates
    return model


def main() -> int:
    args = parse_args()
    folder = CHECKPOINTS_DIR / args.name
    run_file = folder / RUN_FILE
    if args.resume:
        if args.max_steps:
            print("error: --max-steps is a speed test; it cannot --resume", file=sys.stderr)
            return 2
        if not run_file.is_file():
            print(f"error: {run_file} not found; nothing to resume", file=sys.stderr)
            return 2
        info = json.loads(run_file.read_text(encoding="utf-8"))
        for key in HYPERPARAMETERS:
            setattr(args, key, info[key])
        done = max((h["epoch"] for h in info["history"]), default=0)
        if not done:
            print(f"error: {args.name} has no finished epoch; start it again without --resume", file=sys.stderr)
            return 2
        if args.until_epoch <= done:
            print(f"error: epoch {done} is already done; use --until-epoch {done + 1} or more", file=sys.stderr)
            return 2
    elif not args.max_steps and run_file.is_file() and json.loads(run_file.read_text(encoding="utf-8"))["history"]:
        print(f"error: {folder} has finished epochs; add --resume to continue it, or choose another --name", file=sys.stderr)
        return 2
    if args.max_steps and args.max_steps < 10:
        print("error: --max-steps must be at least 10 to measure the speed", file=sys.stderr)
        return 2
    if args.until_epoch > args.epochs:
        print(f"error: --until-epoch {args.until_epoch} is beyond --epochs {args.epochs}", file=sys.stderr)
        return 2

    train, dev = load_split("train"), load_split("dev")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_rows = [training_example(tokenizer, r.text, r.aspects) for r in train]
    dev_rows = [training_example(tokenizer, r.text, r.aspects) for r in dev]
    steps_per_epoch = math.ceil(len(train_rows) / args.batch_size / args.grad_accum)
    stop_step = args.max_steps or args.until_epoch * steps_per_epoch
    tokens = sum(len(r["input_ids"]) for r in train_rows)
    print(f"{len(train)} train reviews, {tokens:,} tokens and {steps_per_epoch} steps per epoch", file=sys.stderr)

    if not args.resume:
        info = {key: getattr(args, key) for key in HYPERPARAMETERS}
        info |= {"lora_layers": LORA_LAYERS, "train_size": len(train), "git": git_state(), "history": []}

    set_seed(args.seed)  # Trainer seeds too late for the LoRA initialization
    model = load_model(args)
    model.print_trainable_parameters()
    every_epoch = "no" if args.max_steps else "epoch"
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(CHECKPOINTS_DIR if args.max_steps else folder),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            gradient_checkpointing=args.checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            learning_rate=args.lr,
            max_grad_norm=args.max_grad_norm,
            lr_scheduler_type="linear",
            warmup_steps=0.03,  # share of all steps
            bf16=True,
            logging_steps=10,
            save_strategy=every_epoch,
            eval_strategy=every_epoch,
            prediction_loss_only=True,
            train_sampling_strategy="group_by_length",
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=train_rows,
        eval_dataset=dev_rows,
        data_collator=collate,
    )
    trainer.remove_callback(ProgressCallback)
    trainer.remove_callback(PrinterCallback)
    progress = Progress(stop_step)
    trainer.add_callback(progress)
    trainer.add_callback(StopIfDiverged())
    if not args.max_steps:
        folder.mkdir(parents=True, exist_ok=True)
        write_json(run_file, info)
        trainer.add_callback(Record(folder, info))

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    try:
        trainer.train(resume_from_checkpoint=args.resume or None)
    except Diverged as error:
        progress.bar.close()
        print(f"error: training diverged: {error}. This epoch was not saved; try a lower --lr.", file=sys.stderr)
        return 1
    end = time.time()
    print(f"peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", file=sys.stderr)
    if args.max_steps:
        per_step = (end - progress.warm_time) / (args.max_steps - progress.warm_step)
        print(f"{per_step:.2f} s per step, about {per_step * steps_per_epoch / 60:.0f} minutes per epoch", file=sys.stderr)
    else:
        last = f"checkpoints/llm-sft/{args.name}/epoch-{args.until_epoch}"
        print(
            f"done in {(end - start) / 60:.0f} minutes. To score it on dev:\n"
            f"  scripts/serve_llm.sh {args.model} {last}\n"
            f"  uv run python scripts/run.py --method llm-sft --set run={args.name} --set epoch={args.until_epoch}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
