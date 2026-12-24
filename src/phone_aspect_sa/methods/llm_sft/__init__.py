"""LLM fine-tuning: a chat model with a LoRA adapter trained on the train split.

Training needs a GPU and its own environment, so it is a separate script,
scripts/sft_train.py; the method here only labels reviews with a trained
adapter served by scripts/serve_llm.sh.

Modules:
    method: the LLMFineTuned method, registered as "llm-sft".
    prompts: the prompt, shared by training and prediction.
"""

from .method import LLMFineTuned

__all__ = ["LLMFineTuned"]
