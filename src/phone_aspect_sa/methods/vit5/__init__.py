"""ViT5 fine-tuned to write the labels of a review as text, with three forms of input (RQ6).

Training needs a GPU, so it is a separate script, scripts/vit5_train.py; the
method here only labels reviews with a trained model.

Modules:
    method: the ViT5 method, registered as "vit5".
    prompts: the three inputs, the answer format and its parser, shared by
        training and prediction.
"""

from .method import ViT5

__all__ = ["ViT5"]
