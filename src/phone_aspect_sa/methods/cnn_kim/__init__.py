"""CNN for sentence classification (Kim, 2014), the neural supervised baseline (M4).

- model.py: the KimCNN method: tokens, vocabulary, training loop with early
  stopping, probabilities out. It imports PyTorch only inside its methods, so
  the package imports without the `cnn` extra.
- network.py: the PyTorch network and its weighted loss.

The import below is what registers the method with the runner.
"""

from .model import KimCNN

__all__ = ["KimCNN"]
