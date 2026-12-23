"""TF-IDF with logistic regression, the classical supervised baseline (M3).

- features.py: text normalisation and the TF-IDF representation.
- model.py: the TfidfLogReg method, with its 11 classifiers.

The import below is what registers the method with the runner.
"""

from .model import TfidfLogReg

__all__ = ["TfidfLogReg"]
