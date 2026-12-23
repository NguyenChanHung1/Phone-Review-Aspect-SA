"""Star-rating rule (reference for RQ1).

- model.py: the star-to-polarity mapping and the StarRule method.

The import below is what registers the method with the runner.
"""

from .model import StarRule, star_polarity

__all__ = ["StarRule", "star_polarity"]
