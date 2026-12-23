import pytest

from phone_aspect_sa.methods.star_rule import StarRule, star_polarity
from phone_aspect_sa.runner import run


@pytest.mark.parametrize(
    "n_star, polarity", [(1, "negative"), (2, "negative"), (3, "neutral"), (4, "positive"), (5, "positive")]
)
def test_star_polarity(n_star, polarity):
    assert star_polarity(n_star) == polarity


def test_runs_by_name_and_gets_the_star(tiny_data, tmp_path):
    # Gold: 5 stars positive, 3 stars neutral, 2 stars negative; one has no GENERAL.
    result = run("star-rule", outputs_dir=tmp_path / "outputs", results_dir=tmp_path / "results")
    assert result["uses_star"] is True
    assert result["scores"]["polarity"]["n"] == 3
    assert result["scores"]["headline"]["polarity_accuracy"] == 1.0
    assert result["scores"]["aspect_detection"] is None


def test_config_has_only_the_seed():
    assert StarRule().get_config() == {"seed": 0}
