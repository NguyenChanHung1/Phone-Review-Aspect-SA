"""Checks that every method in phone_aspect_sa.methods follows the BaseMethod contract.

A new method is picked up automatically. By default it is also run end to end
on a 4-review copy of the dataset with its default hyperparameters. To change
that, set a class attribute on the method:

    smoke_config = {"epochs": 1}   # small hyperparameters for the quick run
    smoke_config = None            # skip the run, e.g. the method needs a GPU
"""

import json

import pytest

from phone_aspect_sa.base import BaseMethod, available_methods, get_method
from phone_aspect_sa.labels import ASPECTS, POLARITIES
from phone_aspect_sa.predictions import read_jsonl
from phone_aspect_sa.runner import load_methods, run

load_methods()
METHODS = [n for n in available_methods() if get_method(n).__module__.startswith("phone_aspect_sa.methods.")]


def test_methods_found():
    assert "majority" in METHODS


@pytest.mark.parametrize("name", METHODS)
def test_class_attributes(name):
    cls = get_method(name)
    assert issubclass(cls, BaseMethod)
    assert isinstance(cls.uses_star, bool)
    assert cls.polarity_source, f"{name}: set polarity_source to say how the review polarity is produced"


@pytest.mark.parametrize("name", METHODS)
def test_config(name):
    cls = get_method(name)
    method = cls()  # every hyperparameter needs a default, so --method alone works
    config = method.get_config()
    assert config["seed"] == 0
    json.dumps(config)  # plain JSON values, so results files and run ids are exact
    assert cls(**config).get_config() == config  # rebuilt from its config, as in scikit-learn
    repr(method)


@pytest.mark.parametrize("name", METHODS)
def test_smoke_run(name, tiny_data, tmp_path):
    smoke_config = getattr(get_method(name), "smoke_config", {})
    if smoke_config is None:
        pytest.skip(f"{name} sets smoke_config = None")

    result = run(name, config=smoke_config, outputs_dir=tmp_path / "outputs", results_dir=tmp_path / "results")
    preds = read_jsonl(result["predictions_file"])
    assert len(preds) == 4
    assert all(p.polarity in POLARITIES for p in preds)
    assert all(p.aspects is None or set(p.aspects) <= set(ASPECTS) for p in preds)
    assert (tmp_path / "results" / name / result["run_id"] / "dev.json").is_file()
    assert isinstance(result["method_info"], dict)
    json.dumps(result["method_info"])  # plain JSON values
