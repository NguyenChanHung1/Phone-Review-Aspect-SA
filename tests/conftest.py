import pytest

from phone_aspect_sa.data import DATA_DIR_ENV

TINY_ROWS = [
    ("pin trâu, máy đẹp", 5, "{BATTERY#Positive};{DESIGN#Positive};{GENERAL#Positive};"),
    ("camera mờ, giá cao", 2, "{CAMERA#Negative};{PRICE#Negative};"),
    ("tạm ổn", 3, "{GENERAL#Neutral};{OTHERS};"),
    ("shop giao nhanh nhưng máy lag", 2, "{SER&ACC#Positive};{PERFORMANCE#Negative};{GENERAL#Negative};"),
]


@pytest.fixture
def tiny_data(tmp_path, monkeypatch):
    """A tiny copy of the dataset, 4 reviews per split, used by load_split."""
    directory = tmp_path / "raw"
    directory.mkdir()
    for name in ("Train.csv", "Dev.csv", "Test.csv"):
        lines = ["index,comment,n_star,date_time,label"]
        lines += [f'{i},"{text}",{star},2021-01-01,"{label}"' for i, (text, star, label) in enumerate(TINY_ROWS)]
        (directory / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setenv(DATA_DIR_ENV, str(directory))
    return directory
