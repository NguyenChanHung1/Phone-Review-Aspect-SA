# Dataset: UIT-ViSFD

UIT-ViSFD contains 11,122 Vietnamese smartphone reviews from a large Vietnamese e-commerce site, each labelled with aspect and polarity pairs.

- Source: https://github.com/LuongPhan/UIT-ViSFD
- License: free for research use. Commercial use requires contacting the authors.

`data/raw/` is not tracked by git. Download the dataset with:

```
uv run python scripts/download_data.py
```

The script downloads `UIT-ViSFD.zip` from the authors' repository, extracts `Train.csv`, `Dev.csv` and `Test.csv` into `data/raw/`, and checks them against `data/manifest.json`. Do not edit these files: all preprocessing happens in code.

## Manifest

`data/manifest.json` is tracked by git and describes the expected dataset files. For each split it records the SHA-256 checksum, size, row count, columns, number of aspect and polarity pairs, polarity distribution, number of reviews per aspect and star-rating distribution.

```
uv run python scripts/build_manifest.py --check   # does data/raw/ match the manifest?
uv run python scripts/build_manifest.py           # rewrite the manifest from data/raw/
```

Rewrite the manifest only when the dataset itself is meant to change. `tests/test_data_manifest.py` checks that the manifest still describes the official split:

| Split | Reviews | Aspect and polarity pairs | Reviews with a `GENERAL` label |
| --- | --- | --- | --- |
| train | 7,786 | 23,872 | 4,866 |
| dev | 1,112 | 3,316 | 689 |
| test | 2,224 | 6,722 | 1,381 |

## Columns

| Column | Content |
| --- | --- |
| `index` | Position of the review in the file |
| `comment` | Review text, the only input of every method |
| `n_star` | Star rating from 1 to 5; used only by the star-rating baseline |
| `date_time` | When the review was posted |
| `label` | List of aspect and polarity pairs |

An example `label` value:

```
{SCREEN#Positive};{FEATURES#Positive};{PERFORMANCE#Positive};{GENERAL#Positive};
```

Each pair has the form `{ASPECT#Polarity}`. The `{OTHERS}` label has no polarity: it marks text that evaluates no aspect, and it can appear together with other pairs.

## Citation

L. L. Phan et al. "SA2SL: From Aspect-Based Sentiment Analysis to Social Listening System for Business Intelligence." KSEM 2021, pp. 647–658. https://doi.org/10.1007/978-3-030-82147-0_53
