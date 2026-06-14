from pathlib import Path

import kagglehub
import pandas as pd
from dotenv import load_dotenv
from kagglehub import KaggleDatasetAdapter

load_dotenv()
pd.set_option("display.max_columns", None)


def load_dataset(
    kaggle_repo: str,
    file_path: str,
    local_name: str | None = None,
    pandas_kwargs=None,
) -> pd.DataFrame:
    if not local_name:
        local_name = file_path

    data_dir = Path("../data")
    local_file = data_dir / f"{local_name}.csv"

    if local_file.exists():
        return pd.read_csv(local_file, **(pandas_kwargs or {}))

    data_dir.mkdir(parents=True, exist_ok=True)

    # download using kagglehub
    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        kaggle_repo,
        file_path,
        pandas_kwargs=pandas_kwargs,
    )
    df.name = local_name

    # save locally for future use
    df.to_csv(local_file, index=False)

    return df
