"""Download the two public StackSample tables used by the experiment."""

import argparse
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile


SOURCE = "https://www.kaggle.com/api/v1/datasets/download/stackoverflow/stacksample"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for name in ("Tags.csv", "Questions.csv"):
        target = args.out / name
        if target.is_file() and target.stat().st_size:
            print(f"Found {target}", flush=True)
            continue
        print(f"Downloading {name}...", flush=True)
        with TemporaryDirectory(dir=args.out) as temp:
            archive = Path(temp) / "download.zip"
            with urlopen(f"{SOURCE}/{name}", timeout=90) as response:
                with archive.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            if not is_zipfile(archive):
                raise ValueError(f"Kaggle did not return a ZIP for {name}. Download it from the dataset page.")
            # Keep the published CSV under the output directory's inherited permissions.
            with NamedTemporaryFile(dir=args.out, suffix=".partial", delete=False) as stream:
                csv = Path(stream.name)
            try:
                with ZipFile(archive) as zipped:
                    with zipped.open(name) as response, csv.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                csv.replace(target)
            finally:
                csv.unlink(missing_ok=True)
        print(f"Saved {target}", flush=True)


if __name__ == "__main__":
    main()
