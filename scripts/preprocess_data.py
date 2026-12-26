"""Save the training, validation and test data as JSON files, to read them or work offline.

Training does not need this step. It downloads the same data by itself.
"""

import argparse
from pathlib import Path

from src import NCBIDiseaseDataLoader


def main(output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    loader = NCBIDiseaseDataLoader()
    for name, rows in loader.load_data().items():
        path = output / f"{name}.json"
        rows.to_json(path)
        print(f"{path}: {len(rows)} sentences")
    print("Tags:", ", ".join(f"{number} = {tag}" for number, tag in loader.id2label.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save the NCBI Disease data as JSON files")
    parser.add_argument("--output", default="data/raw/ncbi_disease", help="Folder for the files")
    main(parser.parse_args().output)
