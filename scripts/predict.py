"""Find the diseases in a text.

python scripts/predict.py "Patient with colorectal cancer"
python scripts/predict.py < abstract.txt
"""

import argparse
import sys

from src import BioNERPipeline
from src.inference import DEFAULT_MODEL


def main():
    parser = argparse.ArgumentParser(description="Find the diseases in a text")
    parser.add_argument("text", nargs="?", help="The text. Leave it out to read standard input")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Folder of the trained model")
    args = parser.parse_args()

    try:
        pipeline = BioNERPipeline(args.model)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    print(pipeline.predict(args.text if args.text is not None else sys.stdin.read()))


if __name__ == "__main__":
    main()
