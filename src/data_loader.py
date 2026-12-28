import json
import logging
from pathlib import Path

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset

# Configure logging for reproducibility and debugging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class NCBIDiseaseDataLoader:
    """
    Handles loading, parsing, and validating the NCBI Disease dataset.
    """
    def __init__(self):
        self.dataset_name = "ncbi/ncbi_disease"
        # The NCBI dataset maps integers to BIO tags
        self.id2label = {0: "O", 1: "B-Disease", 2: "I-Disease"}
        self.label2id = {v: k for k, v in self.id2label.items()}
        self.dataset: DatasetDict = None

    def load_data(self) -> DatasetDict:
        """Loads the dataset and ensures splits are present."""
        logger.info(f"Downloading/Loading dataset: {self.dataset_name}")

        # Use a specific revision to load the dataset, as the latest version might have issues
        # with loading scripts
        self.dataset = load_dataset(self.dataset_name, revision='refs/convert/parquet')

        # Verify expected splits
        expected_splits = ["train", "validation", "test"]
        for split in expected_splits:
            if split not in self.dataset:
                raise ValueError(f"Missing required split: {split}")

        logger.info(f"Successfully loaded splits: {list(self.dataset.keys())}")
        return self.dataset

    def validate_bio_sequence(self, split: str = "train") -> bool:
        """
        Iterates through a split to validate that no label corruption exists.
        Checks:
        1. Length match: len(tokens) == len(ner_tags)
        2. BIO constraints: 'I' must follow 'B' or 'I'.
        """
        logger.info(f"Validating BIO integrity for split: {split}...")
        data = self.dataset[split]

        for idx, row in enumerate(data):
            tokens = row['tokens']
            tags = row['ner_tags']

            # Constraint 1: Length match
            if len(tokens) != len(tags):
                logger.error(
                    f"Length mismatch at index {idx}: {len(tokens)} tokens vs {len(tags)} tags."
                )
                return False

            # Constraint 2: BIO transitions
            for i, tag_id in enumerate(tags):
                current_tag = self.id2label[tag_id]
                if current_tag.startswith("I-"):
                    if i == 0:
                        logger.error(
                            f"Corruption at index {idx}: Sentence starts with {current_tag}."
                        )
                        return False
                    prev_tag = self.id2label[tags[i-1]]
                    if prev_tag[2:] != current_tag[2:]:
                        logger.error(
                            f"Corruption at index {idx}: {current_tag} follows {prev_tag}."
                        )
                        return False

        logger.info(f"Validation passed for {split}. No corruption detected.")
        return True

    def print_sample(self, split: str = "train", index: int = 0):
        """Prints a human-readable aligned sample from the dataset."""
        if self.dataset is None:
            self.load_data()

        sample = self.dataset[split][index]
        tokens = sample['tokens']
        tags = [self.id2label[tag_id] for tag_id in sample['ner_tags']]

        print(f"\n--- Sample from {split} dataset (Index {index}) ---")
        print(f"{'Token':<20} | {'BIO Label'}")
        print("-" * 35)
        for token, tag in zip(tokens, tags):
            print(f"{token:<20} | {tag}")
        print("-" * 35)


class BC5CDRDataLoader(NCBIDiseaseDataLoader):
    """
    The BC5CDR data in data/raw: sentences from PubMed with the medicines (and other
    chemicals) and the diseases marked.
    """
    FILES = {
        "train": "BC5CDR Train Data.json",
        "validation": "BC5CDR valid.json",
        "test": "BC5CDR Test.json",
    }

    # The part of the validation data that stays validation data with more_training_data
    KEPT_FOR_VALIDATION = 0.2

    def __init__(
        self,
        folder: str = str(Path(__file__).resolve().parents[1] / "data" / "raw"),
        more_training_data: bool = False,
    ):
        """
        The validation file is as large as the training file. With more_training_data, the
        first 80% of it is used for training too. The test data never is.
        """
        self.folder = Path(folder)
        self.more_training_data = more_training_data
        self.label2id = json.loads((self.folder / "BC5CDR label.json").read_text(encoding="utf-8"))
        self.id2label = {number: label for label, number in self.label2id.items()}
        self.dataset: DatasetDict = None

    def load_data(self) -> DatasetDict:
        """Reads the three files. Each line of a file is one sentence."""
        splits = {}
        for split, name in self.FILES.items():
            with open(self.folder / name, encoding="utf-8") as file:
                rows = [json.loads(line) for line in file]
            splits[split] = Dataset.from_dict({
                "tokens": [row["tokens"] for row in rows],
                "ner_tags": [row["tags"] for row in rows],
            })
        if self.more_training_data:
            # Cut in one place, not at random: the sentences of one paper follow each other
            rows = splits["validation"]
            cut = int(len(rows) * (1 - self.KEPT_FOR_VALIDATION))
            splits["train"] = concatenate_datasets([splits["train"], rows.select(range(cut))])
            splits["validation"] = rows.select(range(cut, len(rows)))
        self.dataset = DatasetDict(splits)
        return self.dataset


LOADERS = {"ncbi_disease": NCBIDiseaseDataLoader, "bc5cdr": BC5CDRDataLoader}


def create_data_loader(config: dict) -> NCBIDiseaseDataLoader:
    """The loader for the dataset that a config file names. Without a name: NCBI Disease."""
    options = {"more_training_data": True} if config.get("more_training_data") else {}
    return LOADERS[config.get("dataset", "ncbi_disease")](**options)


# --- Execution Example ---
if __name__ == "__main__":
    loader = NCBIDiseaseDataLoader()

    # 1. Load data
    dataset = loader.load_data()

    # 2. Print splits shapes
    for split in dataset.keys():
        print(f"Split '{split}' contains {len(dataset[split])} sentences.")

    # 3. Validate integrity
    loader.validate_bio_sequence("train")

    # 4. Print sample
    loader.print_sample("train", index=0)
