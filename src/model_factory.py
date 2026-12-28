"""Factory for BioBERT model instantiation and configuration."""

import logging
from typing import Optional

import torch
from transformers import BertConfig, BertForTokenClassification

logger = logging.getLogger(__name__)

# BioBERT's main branch only has weights in a pre-2020 file format that current PyTorch refuses
# to load. This commit, made by Hugging Face's conversion bot, holds the same weights as
# safetensors.
WEIGHTS_REVISION = {
    "dmis-lab/biobert-base-cased-v1.1": "b82f557995009efa34042d3b1f1b2b850a93241d",
}


def weights_revision(model_checkpoint: str) -> str:
    """The Hugging Face revision to load weights from. Local folders ignore it."""
    return WEIGHTS_REVISION.get(model_checkpoint, "main")


def best_device() -> torch.device:
    """An Nvidia card if there is one, then the graphics part of a Mac, then the processor."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class BioNERModelFactory:
    """
    Factory class for instantiating and configuring BioBERT for token classification.

    Usage::

        factory = BioNERModelFactory()
        model = factory.create_model()
        factory.print_architecture(model)
    """

    def __init__(
        self,
        model_checkpoint: str = "dmis-lab/biobert-base-cased-v1.1",
        id2label: Optional[dict[int, str]] = None,
    ):
        self.model_checkpoint = model_checkpoint

        # Without other labels, those of NCBI Disease
        self.id2label = id2label or {0: "O", 1: "B-Disease", 2: "I-Disease"}
        self.label2id = {v: k for k, v in self.id2label.items()}
        self.num_labels = len(self.id2label)

        self.device = best_device()

    def create_model(self) -> BertForTokenClassification:
        """
        Load pretrained BioBERT and attach a token classification head.

        Returns:
            Model ready for training or inference on the configured device.
        """
        logger.info("Initializing model from checkpoint: %s", self.model_checkpoint)
        logger.info("Targeting device: %s", self.device)

        # Not AutoConfig, because the config.json of BioBERT has no model_type for it to read.
        config = BertConfig.from_pretrained(
            self.model_checkpoint,
            num_labels=self.num_labels,
            id2label=self.id2label,
            label2id=self.label2id,
        )
        model = BertForTokenClassification.from_pretrained(
            self.model_checkpoint,
            config=config,
            revision=weights_revision(self.model_checkpoint),
        )
        model.to(self.device)
        logger.info("Model successfully loaded and moved to device.")
        return model

    def print_architecture(self, model: BertForTokenClassification) -> None:
        """Print the model architecture and verify the classification head."""
        print("\n=== BioBERT Token Classification Architecture ===")
        print(model)

        print("\n=== Classification Head Details ===")
        print(f"Input Features (d): {model.classifier.in_features}")
        print(f"Output Classes (K): {model.classifier.out_features}")

        assert (
            model.classifier.out_features == self.num_labels
        ), f"Expected {self.num_labels} outputs, got {model.classifier.out_features}."


# --- Execution Example ---
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    factory = BioNERModelFactory()
    model = factory.create_model()
    factory.print_architecture(model)
