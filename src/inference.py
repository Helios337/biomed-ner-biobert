"""Production-ready inference pipeline for Biomedical Named Entity Recognition."""

import json
import logging
import os
from collections import defaultdict
from typing import Any, Optional, Union

import torch
from transformers import BertForTokenClassification, BertTokenizerFast

from src.model_factory import best_device, weights_revision

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "./models/best_biobert"
HOW_TO_TRAIN = "Train a model first: python scripts/train.py"
# BERT reads at most 512 tokens at once. A longer text is read in windows that overlap.
WINDOW_TOKENS = 512
OVERLAP_TOKENS = 128
BATCH_SIZE = 16


class BioNERPipeline:
    """
    Production-ready inference pipeline for Biomedical Named Entity Recognition.

    Handles raw text ingestion, subword merging, offset reconstruction,
    and JSON-structured output for downstream integration.

    Usage::

        pipeline = BioNERPipeline(model_path="./models/best_biobert")
        result = pipeline.predict("Patient presented with colorectal cancer.")
        print(result)
    """

    def __init__(self, model_path: str = DEFAULT_MODEL):
        logger.info("Loading NER Pipeline from: %s", model_path)
        if model_path == DEFAULT_MODEL and not os.path.isdir(model_path):
            raise FileNotFoundError(f"There is no model in {model_path} yet. {HOW_TO_TRAIN}")
        self.device = best_device()
        self.tokenizer = BertTokenizerFast.from_pretrained(model_path)
        if self.tokenizer.convert_tokens_to_ids("the") == self.tokenizer.unk_token_id:
            raise ValueError(f"The model in {model_path} has no vocabulary. {HOW_TO_TRAIN}")
        self.model, loading = BertForTokenClassification.from_pretrained(
            model_path, revision=weights_revision(model_path), output_loading_info=True
        )
        if loading["missing_keys"]:
            raise ValueError(f"{model_path} was never trained to find diseases. {HOW_TO_TRAIN}")
        self.model.to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label

    def predict(self, text: str) -> str:
        """
        Predict disease entities in a raw text string.

        Args:
            text: Raw biomedical text (e.g., PubMed abstract).

        Returns:
            JSON string with ``text`` and ``entities`` list. Each entity has
            ``entity_type``, ``start_char``, ``end_char``, and ``text`` fields.
        """
        if not text or not text.strip():
            return json.dumps({"text": text, "entities": []})

        return json.dumps(self._predict_structured(text), indent=4)

    def predict_structured(self, text: str) -> dict[str, Any]:
        """
        Predict disease entities and return a Python dict instead of JSON.

        Args:
            text: Raw biomedical text.

        Returns:
            Dictionary with keys ``text`` and ``entities``.
        """
        return self._predict_structured(text)

    def find_entities(self, texts: list[str]) -> list[list[dict[str, Any]]]:
        """The entities of several texts, which is faster than one text at a time."""
        found = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            for text, words in zip(batch, self._label_words(batch)):
                found.append(self._entities_of(text, words))
        return found

    def tag_words(self, sentences: list[list[str]]) -> list[list[str]]:
        """Return the BIO tag of every word, for sentences that are already split into words."""
        tags = []
        for start in range(0, len(sentences), BATCH_SIZE):
            batch = sentences[start:start + BATCH_SIZE]
            for words, labels in zip(batch, self._label_words(batch)):
                tags.append([labels[i][0] if i in labels else "O" for i in range(len(words))])
        return tags

    def _predict_structured(self, text: str) -> dict[str, Any]:
        """Internal method: predict and return structured dict."""
        return {"text": text, "entities": self._entities_of(text, self._label_words([text])[0])}

    def _entities_of(
        self, text: str, words: dict[int, tuple[str, int, int]]
    ) -> list[dict[str, Any]]:
        word_to_label = {i: label for i, (label, _, _) in words.items()}
        word_to_offsets = {i: [start, end] for i, (_, start, end) in words.items()}
        return self._extract_entities(text, word_to_label, word_to_offsets)

    def _label_words(
        self, texts: Union[list[str], list[list[str]]]
    ) -> list[dict[int, tuple[str, int, int]]]:
        """For every text: word number -> (tag, first character, last character)."""
        windows = self.tokenizer(
            texts,
            is_split_into_words=not isinstance(texts[0], str),
            truncation=True,
            max_length=WINDOW_TOKENS,
            stride=OVERLAP_TOKENS,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        text_of_window = windows.pop("overflow_to_sample_mapping").tolist()
        offsets = windows.pop("offset_mapping").tolist()

        predictions: list[list[int]] = []
        with torch.no_grad():
            for i in range(0, len(offsets), BATCH_SIZE):
                batch = {k: v[i:i + BATCH_SIZE].to(self.device) for k, v in windows.items()}
                predictions.extend(self.model(**batch).logits.argmax(dim=-1).tolist())

        # A word that is in two windows counts where it has more text around it.
        context: list[dict[int, int]] = [{} for _ in texts]
        words: list[dict[int, tuple[str, int, int]]] = [{} for _ in texts]
        for window, text in enumerate(text_of_window):
            positions = defaultdict(list)
            for position, word in enumerate(windows.word_ids(window)):
                if word is not None:  # Special tokens and padding have no word
                    positions[word].append(position)
            last = max((p[-1] for p in positions.values()), default=0)
            for word, (first, *rest) in positions.items():
                end = rest[-1] if rest else first
                around = min(first, last - end)
                if around > context[text].get(word, -1):
                    context[text][word] = around
                    # The label belongs to the first piece of the word, as in training.
                    label = self.id2label[predictions[window][first]]
                    words[text][word] = (label, offsets[window][first][0], offsets[window][end][1])
        return words

    def _extract_entities(
        self,
        text: str,
        word_to_label: dict[int, str],
        word_to_offsets: dict[int, list[int]],
    ) -> list[dict[str, Any]]:
        """Parse word-level BIO tags and offsets into exact string matches."""
        entities: list[dict[str, Any]] = []
        current_entity: Optional[dict[str, Any]] = None

        for word_idx in sorted(word_to_label.keys()):
            tag = word_to_label[word_idx]
            start_char, end_char = word_to_offsets[word_idx]

            entity_type = tag[2:]
            continues = current_entity and current_entity["entity_type"] == entity_type

            # A name that starts with an I tag counts too, as it does in the F1 score
            if tag.startswith("B-") or (tag.startswith("I-") and not continues):
                if current_entity:
                    entities.append(current_entity)
                current_entity = {
                    "entity_type": entity_type,
                    "start_char": start_char,
                    "end_char": end_char,
                    "text": text[start_char:end_char],
                }
            elif tag.startswith("I-") and current_entity:
                current_entity["end_char"] = end_char
                current_entity["text"] = text[current_entity["start_char"]:end_char]
            else:
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None

        if current_entity:
            entities.append(current_entity)

        return entities
