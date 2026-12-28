"""Train, score and predict with the real scripts and data, on a tiny model."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from transformers import BertConfig, BertModel

from src import BioNERPipeline, BioTokenizer, NCBIDiseaseDataLoader

ROOT = Path(__file__).resolve().parents[1]
LABELS = {0: "O", 1: "B-Disease", 2: "I-Disease"}


def run_script(name, *args, **options):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, timeout=600, **options,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A one-layer BERT with BioBERT's vocabulary, trained by scripts/train.py."""
    folder = tmp_path_factory.mktemp("tiny")
    tokenizer = BioTokenizer().tokenizer
    config = BertConfig(
        vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=64,
    )
    BertModel(config).save_pretrained(folder / "start")
    tokenizer.save_pretrained(folder / "start")

    settings = yaml.safe_load((ROOT / "configs/base_config.yaml").read_text())
    settings["model"] = {"checkpoint": str(folder / "start"), "output_dir": str(folder / "best")}
    settings["training"]["batch_size"] = 64
    (folder / "config.yaml").write_text(yaml.safe_dump(settings))
    run_script("train.py", "--config", folder / "config.yaml", "--epochs", 1)
    return folder


def test_trained_model_knows_its_words(trained):
    """The vocabulary has to be saved with the weights, or every word is unknown."""
    tokenizer = BioNERPipeline(str(trained / "best")).tokenizer
    assert tokenizer.tokenize("colorectal cancer") == ["color", "##ec", "##tal", "cancer"]


def test_predict_script(trained):
    text = "Patient with colorectal cancer"
    for answer in (
        run_script("predict.py", text, "--model", trained / "best"),
        run_script("predict.py", "--model", trained / "best", input=text),
    ):
        assert json.loads(answer)["text"] == text


def test_evaluate_script(trained):
    run_script("evaluate.py", "--config", trained / "config.yaml", "--output", trained / "results")
    results = json.loads((trained / "results" / "results.json").read_text())
    assert 0.2 < results["baseline"]["entity_f1"] < 1
    assert 0 <= results["biobert"]["entity_f1"] < 1
    assert (trained / "results" / "biobert_confusion.png").stat().st_size > 1000


def test_full_training_keeps_the_best_and_can_continue(trained, tmp_path):
    """What the Colab notebook runs, with two tiny models."""
    settings = yaml.safe_load((ROOT / "configs/side_effects_full.yaml").read_text())
    settings["candidates"] = [
        {"name": name, "checkpoint": str(trained / "start"), "lowercase": True,
         "learning_rate": rate}
        for name, rate in (("slow", 1e-9), ("fast", 5e-3))
    ]
    settings["training"].update(epochs=1, batch_size=64)
    settings["model"]["output_dir"] = str(tmp_path / "chosen")
    (tmp_path / "full.yaml").write_text(yaml.safe_dump(settings))
    arguments = ["train_full.py", "--config", tmp_path / "full.yaml", "--keep", tmp_path / "drive"]

    first = run_script(*arguments, "--work", tmp_path / "one")
    assert "Training slow (1 of 2)" in first and "Training fast (2 of 2)" in first
    chosen = json.loads((tmp_path / "chosen" / "training.json").read_text())
    assert chosen == json.loads((tmp_path / "one" / "fast" / "training.json").read_text())
    assert BioNERPipeline(str(tmp_path / "chosen")).id2label[1] == "B-Chemical"

    # After an interruption the work folder is gone, but the kept models are not
    second = run_script(*arguments, "--work", tmp_path / "two")
    assert "Training" not in second and second.count("was trained before") == 2


def test_dataset_is_complete():
    loader = NCBIDiseaseDataLoader()
    assert {name: len(rows) for name, rows in loader.load_data().items()} == {
        "train": 5433, "validation": 924, "test": 941,
    }
    assert all(loader.validate_bio_sequence(name) for name in ("train", "validation", "test"))


class WordSpotter(torch.nn.Module):
    """Stands in for the trained model: "cancer" starts a disease and "type" continues it."""

    def __init__(self, tokenizer):
        super().__init__()
        cancer, kind = tokenizer.convert_tokens_to_ids(["cancer", "type"])
        self.words = {cancer: 1, kind: 2}
        self.longest = 0

    def forward(self, input_ids, **_):
        self.longest = max(self.longest, input_ids.shape[1])
        logits = torch.zeros(*input_ids.shape, 3)
        logits[..., 0] = 0.5
        for word, label in self.words.items():
            logits[..., label] += (input_ids == word).float()
        return SimpleNamespace(logits=logits)


@pytest.fixture
def spotter():
    pipeline = BioNERPipeline.__new__(BioNERPipeline)
    pipeline.tokenizer = BioTokenizer().tokenizer
    pipeline.model = WordSpotter(pipeline.tokenizer)
    pipeline.device = torch.device("cpu")
    pipeline.id2label = LABELS
    return pipeline


@pytest.mark.parametrize("filler", range(0, 1400, 100))
def test_long_text_is_read_to_the_end(spotter, filler):
    """Every disease is found once, wherever it falls between two windows."""
    text = "Neurofibromatosis " * (filler // 4) + "cancer type " + "seen again " * 300 + "cancer."
    found = spotter.predict_structured(text)["entities"]
    assert [entity["text"] for entity in found] == ["cancer type", "cancer"]
    assert all(text[e["start_char"]:e["end_char"]] == e["text"] for e in found)
    assert spotter.model.longest <= 512


def test_words_keep_their_places(spotter):
    """A sentence that is already split gets one tag per word, even for a word without tokens."""
    sentences = [["No", "cancer", "type", "\u200b", "."], ["cancer"], ["Fine"] * 700 + ["cancer"]]
    tags = spotter.tag_words(sentences)
    assert tags[0] == ["O", "B-Disease", "I-Disease", "O", "O"]
    assert tags[1] == ["B-Disease"]
    assert tags[2] == ["O"] * 700 + ["B-Disease"]


def test_empty_text(spotter):
    assert json.loads(spotter.predict("  "))["entities"] == []
