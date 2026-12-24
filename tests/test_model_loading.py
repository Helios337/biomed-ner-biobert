"""The pretrained weights load for training, and only a trained model is used for prediction."""

import pytest

from src.inference import BioNERPipeline
from src.model_factory import BioNERModelFactory


def test_pretrained_weights_load_for_training():
    model = BioNERModelFactory().create_model()
    assert model.classifier.out_features == 3
    assert model.config.id2label[1] == "B-Disease"


def test_untrained_model_is_refused(tmp_path, monkeypatch):
    """BioBERT on its own has no trained classifier, so its answers would be random."""
    with pytest.raises(ValueError, match="never trained"):
        BioNERPipeline("dmis-lab/biobert-base-cased-v1.1")

    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="scripts/train.py"):
        BioNERPipeline()
