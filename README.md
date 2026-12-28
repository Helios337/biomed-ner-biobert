# Biomedical NER with BioBERT

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-FFD21E)](https://huggingface.co/)
[![CI](https://github.com/Helios337/biomed-ner-biobert/actions/workflows/ci.yml/badge.svg)](https://github.com/Helios337/biomed-ner-biobert/actions)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

Find the diseases in biomedical texts with **BioBERT**, scored on exact matches.
The project includes a TF-IDF and logistic regression baseline to compare with, an analysis of the errors, and a prediction script that also handles long documents.

The model also drives the **[side-effect finder](#side-effect-finder)**, a web page where you type a medicine and see which health problems research papers link to it.

---

## Side-effect finder

![The page after a search for amiodarone](docs/side_effect_finder.png)

Type a medicine, and the app

1. fetches up to 60 papers about harm done by it from [PubMed](https://pubmed.ncbi.nlm.nih.gov/),
2. marks every medicine and disease in them with BioBERT,
3. lists the health problems named in the same sentence as the medicine, each with that sentence and a link to the paper.

Problems that a sentence blames on the medicine come first. The others can be anything, also the illness that the medicine treats.

> This is a study project, not medical advice.

### Train and use it in Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Helios337/biomed-ner-biobert/blob/claude/dazzling-lamport-qh24w5/notebooks/train_on_colab.ipynb)

The notebook trains at full strength on Colab's graphics card and then runs the app there.
It trains [BioLinkBERT-large](https://huggingface.co/michiyasunaga/BioLinkBERT-large) twice and BioBERT once, each with up to 20 passes over 9,492 sentences, and keeps the best.
Finished models are saved to your Google Drive.

### Or on your own computer

This trains a small version: BioBERT, with 3 passes over 5,228 sentences.
With an Nvidia card, `python scripts/train_full.py` does the full training instead.

```bash
pip install -e ".[dev]"

# Once: teach the model to find medicines and diseases
python scripts/train.py --config configs/side_effects.yaml

# Start the page, then open http://localhost:8000
python scripts/app.py
```

### How well it works

Finding the names, on the 5,865 test sentences of BC5CDR, which training never sees (strict entity-level F1):

| Model | Medicines | Diseases | Both |
|---|---|---|---|
| TF-IDF + logistic regression (baseline) | 47.1% | 32.5% | 39.9% |
| The small version, one run | 93.5% | 83.7% | 89.0% |
| BioBERT in [its paper](https://doi.org/10.1093/bioinformatics/btz682) | 93.5% | 87.2% | |

`python scripts/evaluate.py --config configs/side_effects.yaml` prints the first two rows again, or the scores of the full version after training that.

Deciding whether a sentence blames the medicine is done by simple rules about the words in between, such as "induced" or "treated with".
On four medicines that were not used to write the rules (famotidine, ibuprofen, metformin and amiodarone), 48 of 50 random sentences under "Reported as a side effect" were right, and about 3 of 30 under "Only mentioned together" were side effects that the rules missed.
An AI assistant judged these sentences, not a medical expert.

### Limits

- It only knows the name you type. Use the scientific name, such as ibuprofen for Advil.
- The number of papers shows how often a problem is written about, not how often it happens.
- A problem and a medicine in different sentences are not linked.
- Different names for one problem, such as "kidney injury" and "nephrotoxicity", are separate rows.

## Results of the disease model

Measured on the 941 test sentences of NCBI Disease, which training never sees:

| Model | Token-level F1 | Entity-level (strict) F1 | Precision | Recall |
|---|---|---|---|---|
| TF-IDF + logistic regression (baseline) | 50.7% | **28.6%** | 20.2% | 49.2% |
| BioBERT (dmis-lab/v1.1) | 90.6% | **87.5%** | 85.6% | 89.5% |

Precision and recall are entity-level too.
The BioBERT row is one training run with the settings in `configs/base_config.yaml`, which took 19 minutes on an Apple M3.
Another run can differ a little.
`python scripts/evaluate.py` prints these numbers again.

The baseline shows why exact matches matter.
It finds 69% of the disease words, but only 49% of the names with both ends in the right place, and four out of five names it marks are wrong.

## Quick Start

```bash
# Clone and install
git clone https://github.com/Helios337/biomed-ner-biobert.git
cd biomed-ner-biobert
python3 -m venv venv && source venv/bin/activate
pip install -e ".[dev]"

# Train (5 epochs on NCBI Disease, saves the best model to models/best_biobert)
python scripts/train.py --config configs/base_config.yaml

# Score the model and the baseline on the test set, with figures in results/
python scripts/evaluate.py

# Find the diseases in a text, or in a file with "< abstract.txt"
python scripts/predict.py "Patient with colorectal cancer and type 2 diabetes"
```

The last command prints:

```json
{
    "text": "Patient with colorectal cancer and type 2 diabetes",
    "entities": [
        {
            "entity_type": "Disease",
            "start_char": 13,
            "end_char": 30,
            "text": "colorectal cancer"
        },
        {
            "entity_type": "Disease",
            "start_char": 35,
            "end_char": 50,
            "text": "type 2 diabetes"
        }
    ]
}
```

The trained model is not part of the repository, so train it first.
Without a trained model, `predict.py` says so and stops.

## Project Structure

```
biomed-ner-biobert/
├── src/                         # Core library
│   ├── __init__.py              # Public API exports
│   ├── data_loader.py           # NCBI Disease and BC5CDR loaders + BIO validation
│   ├── dataset.py               # PyTorch Dataset wrapper
│   ├── tokenizer_utils.py       # BioBERT tokenizer + label alignment
│   ├── model_factory.py         # Model creation with config
│   ├── trainer.py               # Training loop with early stopping
│   ├── evaluator.py             # Token-level + entity-level metrics + viz
│   ├── inference.py             # Prediction, also for texts over 512 tokens
│   ├── error_analysis.py        # Structured error categorization
│   ├── pubmed.py                # Fetches papers about a medicine
│   ├── side_effects.py          # Links health problems to a medicine
│   └── baseline_model.py        # TF-IDF + Logistic Regression baseline
├── notebooks/
│   └── train_on_colab.ipynb     # Full training and the app, in Google Colab
├── web/
│   └── index.html               # Page of the side-effect finder
├── scripts/
│   ├── app.py                   # Starts the side-effect finder
│   ├── train.py                 # Training entry point
│   ├── train_full.py            # Trains several models and keeps the best
│   ├── evaluate.py              # Scores and error analysis on the test set
│   ├── predict.py               # Find the diseases in a text
│   ├── preprocess_data.py       # Save the data as JSON files (optional)
│   └── run_train.sh             # Shell wrapper for training
├── configs/
│   ├── base_config.yaml         # The disease model
│   ├── side_effects.yaml        # The medicine and disease model, small version
│   └── side_effects_full.yaml   # The same at full strength, for a graphics card
├── tests/
│   ├── test_alignment.py        # Each label stays on the first piece of its word
│   ├── test_model_loading.py    # Only a complete, trained model is used
│   ├── test_side_effects.py     # The side-effect finder, without a model or a network
│   └── test_pipeline.py         # Train, save, load and predict with a tiny model
├── .github/workflows/ci.yml     # CI pipeline
├── Dockerfile                   # Container build
├── pyproject.toml               # Project metadata & build config
├── Makefile                     # Common commands
└── requirements.txt             # Dependency tracking
```

## Architecture

```mermaid
flowchart LR
    A[Raw Text] --> B[BioBERT Tokenizer]
    B --> C[WordPiece Subwords]
    C --> D[BioBERT Encoder]
    D --> E[768-dim Contextual Embeddings]
    E --> F[Linear Classification Head]
    F --> G[BIO Logits]
    G --> H[Entity Extraction]
    H --> I[JSON Output]
```

### Label Alignment Strategy

WordPiece tokenization splits rare biomedical terms: `neurofibromatosis` becomes `ne ##uro ##fi ##bro ##mat ##osis`.
So that a long word does not count six times, only its *first* piece receives the true BIO label.
The other pieces and the special tokens (`[CLS]`, `[SEP]`) are masked with `-100`.

### Evaluation

- **Token-level**: the F1 score of the two disease tags, `B-Disease` and `I-Disease`. A name that is only partly found still counts in part.
- **Entity-level** (strict span match with `seqeval`): a name counts only if its first word, its last word and its type are all right.

### Long documents

BioBERT reads at most 512 pieces at a time.
A longer text is read in windows that overlap by 128 pieces, and each word takes its tag from the window where it has the most text around it.

## Test it

```bash
pip install -e ".[dev]"
python -m pytest tests/ -v
```

The tests train a tiny model on a few sentences, save it, load it and predict with it, so the whole path is checked in about a minute and without a graphics card.
They also check that each label stays on the first piece of its word, that long texts work, and that an untrained or incomplete model is refused.

## Error Analysis

The model above makes 181 errors on the 960 disease names of the test set:

| Category | Errors | Share | Description |
|---|---|---|---|
| Boundary errors | 75 | 41% | The name is found, but a word is missing or too many, such as "malignancy" for "clonal malignancy" |
| Spurious entities | 71 | 39% | Something is marked that is not a disease in the test data |
| Rare names missed | 23 | 13% | The name occurs fewer than five times in the training data |
| Other names missed | 12 | 7% | The name is common in the training data and was still missed |

Long sentences are not harder for this model: the entity F1 is 90.0% up to 20 words, 86.6% from 21 to 40 words and 87.4% above that.

## Future Work

- CRF layer on top of BERT to enforce valid BIO transitions
- UMLS data augmentation for rare entity robustness

## License

Apache 2.0. See [LICENSE](LICENSE).
