"""Score the trained model and the baseline on the test set, which training never sees."""

import argparse
import json
import logging
from pathlib import Path

import yaml
from seqeval.metrics.sequence_labeling import get_entities

from src import (
    BaselineNER,
    BioNEREvaluator,
    BioNERPipeline,
    NERErrorAnalyzer,
    create_data_loader,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def main(config_path, output_dir):
    with open(config_path) as file:
        config = yaml.safe_load(file)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    loader = create_data_loader(config)
    data = loader.load_data()
    train, test = data["train"], data["test"]
    sentences = list(test["tokens"])
    true = [[loader.id2label[tag] for tag in tags] for tags in test["ner_tags"]]

    baseline = BaselineNER(id2label=loader.id2label)
    baseline.train(list(train["tokens"]), list(train["ner_tags"]))
    predictions = {
        "baseline": baseline.predict(sentences),
        "biobert": BioNERPipeline(config["model"]["output_dir"]).tag_words(sentences),
    }

    evaluator = BioNEREvaluator(loader.id2label)
    results = {}
    for name, predicted in predictions.items():
        print(f"\n##### {name} #####")
        scores = evaluator.compute_metrics(true, predicted)
        evaluator.plot_confusion_matrix(
            scores.pop("flat_true"), scores.pop("flat_pred"), str(output / f"{name}_confusion.png")
        )
        results[name] = {key: round(float(value), 4) for key, value in scores.items()}

    # The names of the diseases in the training set, to see which test names were rare or new.
    analyzer = NERErrorAnalyzer([
        " ".join(tokens[start:end + 1])
        for tokens, tags in zip(train["tokens"], train["ner_tags"])
        for _, start, end in get_entities([loader.id2label[tag] for tag in tags])
    ])
    analyzer.analyze_predictions(sentences, true, predictions["biobert"])
    analyzer.print_report()
    results["biobert_errors"] = analyzer.error_counts

    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved to {output}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score the model and the baseline on the test set")
    parser.add_argument("--config", default="configs/base_config.yaml", help="Path to config file")
    parser.add_argument("--output", default="results", help="Folder for the scores and figures")
    args = parser.parse_args()
    main(args.config, args.output)
