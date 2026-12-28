# scripts/train.py

import argparse
import logging

import yaml

from src import (
    BioNERModelFactory,
    BioNERTrainer,
    BioTokenizer,
    create_data_loader,
    set_reproducibility,
)
from src.dataset import create_dataloaders

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main(config_path, epochs=None):
    # 1. Load Configuration
    with open(config_path) as file:
        config = yaml.safe_load(file)
    if epochs:
        config['training']['epochs'] = epochs

    set_reproducibility(config['seed'])

    # 2. Data Loading & Tokenization
    data_loader = create_data_loader(config)
    raw_dataset = data_loader.load_data()

    tokenizer_utils = BioTokenizer(
        config['model']['checkpoint'], lowercase=config['model'].get('lowercase', True)
    )

    logger.info("Tokenizing and aligning labels...")
    tokenized_datasets = raw_dataset.map(
        tokenizer_utils.tokenize_and_align_labels,
        batched=True,
        remove_columns=raw_dataset["train"].column_names
    )

    dataloaders = create_dataloaders(
        tokenized_datasets,
        tokenizer_utils.tokenizer,
        batch_size=config['training']['batch_size']
    )

    # 3. Model Initialization
    factory = BioNERModelFactory(config['model']['checkpoint'], data_loader.id2label)
    model = factory.create_model()

    # 4. Training
    trainer = BioNERTrainer(
        model=model,
        dataloaders=dataloaders,
        id2label=factory.id2label,
        device=factory.device,
        epochs=config['training']['epochs'],
        learning_rate=float(config['training']['learning_rate']),
        weight_decay=config['training']['weight_decay'],
        warmup_ratio=config['training']['warmup_ratio'],
        max_grad_norm=config['training']['max_grad_norm'],
        patience=config['training']['patience'],
        output_dir=config['model']['output_dir'],
        mixed_precision=config['training'].get('mixed_precision', False)
    )

    # Prediction needs the vocabulary next to the weights that the trainer saves.
    tokenizer_utils.tokenizer.save_pretrained(config['model']['output_dir'])
    trainer.train()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run BioNER Training")
    parser.add_argument(
        "--config", type=str, default="configs/base_config.yaml", help="Path to config file"
    )
    parser.add_argument("--epochs", type=int, help="Use this instead of the value in the config")
    args = parser.parse_args()
    main(args.config, args.epochs)
