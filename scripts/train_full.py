"""Train several models one after the other and keep the best for the side-effect finder.

python scripts/train_full.py

With --keep, every finished model is also copied to another folder, such as Google Drive.
If the training is interrupted, start it again: models in that folder are not trained twice.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def make_config(config: dict, candidate: dict, output: Path) -> dict:
    """The config that scripts/train.py needs for one of the candidates."""
    one = {key: value for key, value in config.items() if key != "candidates"}
    one["seed"] = candidate.get("seed", config["seed"])
    one["model"] = {
        "checkpoint": candidate["checkpoint"],
        "lowercase": candidate["lowercase"],
        "output_dir": str(output),
    }
    one["training"] = {**config["training"], "learning_rate": candidate["learning_rate"]}
    return one


def copy_model(source: Path, target: Path):
    """training.json goes last, because it says that the copy is complete."""
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("training.json"))
    shutil.copyfile(source / "training.json", target / "training.json")


def main(config_path: str, work: str, keep: str = None):
    config = yaml.safe_load(Path(config_path).read_text())
    names = [candidate["name"] for candidate in config["candidates"]]
    scores = {}
    for candidate in config["candidates"]:
        name = candidate["name"]
        folder = Path(work).resolve() / name
        kept = Path(keep).resolve() / name if keep else None

        if not (folder / "training.json").exists() and kept and (kept / "training.json").exists():
            print(f"\n{name} was trained before. Copying it from {kept}", flush=True)
            copy_model(kept, folder)
        if not (folder / "training.json").exists():
            print(f"\nTraining {name} ({len(scores) + 1} of {len(names)})", flush=True)
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
            one = folder.parent / f"{name}.yaml"
            one.write_text(yaml.safe_dump(make_config(config, candidate, folder)))
            # A process of its own, so that all graphics memory is free for the next model
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(one)],
                cwd=ROOT, check=True,
            )
            if kept:
                copy_model(folder, kept)
        scores[name] = json.loads((folder / "training.json").read_text())["best_f1"]

    best = max(scores, key=scores.get)
    copy_model(Path(work).resolve() / best, (ROOT / config["model"]["output_dir"]).resolve())
    print("\nF1 on the validation data:")
    for name, score in sorted(scores.items(), key=lambda item: -item[1]):
        print(f"  {name:<20} {score:.1%}{'  <- the app uses this one' if name == best else ''}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train several models and keep the best")
    parser.add_argument("--config", default=str(ROOT / "configs" / "side_effects_full.yaml"))
    parser.add_argument("--work", default=str(ROOT / "models" / "candidates"))
    parser.add_argument("--keep", help="Also copy every finished model to this folder")
    args = parser.parse_args()
    main(args.config, args.work, args.keep)
