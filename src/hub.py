"""Hugging Face Hub settings for the BioBERT base checkpoint."""

from typing import Any

BIOBERT_CHECKPOINT = "dmis-lab/biobert-base-cased-v1.1"

# The checkpoint's main branch only ships pytorch_model.bin in the pre-1.6 (non-zip)
# format, which torch >= 2.6 refuses to load with weights_only=True. This Hub commit
# (the safetensors conversion of the same weights) lets from_pretrained load it safely.
BIOBERT_SAFETENSORS_REVISION = "b82f557995009efa34042d3b1f1b2b850a93241d"


def weight_loading_kwargs(checkpoint: str) -> dict[str, Any]:
    """Extra from_pretrained() arguments needed to load a checkpoint's weights."""
    if checkpoint == BIOBERT_CHECKPOINT:
        return {"revision": BIOBERT_SAFETENSORS_REVISION, "use_safetensors": True}
    return {}
