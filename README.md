# openbark-models

Baseline models that predict the context of a dog bark from audio.

Baseline: fine-tune a pretrained speech encoder (facebook/wav2vec2-base) on situation labels.
Train/test splits are made BY DOG (`dog_id`), so scores reflect generalization to new dogs.

    pip install -r requirements.txt
    python -m openbark_models.train --data /path/to/clips --out runs/baseline

Weights are released openly (Apache-2.0) on Hugging Face.
