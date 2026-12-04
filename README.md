# openbark-models

Baseline models that predict the context of a dog bark from audio.

Baseline: fine-tune a pretrained speech encoder (facebook/wav2vec2-base) on situation labels.
Train/test splits are made BY DOG (`dog_id`), so scores reflect generalization to new dogs.

    pip install -r requirements.txt
    python -m openbark_models.train --data /path/to/clips --out runs/baseline

Weights are released on Hugging Face under CC0-1.0.

## License

Code is triple-licensed: **0BSD OR MIT OR Apache-2.0**. Pick whichever you like.
See `LICENSE-0BSD`, `LICENSE-MIT`, `LICENSE-APACHE`.
Data and model weights: **CC0-1.0** (public domain). Citation appreciated, not required.
