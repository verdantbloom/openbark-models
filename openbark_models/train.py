"""Baseline: wav2vec2 encoder + classification head over situation labels."""
import argparse, json, pathlib
import torch, torchaudio
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from .split import split_by_dog

LABELS = ["doorbell", "stranger", "wants_food", "wants_out", "play",
          "alone", "other_dog", "pain_startle", "other"]

def load(data_dir):
    recs = [json.loads(p.read_text()) for p in pathlib.Path(data_dir).glob("*.json")]
    for r in recs:
        r["path"] = str(pathlib.Path(data_dir) / r["audio_file"])
    return recs

def audio(path, sr=16000, max_s=10):
    wav, s = torchaudio.load(path)
    wav = torchaudio.functional.resample(wav.mean(0), s, sr)
    return wav[: sr * max_s].numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--model", default="facebook/wav2vec2-base")
    a = ap.parse_args()
    train, test = split_by_dog(load(a.data))
    fe = AutoFeatureExtractor.from_pretrained(a.model)
    m = AutoModelForAudioClassification.from_pretrained(
        a.model, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
    opt = torch.optim.AdamW(m.parameters(), lr=3e-5)
    for ep in range(a.epochs):
        m.train()
        for r in train:
            x = fe(audio(r["path"]), sampling_rate=16000, return_tensors="pt")
            loss = m(**x, labels=torch.tensor([LABELS.index(r["situation"])])).loss
            loss.backward(); opt.step(); opt.zero_grad()
        m.eval(); correct = 0
        with torch.no_grad():
            for r in test:
                x = fe(audio(r["path"]), sampling_rate=16000, return_tensors="pt")
                correct += int(m(**x).logits.argmax(-1).item() == LABELS.index(r["situation"]))
        print(f"epoch {ep}: held-out-dog accuracy {correct}/{len(test)}")
    m.save_pretrained(a.out); fe.save_pretrained(a.out)

if __name__ == "__main__":
    main()
