"""Build a small *real-audio* test set with known timestamps (Clotho-Moment style).

ESC-50 clips (5 s, real recordings from Freesound; CC BY-NC) are mixed into 2-minute recordings:
a looping real ambience bed (rain / wind / sea waves / crickets / insects) plus 2 target sound events,
each appearing in 1-2 moments of 1-3 consecutive clips. Each target event gets a natural-language query.
Ground-truth windows are the inserted spans trimmed to where the event is actually audible.

Outputs: data/realtest/rec_XX.wav, data/realtest/realtest.jsonl (CASTELLA jsonl format) and CLAP features.
"""
import csv
import json
import os
import random
import sys
import urllib.request

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ESC = os.path.join(ROOT, "data", "esc50")
OUT = os.path.join(ROOT, "data", "realtest")
URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/"
SR = 44100

# ===== SETTINGS: which ESC-50 sound classes are events vs backgrounds =====
TARGETS = {
    "dog": "A dog is barking", "siren": "A siren is wailing", "clapping": "People are clapping their hands",
    "crying_baby": "A baby is crying", "church_bells": "Church bells are ringing", "rooster": "A rooster crows",
    "glass_breaking": "Glass is breaking", "laughing": "People are laughing", "car_horn": "A car horn honks",
    "keyboard_typing": "Someone is typing on a keyboard", "cat": "A cat meows", "chainsaw": "A chainsaw is running",
}
BACKGROUNDS = ["rain", "wind", "sea_waves", "crickets", "insects"]


# ===== download one ESC-50 clip (cached) =====
def get(fn):
    p = os.path.join(ESC, fn)
    if not os.path.exists(p):
        urllib.request.urlretrieve(URL + fn, p)
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    assert sr == SR
    return x.mean(1)


# ===== loudness helpers: RMS and where the sound is actually active =====
def rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def active_span(x, thr_db=-30):
    """first/last second whose RMS is within thr_db of the loudest second."""
    secs = [rms(x[i * SR:(i + 1) * SR]) for i in range(len(x) // SR)]
    ref = max(secs)
    on = [i for i, r in enumerate(secs) if 20 * np.log10(r / ref + 1e-12) > thr_db]
    return on[0], on[-1] + 1


# ===== BUILD THE SET: mix event clips into 2-minute background recordings, write questions + true times =====
def main(n_rec=12, dur=120, seed=0):
    rng = random.Random(seed)
    os.makedirs(ESC, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, "clap"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "clap_text"), exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(ESC, "esc50.csv"))))
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["filename"])
    for c in by_cat:
        by_cat[c].sort()
    cats = list(TARGETS)
    meta = []
    for k in range(n_rec):
        bg_cat = BACKGROUNDS[k % len(BACKGROUNDS)]
        bg_files = rng.sample(by_cat[bg_cat], 6)
        bg = np.concatenate([get(f) for f in bg_files])
        bg = np.tile(bg, int(np.ceil(dur * SR / len(bg))))[: dur * SR]
        mix = bg / rms(bg) * 10 ** (-32 / 20)
        tgt = [cats[(2 * k) % len(cats)], cats[(2 * k + 1) % len(cats)]]
        occupied = []
        qs = []
        for ci, cat in enumerate(tgt):
            wins = []
            n_moments = 2 if (k + ci) % 2 == 0 else 1
            for _ in range(n_moments):
                n_clips = rng.choice([1, 2, 3])
                files = rng.sample(by_cat[cat], n_clips)
                ev = np.concatenate([get(f) for f in files])
                st0, ed0 = active_span(ev)
                ev = ev[st0 * SR: ed0 * SR]
                ev = ev / rms(ev) * 10 ** (-20 / 20)
                L = len(ev) // SR
                for _try in range(200):
                    s = rng.randint(2, dur - L - 2)
                    if all(s + L + 3 <= a or s >= b + 3 for a, b in occupied):
                        break
                occupied.append((s, s + L))
                mix[s * SR: s * SR + len(ev)] += ev[: dur * SR - s * SR]
                wins.append([s, s + L])
            qs.append((cat, sorted(wins)))
        mix = mix / max(1.0, np.abs(mix).max() / 0.99)
        vid = f"rec_{k:02d}"
        sf.write(os.path.join(OUT, f"{vid}.wav"), mix, SR)
        for qi, (cat, wins) in enumerate(qs):
            meta.append(dict(qid=f"{vid}_{qi + 1}", query=TARGETS[cat], duration=dur, vid=vid,
                             relevant_windows=wins, category=cat, background=bg_cat))
    with open(os.path.join(OUT, "realtest.jsonl"), "w") as f:
        for m in meta:
            f.write(json.dumps(m) + "\n")
    print(f"built {n_rec} recordings, {len(meta)} queries")

    from infer import audio_features, text_features
    for k in range(n_rec):
        vid = f"rec_{k:02d}"
        feat, n = audio_features(os.path.join(OUT, f"{vid}.wav"))
        np.savez(os.path.join(OUT, "clap", f"{vid}.npz"), features=feat)
    for m in meta:
        np.savez(os.path.join(OUT, "clap_text", f"qid{m['qid']}.npz"), last_hidden_state=text_features(m["query"]))
    print("features extracted")


if __name__ == "__main__":
    main()
