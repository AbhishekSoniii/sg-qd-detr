# SG-QD-DETR: the model we trained

**Task:** given a long recording (1–5 min) and a question such as *"A dog is barking"*, return the start and end time
of every moment where it happens.

**Starting point:** QD-DETR, the model behind the official DCASE 2026 Task 6 baseline. It has a **saliency head**
(scores every second for "how related to the question?") and a **decoder** (10 guessers that each output a
start/end). In the original they barely talk: saliency is only a training aid, and the decoder's guessers start from
fixed spots. **Our idea (SG = saliency-guided):** let saliency steer the decoder, and later let saliency decide *where
the guessers start*.

![architecture](docs/architecture.png)

(`docs/architecture.svg` is the same diagram as a vector file.)

---

## 1. The model, step by step (with code)

| Step | What happens | Code |
|---|---|---|
| Input | CLAP turns audio into 1 vector per second (768 numbers + 2 position numbers) and the question into 1 vector per word (768). CLAP is frozen; features are pre-computed. | `src/infer.py` (`audio_features`, `text_features`), `src/data.py` (`AMRDataset`) |
| Projection | 2 linear layers bring both to 256 numbers. | `src/model.py` → `QDDETR.__init__` (`aud_proj`, `txt_proj`) |
| Text→audio cross-attention ×2 | Every second reads the question words (QD-DETR's "query-dependent" step). **(3)** adds a "nothing relevant" token, an output gate and a small time-convolution. | `src/model.py` → `T2VLayer` (line ~109) |
| Encoder ×2 | Seconds look at each other; a global token summarises the whole recording. | `src/model.py` → `EncLayer`, `QDDETR.encode` |
| Saliency head | Score per second = audio vector · global token. Trained to be high inside true moments and low everywhere for a wrong question (negative pairs). | `src/model.py` → `QDDETR.encode` (line ~360), `src/losses.py` → `saliency_loss` |
| **(4) Seeded queries** | The 5 strongest saliency bumps become 5 extra starting guesses, added to the 10 learned ones. | `src/model.py` → `saliency_anchors` (line ~285) and `QDDETR.forward` (line ~372) |
| Decoder ×2 | 15 guessers: compare notes (self-attention), listen to the audio (cross-attention), nudge their start/end. **(1a)** attention is boosted on high-saliency seconds; **(2)** a tiny network reads the saliency inside vs outside each guess and sets per-head strength, focus and gate. | `src/model.py` → `DecLayer.forward` (lines ~233–248), `mass_features`, `Decoder` |
| Output | 15 × (start, end, confidence). **(1b)** confidence corrected by saliency inside the guess. | `src/model.py` → `QDDETR.forward` (lines ~378–383) |
| Training loss | Hungarian matching of true moments to guessers; L1 + gIoU on start/end; confidence loss (**(5)** IoU-aware); saliency loss. | `src/losses.py` → `hungarian`, `span_label_losses` (IoU-aware at line ~50), `saliency_loss` |
| **(6) Augmentation** | Audio outside the true moments is swapped with other recordings (p=0.5 per stretch), plus random crops that keep every moment. | `src/data.py` → `AMRDataset.augment` (line ~48) |
| **(7) Pretraining** | Train on Clotho-Moment first, then fine-tune on CASTELLA. | `src/train.py` flags `--prefix clotho_moment --pretrain`, then `--init ... --tag _pt` |

Size: **7.39M parameters** (QD-DETR: 7.11M). Hidden size 256, 8 heads, 2 encoder + 2 decoder layers,
10 learned + 5 seeded queries. Settings in `src/train.py` → `BASE`.

---

## 2. Our changes at a glance

| # | Change | One-line idea | Flag in `src/train.py` |
|---|---|---|---|
| (1a) | Saliency bias | Decoder attention is pushed toward high-saliency seconds. | `dec_sal_bias` / inside `dec_mass_heads` |
| (1b) | Saliency-mass scoring | A guess's confidence goes up if it covers a lot of saliency. | `sal_score` |
| (2) | Saliency-mass heads | Each attention head adapts to the saliency inside/outside its guess. | `dec_mass_heads` |
| (3) | Cross-attention changes | "Nothing relevant" token, gate, time-conv in text→audio attention. | `t2v_null`, `t2v_gate`, `t2v_conv` |
| (4) | **Saliency-seeded queries** | 5 extra guessers start on the 5 strongest saliency bumps. | `sal_queries` |
| (5) | IoU-aware ("honest") confidence | Confidence is trained to equal the overlap with the truth. | `iou_cls` |
| (6) | Distractor splicing | Training audio around the moment is replaced with other recordings. | `aug` |
| (7) | Pretraining | Clotho-Moment first (32,694 questions), then CASTELLA (2,182). | `--init` + `--tag _pt` |

(1a)+(1b)+(2)+(3) together = **SG-QD-DETR** (`--variant full`). (4)–(7) were added after studying the errors.

---

## 3. The most important code, in short

**(4) Saliency-seeded queries:** `src/model.py`, `QDDETR.forward`

```python
qref = self.query_embed.weight                                   # 10 learned (centre, width) starting spans
if getattr(self.cfg, "sal_queries", False):
    anc = inverse_sigmoid(saliency_anchors(sal, aud_mask, K=self.cfg.n_sal_queries))  # 5 spans from saliency bumps
    qref = torch.cat([qref[None].expand(len(anc), -1, -1), anc], 1)                    # 10 + 5 guessers
hs, refs = self.dec(mem, aud_mask == 0, a_pos, qref, sal..., aud_mask)
```

`saliency_anchors` smooths the saliency curve, takes the highest peak, grows it left/right while the curve stays above
(peak + mean) / 2, blocks that stretch, and repeats 5 times.

**(1a) + (2) Saliency-guided attention:** `src/model.py`, `DecLayer.forward`

```python
feats, kwin = mass_features(ref, torch.sigmoid(s), a_mask)   # saliency inside / outside / coverage / width per guess
a = self.mass_mlp(feats)                                      # -> per head: alpha, gamma, gate
bias = alpha * logp + gamma * torch.log(kwin + 1e-4)          # follow saliency  +  stay near the current guess
o, _ = attn_core(q, k, v, self.h, key_pad=mem_pad, bias=bias)
o = o * gate                                                  # how much each head counts
```

**(5) IoU-aware confidence:** `src/losses.py`, `span_label_losses`

```python
iou = overlap(predicted span, matched true span)   # 0..1, computed without gradient
t0[matched] = iou                                  # target confidence = IoU (others = 0)
l_cls = -(w0 * t0 * log p_moment + w1 * (1 - t0) * log p_none)
```

**Final system scoring:** `src/postproc2.py`, `candidates` + `rank`

```python
fused = fuse(all guesses from the 24 models)                 # overlapping guesses merged, agreement adds up
cut   = stretches where saliency or CLAP similarity is high   # extra candidates
score = confidence + a * CLAP_mass + b * saliency_mass + c * is_cut   # a, b, c tuned on validation
keep top 10 after removing near-duplicates (NMS)
```

---

## 4. The 8 trained versions in the final system

Each is trained 3 times (seeds 1, 2, 3) → 24 models. R1@0.5 on CASTELLA test (single model, mean of 3 seeds):

| Version (`--variant`, + `_pt` = pretrained) | Uses | R1@0.5 |
|---|---|---|
| `full_sq` | SG-QD-DETR + (4) | 29.4 |
| `full_aug` | SG-QD-DETR + (6) | 29.9 |
| `full_pt` | SG-QD-DETR + (7) | 29.8 |
| `full_sq_iou` | + (4) + (5) | 31.7 |
| `full_sq_iou_aug` | + (4) + (5) + (6) | 34.0 |
| `full_sq_pt` | + (4) + (7) | 35.3 |
| `full_sq_iou_pt` | + (4) + (5) + (7) | 36.4 |
| `full_sq_iou_aug_pt` | + (4) + (5) + (6) + (7), **best single** | **37.4** |

References: official baseline 23.2, our QD-DETR 21.9, SG-QD-DETR 23.9, final 24-model system 40.7.
The member list and tuned weights are in `results/postproc/final_system.json`.

---

## 5. How to train and evaluate

```bash
# one model on CASTELLA (200 epochs)
.venv/bin/python src/train.py --variant full_sq_iou_aug --seed 1

# pretraining on Clotho-Moment, then fine-tuning on CASTELLA
#   (data/clotho_moment needs the jsonl files + clap/ + clap_text/ feature folders)
.venv/bin/python src/train.py --variant full --seed 0 --data data/clotho_moment --prefix clotho_moment --pretrain \
    --epochs 100 --max_minutes 40 --out results_pt
.venv/bin/python src/train.py --variant full_sq_iou_aug --seed 1 --init results_pt/full_s0/last.ckpt --tag _pt --epochs 60

# final system: ensemble choice on validation, significance tests, report
.venv/bin/python src/final.py
.venv/bin/python src/write_notes.py && .venv/bin/python src/make_report.py
```

The pretraining run writes `results_pt/full_s0/last.ckpt` (checkpoints are not included in this repository: too large).
We pretrained once (about 40 minutes, 45 epochs) and fine-tuned every `_pt` version from that checkpoint.
The training script prints validation and test scores every 10 epochs and keeps the checkpoint with the best
validation mAP (`results/<variant>_s<seed>/best.ckpt`).
