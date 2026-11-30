# SG-QD-DETR: Saliency-Guided QD-DETR for Audio Moment Retrieval

AI3001 course project · Abhishek, Shivika, Sanyam, Sameera

Given a long recording (1–5 min) and a text query such as *"A dog is barking"*, return the start and end time of every
moment where it happens. Trained and tested on CASTELLA (DCASE 2026 Task 6, audio moment retrieval).

**How the model works, with a diagram and pointers to the code: [ARCHITECTURE.md](ARCHITECTURE.md).**

![architecture](docs/architecture.png)

## Results (CASTELLA test, 1,347 queries)

| System | Models | R1@0.5 | R1@0.7 | mAP |
|---|---|---|---|---|
| Official DCASE 2026 baseline (QD-DETR, reported) | 1 | 23.2 | 10.3 | 9.1 |
| Our QD-DETR re-implementation | 1 | 21.9 | 10.0 | 9.0 |
| SG-QD-DETR: saliency ↔ decoder changes (1a)(1b)(2)(3) | 1 | 23.9 | 11.5 | 9.9 |
| + (4) saliency-seeded queries | 1 | 29.4 | 16.9 | 14.0 |
| + (5) IoU-aware confidence | 1 | 31.7 | 19.3 | 15.1 |
| + (6) distractor-splicing augmentation | 1 | 34.0 | 21.8 | 17.3 |
| **+ (7) Clotho-Moment pretraining = best single model** | 1 | **37.4** | **25.4** | **20.0** |
| Final system: 24-model ensemble + saliency proposals | 24 | 40.7 | 29.8 | 23.5 |

Single models: mean of 3 training runs. Full table, including the ablation of each round-1 change:
[results/table.md](results/table.md).

## Our changes (each behind a flag in `src/train.py`)

| # | Change | Flag |
|---|---|---|
| (1a) | Decoder attention biased toward high-saliency seconds | `dec_sal_bias` |
| (1b) | A guess's confidence corrected by the saliency it covers | `sal_score` |
| (2) | Attention heads steered by the saliency mass inside / outside each guess | `dec_mass_heads` |
| (3) | "Nothing relevant" token, gate and time-convolution in the text→audio attention | `t2v_null`, `t2v_gate`, `t2v_conv` |
| (4) | **Saliency-seeded queries:** 5 extra decoder queries start at the 5 strongest saliency bumps | `sal_queries` |
| (5) | IoU-aware confidence: the confidence target is the guess's overlap with the truth | `iou_cls` |
| (6) | Distractor splicing: background around true moments replaced by other recordings, plus crops | `aug` |
| (7) | Pretraining on Clotho-Moment, then fine-tuning on CASTELLA | `--init ... --tag _pt` |

## Code

| Path | What |
|---|---|
| `src/model.py` | QD-DETR + all our changes |
| `src/train.py` | training and evaluation; model versions in `VARIANTS`, settings in `BASE` |
| `src/losses.py` | Hungarian matching; span, confidence (incl. IoU-aware) and saliency losses |
| `src/data.py` | dataset, labels and distractor-splicing augmentation |
| `src/metrics.py` | R1@IoU and mAP (same as the official evaluation) |
| `src/infer.py` | raw audio → CLAP features → model predictions |
| `src/clap_baseline.py`, `src/clap_sim.py` | zero-shot CLAP reference and CLAP similarity curves |
| `src/postproc.py`, `src/postproc2.py`, `src/final.py` | ensembles, saliency/CLAP candidate segments, final system selection on validation |
| `src/rerank_learned.py`, `src/zoom.py` | ideas we tested that are not in the final system |
| `src/diag2.py` | error analysis (candidate recall) |
| `src/salvage.py` | re-scores runs that were stopped early from their best validation checkpoint |
| `src/aggregate.py`, `src/write_notes.py`, `src/make_report.py` | results tables and the HTML report |
| `src/realaudio_build.py` | builds the small real-audio test set from ESC-50 clips |
| `app.py` | Gradio demo: our final system vs the QD-DETR baseline |
| `tests/test_core.py` | 12 checks (metrics, matching, data, every model version, our changes) |

Every file has section comments (`# ===== ... =====`, `# --> ...`) saying what each part does.

## Setup

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Data is not included. Put it under `data/`:

- `data/castella/`: CASTELLA annotations (`castella_{train,val,test}_release.jsonl`, from `line/lighthouse`) and the
  MS-CLAP 2023 features `clap/` and `clap_text/` (Hugging Face `lighthouse-emnlp2024/CASTELLA_CLAP_features`).
- `data/clotho_moment/`: Clotho-Moment (CC BY 4.0), same layout, for pretraining.

Trained checkpoints are not included (about 29 MB each).

## Run

```bash
.venv/bin/python tests/test_core.py                                  # 12 tests (need data/castella)
.venv/bin/python src/train.py --variant full_sq_iou_aug --seed 1     # train one model (200 epochs)
.venv/bin/python src/final.py                                        # ensemble + significance + report (needs trained runs)
.venv/bin/python app.py                                              # demo at http://127.0.0.1:7860 (needs checkpoints)
```

Pretraining and fine-tuning commands are in [ARCHITECTURE.md](ARCHITECTURE.md#5-how-to-train-and-evaluate).

## Credits

QD-DETR (Moon et al., CVPR 2023) and the DCASE 2026 Task 6 baseline; the CASTELLA and Clotho-Moment datasets and
the Lighthouse toolkit (LY Corporation); MS-CLAP 2023; ESC-50 (Piczak 2015, CC BY-NC 3.0) for the real-audio test.
