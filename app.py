"""Audio Moment Retrieval demo UI.

    .venv/bin/python app.py        ->  open http://127.0.0.1:7860

Tab 1  Try it         : upload any audio (or pick a real-audio test recording), type a question, see where it happens.
Tab 2  CASTELLA test  : browse the 1,347 human-annotated test queries; compare our final system and the baseline with the ground truth.
Tab 3  Results        : the experiment tables and figures.
"""
import json
import os
import sys

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from clap_baseline import localize  # noqa: E402
from data import load_jsonl  # noqa: E402
from infer import audio_features, clap_similarity, load_model, predict, text_features  # noqa: E402
from metrics import iou_cross  # noqa: E402

torch.set_num_threads(4)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
text_features("warm up")  # load CLAP in the main thread (loading inside a Gradio worker thread can hang)
# Only two systems are shown: our final system and the QD-DETR baseline it is compared with.
# ===== MODELS SHOWN: the QD-DETR baseline (single model) =====
NAMES = {"baseline": "QD-DETR (baseline)"}
COLORS = {"QD-DETR (baseline)": "#888888"}
MODELS = {}
for v in NAMES:
    if any(os.path.exists(os.path.join(ROOT, "results", f"{v}_s{s}", "best.ckpt")) for s in (1, 2, 3)):
        try:
            MODELS[NAMES[v]] = load_model(v)[0]
        except Exception as e:  # checkpoint still being written
            print("skip", v, e)
import postproc  # noqa: E402
ENS_NAME, ENS = None, []  # the 3-seed ensemble is no longer shown
# Round 2 (best): every trained model + saliency/CLAP segment proposals, re-ranked (src/postproc2.py, tuned on val)
# ===== OUR FINAL SYSTEM: load the 24 models + tuned weights from final_system.json =====
BEST, BEST_P, BEST_RR = [], None, None
_fs = os.path.join(ROOT, "results", "postproc", "final_system.json")
_p2 = os.path.join(ROOT, "results", "postproc", "summary2.json")
if os.path.exists(_fs):  # final system chosen by src/final.py (ensemble + saliency proposals [+ learned re-ranker])
    import pickle  # noqa: E402
    import postproc2  # noqa: E402
    import rerank_learned  # noqa: E402
    BEST_P = json.load(open(_fs))
    BEST = [load_model(v, s)[0] for v, s in BEST_P["members"]]
    if BEST_P.get("learned"):
        BEST_RR = pickle.load(open(os.path.join(ROOT, BEST_P["learned"]), "rb"))
elif os.path.exists(_p2) and "mix" in json.load(open(_p2)):
    import postproc2  # noqa: E402
    BEST_P = json.load(open(_p2))["mix"]
    BEST = [load_model(v, s)[0] for v, s in postproc2.members("mix")]
BEST_NAME = (f"Ours: final system ({len(BEST)} models + saliency proposals" + (" + learned re-ranker" if BEST_RR else "") + ")")
COLORS[BEST_NAME] = "#1f77b4"
# ===== DATA FOR THE DEMO: zero-shot settings, real-audio and CASTELLA test questions =====
ZS = json.load(open(os.path.join(ROOT, "results", "clap_zeroshot", "summary.json")))["params"]
REAL = load_jsonl(os.path.join(ROOT, "data", "realtest", "realtest.jsonl"))
TEST = load_jsonl(os.path.join(ROOT, "data", "castella", "castella_test_release.jsonl"))
TEST_BY = {f"{m['qid']} | {m['query']}": m for m in TEST}
REAL_REC = sorted({m["vid"] for m in REAL})


# ===== RUN THE CHOSEN SYSTEMS on one recording + question -> top answers + saliency curve =====
def run_all(aud, txt, dur, choices):
    res = {}
    for name in choices:
        if name == "Zero-shot CLAP":
            sim = clap_similarity(aud, txt)
            rows = localize(sim, dur, **ZS)[:5]
            z = (sim - sim.mean()) / (sim.std() + 1e-6)
            res[name] = (rows, 1 / (1 + np.exp(-z)))
        elif name in MODELS:
            res[name] = predict(MODELS[name], aud, txt, duration=dur)
        elif name == ENS_NAME and ENS:
            outs = [postproc.raw_single(m, aud, txt, dur) for m in ENS]
            sim = clap_similarity(aud, txt)
            z = (sim - sim.mean()) / (sim.std() + 1e-6)
            rows = postproc.combine(outs, z, ENS_P["thr"], ENS_P["a"], ENS_P["b"], topk=5)
            rows = [[s, e, c] for s, e, c in rows]
            sal = 1 / (1 + np.exp(-np.mean([o["sal"] for o in outs], 0)))
            res[name] = (rows, sal)
        elif name == BEST_NAME and BEST:
            outs = [postproc.raw_single(m, aud, txt, dur) for m in BEST]
            sim = clap_similarity(aud, txt)
            z = (sim - sim.mean()) / (sim.std() + 1e-6)
            cands, sal_p, sal_z = postproc2.candidates(outs, z, BEST_P["thr"])
            if BEST_RR is not None:
                X = rerank_learned.features(cands, z, sal_z, outs)
                rows = rerank_learned.to_preds({"q": (cands, X, None)}, {"q": BEST_RR.predict(X)}, BEST_P["nms"], topk=5)["q"]
            else:
                rows = postproc2.rank(cands, z, sal_z, BEST_P["a"], BEST_P["b"], BEST_P["c"], BEST_P["nms"], BEST_P["r"], sal_p, topk=5)
            res[name] = (rows, sal_p)
    return res


# ===== PLOT: saliency curves + each system's top answer + true moments =====
def plot(res, dur, gt=None, title=""):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    if gt:
        for i, (s, e) in enumerate(gt):
            ax.axvspan(s, e, color="#f2c14e", alpha=0.35, label="ground truth" if i == 0 else None)
    n = len(res)
    for k, (name, (rows, sal)) in enumerate(res.items()):
        c = COLORS.get(name, "k")
        t = np.arange(len(sal)) + 0.5
        sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-9)  # min-max per model, for display only
        ax.plot(t, sal, color=c, lw=1.2, alpha=0.9, label=f"{name} saliency")
        y = 1.08 + 0.09 * k
        s, e, sc = rows[0]
        ax.plot([s, e], [y, y], color=c, lw=6, solid_capstyle="butt")
        ax.text(e + dur * 0.005, y, f"{s:.0f}-{e:.0f}s ({sc:.2f})", va="center", fontsize=8, color=c)
    ax.set_xlim(0, dur)
    ax.set_ylim(0, 1.12 + 0.09 * n)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("saliency  /  top-1 moment")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0, -0.18))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


# ===== TABLE: top 3 answers per system with overlap vs the truth =====
def table(res, gt=None):
    out = []
    for name, (rows, _) in res.items():
        for r, (s, e, c) in enumerate(rows[:3]):
            iou = float(iou_cross([[s, e]], gt).max()) if gt else None
            out.append([name, r + 1, f"{s:.0f}", f"{e:.0f}", f"{c:.3f}", "" if iou is None else f"{iou:.2f}"])
    return out


# ===== TAB 'Try it': uploaded or real-audio recording -> answers, plot, audio clip of the top answer =====
def try_it(audio_path, rec, query, choices):
    if not query:
        raise gr.Error("Type a question, e.g. 'A dog is barking'.")
    gt = None
    if audio_path is None:
        if not rec:
            raise gr.Error("Upload audio or choose a real-audio test recording.")
        audio_path = os.path.join(ROOT, "data", "realtest", f"{rec}.wav")
        for m in REAL:
            if m["vid"] == rec and m["query"].lower() == query.strip().lower():
                gt = m["relevant_windows"]
    cached = os.path.join(ROOT, "data", "realtest", "clap", os.path.basename(audio_path).replace(".wav", ".npz"))
    if audio_path.startswith(os.path.join(ROOT, "data", "realtest")) and os.path.exists(cached):
        aud = np.load(cached)["features"]
        n = len(aud)
    else:
        aud, n = audio_features(audio_path)
    if n < 3:
        raise gr.Error("Audio must be at least 3 seconds long.")
    txt = text_features(query)
    res = run_all(aud, txt, n, choices)
    fig = plot(res, n, gt, f"'{query}'  ({n}s audio)" + ("  - ground truth known" if gt else ""))
    best = list(res.values())[0][0][0] if res else None
    clip = None
    if best:
        import soundfile as sf
        x, sr = sf.read(audio_path, dtype="float32", always_2d=True)
        s, e = int(best[0] * sr), int(max(best[1], best[0] + 1) * sr)
        clip = (sr, x[s:e].mean(1))
    return fig, table(res, gt), clip


# ===== fill the question list for the chosen recording =====
def rec_queries(rec):
    qs = [m["query"] for m in REAL if m["vid"] == rec]
    return gr.update(choices=qs, value=qs[0] if qs else None), None


# ===== TAB 'CASTELLA test set': run on a human-annotated test question =====
def castella(key, choices):
    m = TEST_BY[key]
    D = os.path.join(ROOT, "data", "castella")
    aud = np.load(os.path.join(D, "clap", f"{m['vid']}.npz"))["features"][:300]
    txt = np.load(os.path.join(D, "clap_text", f"qid{m['qid']}.npz"))["last_hidden_state"]
    dur = m["duration"]
    res = run_all(aud, txt, dur, choices)
    fig = plot(res, dur, m["relevant_windows"], f"{m['qid']}: '{m['query']}'  (YouTube {m['vid']}, {dur}s)")
    return fig, table(res, m["relevant_windows"])


# ===== TAB 'Results': show the results table =====
def results_md():
    p = os.path.join(ROOT, "results", "table.md")
    return open(p).read() if os.path.exists(p) else "Results table not generated yet (run src/aggregate.py)."


# ===== USER INTERFACE (Gradio): three tabs =====
ALL = ([BEST_NAME] if BEST else []) + list(MODELS)
with gr.Blocks(title="Audio Moment Retrieval") as demo:
    gr.Markdown("# Audio Moment Retrieval\nAsk a question about a long recording and see **when** it happens. "
                "Compare **our final system** (saliency-guided SG-QD-DETR models + saliency proposals) with the **QD-DETR baseline**.")
    with gr.Tab("Try it"):
        with gr.Row():
            with gr.Column(scale=1):
                audio = gr.Audio(type="filepath", label="Upload audio (any length up to 5 min)")
                rec = gr.Dropdown(REAL_REC, value=REAL_REC[0],
                                  label="...or pick a real-audio test recording (ground truth known)")
                q0 = [m["query"] for m in REAL if m["vid"] == REAL_REC[0]]
                query = gr.Dropdown(q0, value=q0[0], label="Question (type your own or pick one)", allow_custom_value=True)
                models = gr.CheckboxGroup(ALL, value=ALL, label="Models")
                go = gr.Button("Find the moment", variant="primary")
            with gr.Column(scale=2):
                fig = gr.Plot(label="Where does it happen?")
                clip = gr.Audio(label="Top-1 moment (first selected model)")
                tab = gr.Dataframe(headers=["model", "rank", "start (s)", "end (s)", "confidence", "IoU with GT"])
        rec.change(rec_queries, rec, [query, audio])
        go.click(try_it, [audio, rec, query, models], [fig, tab, clip])
    with gr.Tab("CASTELLA test set"):
        key = gr.Dropdown(list(TEST_BY), value=list(TEST_BY)[0], label="Human-annotated test query")
        models2 = gr.CheckboxGroup(ALL, value=ALL, label="Models")
        go2 = gr.Button("Compare", variant="primary")
        fig2 = gr.Plot()
        tab2 = gr.Dataframe(headers=["model", "rank", "start (s)", "end (s)", "confidence", "IoU with GT"])
        go2.click(castella, [key, models2], [fig2, tab2])
    with gr.Tab("Results"):
        gr.Markdown(results_md())
        for f in ("main_results.png", "budget.png", "val_curves.png", "realtest.png"):
            p = os.path.join(ROOT, "figures", f)
            if os.path.exists(p):
                gr.Image(p, show_label=False)

# ===== START THE APP (--lan: other laptops on the network, --share: public link) =====
if __name__ == "__main__":
    # --lan   : reachable from other laptops on the same network at http://<this Mac's IP>:7860
    # --share : also create a temporary public gradio.live link (needs Gradio's tunnel helper)
    demo.launch(server_name="0.0.0.0" if "--lan" in sys.argv else "127.0.0.1", server_port=7860,
                share="--share" in sys.argv)
