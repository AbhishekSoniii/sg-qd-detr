"""Build report.html (the simplified final report) from results/table.json. Charts are inline SVG (theme-aware)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
# ===== INPUTS: results tables, report text, display names =====
T = json.load(open("results/table.json"))
tab, zs, off, sig = T["table"], T["zero_shot"], T["official"], T["significance"]
NOTES = json.load(open("results/report_notes.json")) if os.path.exists("results/report_notes.json") else {}

NAMES = {"baseline": "QD-DETR (our re-implementation)", "t2v": "+ cross-attention changes (3)",
         "salbias": "+ saliency bias in decoder (1a)", "mass": "+ saliency-mass heads (2)",
         "score": "+ saliency-mass scoring (1b)", "mass_score": "+ heads + scoring (1)+(2)",
         "full": "SG-QD-DETR (1)+(2)+(3)", "full_detach": "SG-QD-DETR, saliency detached",
         "baseline_clap": "QD-DETR + CLAP prior", "full_clap": "SG-QD-DETR + CLAP prior", "baseline_sq": "QD-DETR + saliency-seeded queries", "full_iou": "SG-QD-DETR + IoU-aware confidence", "full_sq": "SG-QD-DETR + saliency-seeded queries", "full_sq_iou": "SG-QD-DETR + seeded queries + IoU-aware", "full_aug": "SG-QD-DETR + distractor-splicing augmentation", "full_sq_iou_aug": "SG-QD-DETR + seeded + IoU + augmentation", "full_pt": "SG-QD-DETR, pre-trained on Clotho-Moment", "full_sq_iou_pt": "SG-QD-DETR + seeded + IoU, pre-trained", "full_sq_pt": "SG-QD-DETR + seeded queries, pre-trained", "full_sq_iou_aug_pt": "SG-QD-DETR + seeded + IoU + augmentation, pre-trained"}


# ===== HELPERS: text escaping and 'mean +- std' formatting =====
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def pm(m, k, d=1):
    return f"{m[k][0]:.{d}f}<span class=sd> ± {m[k][1]:.{d}f}</span>"


# ------------------------------------------------------------------ headline chart (grouped horizontal bars)
# ===== CHART: bar chart of the main results (SVG) =====
def bars_svg(rows, keys, title_keys, width=720):
    """rows: [(label, {k: value}, cls)], horizontal grouped bars, one group per row."""
    rh, gap, left, right, top = 15, 14, 250, 60, 26
    h = top + len(rows) * (rh * len(keys) + gap) + 10
    vmax = max(v[k] for _, v, _ in rows for k in keys)
    vmax = np.ceil(vmax / 5) * 5
    sc = lambda x: left + (width - left - right) * x / vmax
    out = [f'<svg viewBox="0 0 {width} {h}" role="img" aria-label="results chart" class=chart>']
    for t in range(0, int(vmax) + 1, 5):
        out.append(f'<line x1="{sc(t):.1f}" x2="{sc(t):.1f}" y1="{top-6}" y2="{h-8}" class=grid />'
                   f'<text x="{sc(t):.1f}" y="{top-10}" class=tick text-anchor=middle>{t}</text>')
    for i, k in enumerate(keys):
        out.append(f'<rect x="{left + i*120}" y="2" width="10" height="10" class="k{i}" />'
                   f'<text x="{left + i*120 + 14}" y="11" class=leg>{title_keys[i]}</text>')
    y = top
    for label, v, cls in rows:
        out.append(f'<text x="{left-8}" y="{y + rh*len(keys)/2 + 4}" text-anchor=end class="lab {cls}">{esc(label)}</text>')
        for i, k in enumerate(keys):
            out.append(f'<rect x="{left}" y="{y}" width="{sc(v[k])-left:.1f}" height="{rh-3}" class="k{i} {cls}" rx=2 />'
                       f'<text x="{sc(v[k])+4:.1f}" y="{y+rh-5}" class=val>{v[k]:.1f}</text>')
            y += rh
        y += gap
    out.append("</svg>")
    return "".join(out)


KEYS = ["R1@0.5", "R1@0.7", "mAP"]
rows = [("Official DCASE'26 baseline (reported)", off, "ref"), ("Zero-shot CLAP (no training)", zs["test"], "ref")]
for v in ["baseline", "full", "full_clap"]:
    if v in tab:
        rows.append((NAMES[v], {k: tab[v][k][0] for k in KEYS}, "ours" if v != "baseline" else "base"))
chart_main = bars_svg(rows, KEYS, ["R1@0.5", "R1@0.7", "mAP (avg)"])


# ------------------------------------------------------------------ ablation delta chart
# ===== CHART: change vs our baseline for each version =====
def delta_svg(width=720):
    order = [v for v in ["t2v", "salbias", "mass", "score", "mass_score", "full", "full_detach", "baseline_clap", "full_clap"] if v in tab]
    if "baseline" not in tab or not order:
        return ""
    b = tab["baseline"]
    rh, left, right, top = 24, 250, 95, 40
    ds = [(v, tab[v]["R1@0.7"][0] - b["R1@0.7"][0], tab[v]["mAP"][0] - b["mAP"][0]) for v in order]
    lim = max(1.0, max(abs(x) for _, a, c in ds for x in (a, c)))
    lim = np.ceil(lim)
    h = top + len(ds) * rh + 12
    mid = left + (width - left - right) / 2
    sc = lambda x: mid + (width - left - right) / 2 * x / lim
    out = [f'<svg viewBox="0 0 {width} {h}" role="img" aria-label="ablation chart" class=chart>']
    for t in np.arange(-lim, lim + 0.01, max(1, lim // 4)):
        out.append(f'<line x1="{sc(t):.1f}" x2="{sc(t):.1f}" y1="{top-4}" y2="{h-6}" class="grid{" zero" if t == 0 else ""}" />'
                   f'<text x="{sc(t):.1f}" y="{top-8}" class=tick text-anchor=middle>{t:+.0f}</text>')
    out.append(f'<rect x="{left}" y="2" width="10" height="10" class=k1 /><text x="{left+14}" y="11" class=leg>Δ R1@0.7</text>'
               f'<rect x="{left+110}" y="2" width="10" height="10" class=k2 /><text x="{left+124}" y="11" class=leg>Δ mAP</text>'
               f'<text x="{width-right+6}" y="11" class=tick>R1@0.7 / mAP</text>')
    y = top
    for v, a, c in ds:
        out.append(f'<text x="{left-8}" y="{y+14}" text-anchor=end class=lab>{esc(NAMES[v])}</text>')
        for j, (x, cls) in enumerate([(a, "k1"), (c, "k2")]):
            x0, x1 = sorted([mid, sc(x)])
            out.append(f'<rect x="{x0:.1f}" y="{y+2+j*10}" width="{max(1, x1-x0):.1f}" height="9" class={cls} rx=1.5 />')
        out.append(f'<text x="{width-right+6}" y="{y+14}" class=val>{a:+.1f} / {c:+.1f}</text>')
        y += rh
    out.append("</svg>")
    return "".join(out)


chart_delta = delta_svg()


# ------------------------------------------------------------------ tables
# ===== TABLE: main CASTELLA results =====
def main_table():
    r = ["<table><thead><tr><th>Model</th><th>R1@0.5</th><th>R1@0.7</th><th>mAP@0.5</th><th>mAP@0.75</th>"
         "<th>mAP</th><th>Params</th></tr></thead><tbody>",
         f"<tr class=ref><td>Official DCASE'26 QD-DETR (reported, 1 run)</td><td>{off['R1@0.5']:.1f}</td><td>{off['R1@0.7']:.1f}</td>"
         f"<td>{off['mAP@0.5']:.1f}</td><td>{off['mAP@0.75']:.1f}</td><td>{off['mAP']:.1f}</td><td>7.1M</td></tr>",
         f"<tr class=ref><td>Zero-shot sliding-window CLAP</td><td>{zs['test']['R1@0.5']:.1f}</td><td>{zs['test']['R1@0.7']:.1f}</td>"
         f"<td>{zs['test']['mAP@0.5']:.1f}</td><td>{zs['test']['mAP@0.75']:.1f}</td><td>{zs['test']['mAP']:.1f}</td><td>0</td></tr>"]
    for v in ["baseline", "t2v", "salbias", "mass", "score", "mass_score", "full", "full_detach", "baseline_clap", "full_clap"] + ['baseline_sq', 'full_iou', 'full_sq', 'full_sq_iou', 'full_aug', 'full_sq_iou_aug', 'full_pt', 'full_sq_iou_pt', 'full_sq_pt', 'full_sq_iou_aug_pt']:
        if v in tab:
            m = tab[v]
            cls = "ours" if v in ("full", "full_clap") else ("base" if v == "baseline" else "")
            r.append(f"<tr class='{cls}'><td>{NAMES[v]} <span class=sd>({m['n']} seeds)</span></td><td>{pm(m,'R1@0.5')}</td>"
                     f"<td>{pm(m,'R1@0.7')}</td><td>{pm(m,'mAP@0.5')}</td><td>{pm(m,'mAP@0.75')}</td><td>{pm(m,'mAP')}</td>"
                     f"<td>{m['params_M']:.2f}M</td></tr>")
    return "".join(r) + "</tbody></table>"


# ===== TABLE: real-audio results =====
def real_table():
    r = ["<table><thead><tr><th>Model</th><th>R1@0.3</th><th>R1@0.5</th><th>R1@0.7</th><th>mAP</th><th>mIoU</th></tr></thead><tbody>",
         f"<tr class=ref><td>Zero-shot sliding-window CLAP</td><td>{zs['realtest']['R1@0.3']:.1f}</td><td>{zs['realtest']['R1@0.5']:.1f}</td>"
         f"<td>{zs['realtest']['R1@0.7']:.1f}</td><td>{zs['realtest']['mAP']:.1f}</td><td>{zs['realtest']['mIoU']:.1f}</td></tr>"]
    for v in ["baseline", "full", "baseline_clap", "full_clap", "full_sq_iou_aug", "full_sq_iou_pt", "full_sq_iou_aug_pt"]:
        if v in tab:
            m = tab[v]["real"]
            cls = "ours" if v in ("full", "full_clap", "full_sq_iou_aug_pt") else ("base" if v == "baseline" else "")
            r.append(f"<tr class='{cls}'><td>{NAMES[v]}</td><td>{pm(m,'R1@0.3')}</td><td>{pm(m,'R1@0.5')}</td><td>{pm(m,'R1@0.7')}</td>"
                     f"<td>{pm(m,'mAP')}</td><td>{pm(m,'mIoU')}</td></tr>")
    return "".join(r) + "</tbody></table>"


# ===== TABLE: significance tests =====
def sig_table():
    r = ["<table><thead><tr><th>Compared with our QD-DETR</th><th>Metric</th><th>Gain (points)</th><th>95% interval</th>"
         "<th>Chance it is not a real gain</th></tr></thead><tbody>"]
    for v, d in sig.items():
        for k, s in d.items():
            if s:
                r.append(f"<tr><td>{NAMES[v]}</td><td>{k}</td><td>{s['diff']:+.2f}</td><td>[{s['ci_lo']:+.2f}, {s['ci_hi']:+.2f}]</td>"
                         f"<td>{100*s['p_le_0']:.1f}%</td></tr>")
    return "".join(r) + "</tbody></table>"


PP = json.load(open("results/postproc/summary.json")) if os.path.exists("results/postproc/summary.json") else {}


# ===== TABLE: round 1 (ensemble + re-ranking) =====
def postproc_table():
    steps = [("single", "single model (mean of seeds)"), ("ensemble", "+ seed ensemble"), ("rerank", "+ re-ranking"),
             ("ensemble_rerank", "+ ensemble + re-ranking")]
    r = ["<table><thead><tr><th>Model</th><th>Post-processing</th><th>R1@0.5</th><th>R1@0.7</th><th>mAP</th>"
         "<th>Real audio R1@0.5</th><th>Real audio R1@0.7</th></tr></thead><tbody>",
         f"<tr class=ref><td>Official DCASE'26 QD-DETR</td><td>reported</td><td>{off['R1@0.5']:.1f}</td><td>{off['R1@0.7']:.1f}</td>"
         f"<td>{off['mAP']:.1f}</td><td>-</td><td>-</td></tr>"]
    for v in ("baseline", "full", "baseline_clap", "full_clap"):
        if v not in PP:
            continue
        for k, lab in steps:
            t, re_ = PP[v][k]["test"], PP[v][k]["real"]
            cls = ("ours" if v.startswith("full") else "base") if k == "ensemble_rerank" else ""
            r.append(f"<tr class='{cls}'><td>{NAMES[v] if k == 'single' else ''}</td><td>{lab}</td><td>{t['R1@0.5']:.1f}</td>"
                     f"<td>{t['R1@0.7']:.1f}</td><td>{t['mAP']:.1f}</td><td>{re_['R1@0.5']:.0f}</td><td>{re_['R1@0.7']:.0f}</td></tr>")
    return "".join(r) + "</tbody></table>"


def _load(p):
    return json.load(open(p)) if os.path.exists(p) else {}


# ===== TABLE: rounds 2-3 and the final system =====
def round2_table():
    S2, Z = _load("results/postproc/summary2.json"), _load("results/postproc/summary_zoom.json")
    rows = [("Official DCASE'26 QD-DETR (reported)", "-", {"R1@0.5": off["R1@0.5"], "R1@0.7": off["R1@0.7"], "mAP": off["mAP"]}, None, "ref")]
    if "baseline" in PP:
        rows.append(("QD-DETR (ours), single model", "1", PP["baseline"]["single"]["test"], PP["baseline"]["single"]["real"], "base"))
    if "full" in PP:
        rows.append(("SG-QD-DETR, single model", "1", PP["full"]["single"]["test"], PP["full"]["single"]["real"], ""))
        rows.append(("SG-QD-DETR + ensemble + re-ranking (round 1)", "3", PP["full"]["ensemble_rerank"]["test"], PP["full"]["ensemble_rerank"]["real"], ""))
    for v, lab, n in (("baseline", "QD-DETR + round-2 pipeline", "3"), ("full", "SG-QD-DETR + round-2 pipeline", "3"),
                      ("mix", "4 original model families + round-2 pipeline", None),
                      ("mix_pt", "Pre-trained families + round-2 pipeline", None),
                      ("mix_all", "All model families + round-2 pipeline", None)):
        if v in S2:
            rows.append((lab, str(S2[v].get("n_models", n)), S2[v]["test"], S2[v]["real"], ""))
    for v in Z:
        rows.append((f"{'SG-QD-DETR' if v == 'full' else v} + round-2 + zoom-in second pass", "3", Z[v]["test"], Z[v]["real"], ""))
    F = _load("results/postproc/final.json")
    if F:
        rows.append((f"<b>Final: {F['n_models']}-model ensemble + saliency proposals" + (" + learned re-ranker" if F["learned"] else "")
                     + "</b>", str(F["n_models"]), F["test"], F["real"], "ours"))
    rows.append(("<i>Single trained models (mean over seeds), new ideas:</i>", "", None, None, "sep"))
    for v in ("baseline_sq", "full_iou", "full_sq", "full_sq_iou", "full_aug", "full_sq_iou_aug", "full_pt", "full_sq_iou_pt", "full_sq_pt", "full_sq_iou_aug_pt"):
        lab = NAMES[v]
        if v in tab:
            m = tab[v]
            rows.append((lab + f" <span class=sd>single model, {m['n']} seeds</span>", "1",
                         {k: m[k][0] for k in ("R1@0.5", "R1@0.7", "mAP")}, {k: m["real"][k][0] for k in ("R1@0.5", "R1@0.7")}, ""))
    r = ["<table><thead><tr><th>System</th><th>Models run</th><th>R1@0.5</th><th>R1@0.7</th><th>mAP</th>"
         "<th>Real audio R1@0.5</th><th>Real audio R1@0.7</th></tr></thead><tbody>"]
    for lab, n, t, re_, cls in rows:
        if t is None:
            r.append(f"<tr><td colspan=7>{lab}</td></tr>")
            continue
        rr = f"<td>{re_['R1@0.5']:.0f}</td><td>{re_['R1@0.7']:.0f}</td>" if re_ else "<td>-</td><td>-</td>"
        r.append(f"<tr class='{cls}'><td>{lab}</td><td>{n}</td><td>{t['R1@0.5']:.1f}</td><td>{t['R1@0.7']:.1f}</td><td>{t['mAP']:.1f}</td>{rr}</tr>")
    return "".join(r) + "</tbody></table>"


# ------------------------------------------------------------------ architecture diagram
# ===== DIAGRAM: architecture figure =====
ARCH = """
<svg viewBox="0 0 760 300" class="chart arch" role="img" aria-label="model diagram">
 <defs><marker id=ah viewBox="0 0 10 10" refX=9 refY=5 markerWidth=7 markerHeight=7 orient=auto-start-reverse>
  <path d="M0,0 L10,5 L0,10 z" class=arrowhead /></marker></defs>
 <g class=box><rect x=10 y=40 width=120 height=46 rx=6 /><text x=70 y=60 text-anchor=middle>Audio, 1 s windows</text><text x=70 y=76 text-anchor=middle class=small>CLAP embeddings</text></g>
 <g class=box><rect x=10 y=200 width=120 height=46 rx=6 /><text x=70 y=220 text-anchor=middle>Question</text><text x=70 y=236 text-anchor=middle class=small>CLAP text tokens</text></g>
 <g class="box new"><rect x=170 y=95 width=150 height=96 rx=6 /><text x=245 y=115 text-anchor=middle>Text-to-audio</text><text x=245 y=131 text-anchor=middle>cross-attention</text>
  <text x=245 y=152 text-anchor=middle class=small>(3) null token, relevance</text><text x=245 y=166 text-anchor=middle class=small>gate, temporal conv</text></g>
 <g class=box><rect x=355 y=95 width=110 height=96 rx=6 /><text x=410 y=135 text-anchor=middle>Encoder</text><text x=410 y=151 text-anchor=middle class=small>self-attention</text></g>
 <g class="box sal"><rect x=500 y=20 width=140 height=56 rx=6 /><text x=570 y=43 text-anchor=middle>Saliency per second</text><text x=570 y=60 text-anchor=middle class=small>"how relevant is this second?"</text></g>
 <g class="box new"><rect x=500 y=140 width=140 height=96 rx=6 /><text x=570 y=160 text-anchor=middle>Decoder</text><text x=570 y=176 text-anchor=middle class=small>10 moment queries</text>
  <text x=570 y=198 text-anchor=middle class=small>(2) heads tuned by the</text><text x=570 y=212 text-anchor=middle class=small>saliency mass of each guess</text></g>
 <g class=box><rect x=670 y=160 width=80 height=56 rx=6 /><text x=710 y=183 text-anchor=middle>Moments</text><text x=710 y=199 text-anchor=middle class=small>start, end, score</text></g>
 <path d="M130,63 C150,63 150,120 170,120" class=edge marker-end="url(#ah)" /><path d="M130,223 C150,223 150,170 170,170" class=edge marker-end="url(#ah)" />
 <path d="M320,143 L355,143" class=edge marker-end="url(#ah)" /><path d="M465,125 C485,125 480,48 500,48" class=edge marker-end="url(#ah)" />
 <path d="M465,165 L500,180" class=edge marker-end="url(#ah)" /><path d="M640,188 L670,188" class=edge marker-end="url(#ah)" />
 <path d="M548,76 L548,140" class="edge hot" marker-end="url(#ah)" /><path d="M600,140 L600,76" class="edge hot" marker-end="url(#ah)" />
 <text x=540 y=112 text-anchor=end class="small hotlab">(1a) saliency guides attention</text><text x=608 y=112 class="small hotlab">(1b) spans re-scored by saliency</text>
 <text x=245 y=262 text-anchor=middle class="small dim">+ optional CLAP prior: zero-shot text-audio similarity added to saliency</text>
 <text x=570 y=262 text-anchor=middle class="small hotlab">(4) +5 queries seeded at the strongest saliency bumps</text>
 <text x=570 y=278 text-anchor=middle class="small hotlab">(5) confidence trained to predict IoU</text>
</svg>"""

# ------------------------------------------------------------------ assemble
b, f = tab.get("baseline"), tab.get("full")
fc = tab.get("full_clap")
# best single model = highest mean val mAP among full-model variants with >= 2 finished seeds (chosen on val, not test)
cands = {v: m for v, m in tab.items() if v.startswith("full") and v != "full_detach" and m["n"] >= 2}
best_v = max(cands, key=lambda v: cands[v]["val_mAP"])
best, best_name = tab[best_v], NAMES[best_v]
gain7 = best["R1@0.7"][0] - b["R1@0.7"][0]
gain5 = best["R1@0.5"][0] - b["R1@0.5"][0]
gainm = best["mAP"][0] - b["mAP"][0]
n_params_add = (f["params_M"] - b["params_M"]) * 1e3

kpis = f"""
<div class=kpis>
 <div class=kpi><div class=kl>{best_name} · R1@0.7</div><div class=kv>{best['R1@0.7'][0]:.1f}</div><div class=ks>baseline {b['R1@0.7'][0]:.1f} · official {off['R1@0.7']:.1f}</div></div>
 <div class=kpi><div class=kl>{best_name} · R1@0.5</div><div class=kv>{best['R1@0.5'][0]:.1f}</div><div class=ks>baseline {b['R1@0.5'][0]:.1f} · official {off['R1@0.5']:.1f}</div></div>
 <div class=kpi><div class=kl>{best_name} · mAP</div><div class=kv>{best['mAP'][0]:.1f}</div><div class=ks>baseline {b['mAP'][0]:.1f} · official {off['mAP']:.1f}</div></div>
 <div class=kpi><div class=kl>Extra parameters</div><div class=kv>+{n_params_add:.0f}K</div><div class=ks>{100*n_params_add/1e3/b['params_M']:.1f}% of 7.1M; still one forward pass per question</div></div>
</div>"""

# ===== FILL THE TEMPLATE: put tables, charts and text into report_template.html -> report.html =====
N = lambda k, default="": NOTES.get(k, default)
html = open(os.path.join(os.path.dirname(__file__), "report_template.html")).read()
for k, v in {"KPIS": kpis, "CHART_MAIN": chart_main, "CHART_DELTA": chart_delta, "MAIN_TABLE": main_table(),
             "REAL_TABLE": real_table(), "SIG_TABLE": sig_table(), "POSTPROC_TABLE": postproc_table(), "ROUND2_TABLE": round2_table(), "ARCH": ARCH,
             "SPEED": "still a single forward pass per question (runs were timed on different machines, so we do not quote milliseconds)", "NSEEDS": str(min(tab[v]["n"] for v in ("baseline", "full"))),
             "GAIN7": f"{gain7:+.1f}", "GAIN5": f"{gain5:+.1f}", "GAINM": f"{gainm:+.1f}", "BEST": best_name,
             "ZS7": f"{zs['test']['R1@0.7']:.1f}", "ZS5": f"{zs['test']['R1@0.5']:.1f}", "OFF7": f"{off['R1@0.7']:.1f}",
             **{f"NOTE_{k.upper()}": v for k, v in NOTES.items()}}.items():
    html = html.replace("{{" + k + "}}", v)
open("report.html", "w").write(html)
print("report.html written", len(html))
