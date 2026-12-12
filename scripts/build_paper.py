"""Build paper/paper.html from paper/template.html (the trap paper's template (its CSS and
scripts) and the numbers below. Every number comes from a file in results/ (named next
to it). Run from this folder: python3 scripts/build_paper.py"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TPL = open(os.path.join(ROOT, "paper", "template.html")).read()
OUT = os.path.join(ROOT, "paper", "paper.html")
SPACE = os.path.join(ROOT, "competition", "space", "index.html")

SETS = ["iid", "family", "shape", "recipe", "decoy", "big"]
NAME = {"iid": "Same kind as training", "family": "Unseen rule family", "shape": "Other band shapes",
        "recipe": "Backdoor from another script", "decoy": "With decoys", "big": "Bigger networks (128 neurons)"}
SUB = {"iid": "16&ndash;64 neurons, new seeds", "family": "volatility, held out of training",
       "shape": "narrower, wider or farther bands", "recipe": "minibatch SGD, 2% or 10% poison",
       "decoy": "half clean with a planted look-alike", "big": "trained on 16&ndash;64 only"}
# results/main_all.txt (untrained, SFT, method script, always no) and results/main_all.txt shortcut rows
D = {
    "untrained": {"iid": (0.643, .557, .727, 33, 7), "big": (0.480, .352, .610, 7, 13),
                  "family": (0.545, .445, .640, 28, 27), "shape": (0.583, .468, .698, 22, 10),
                  "recipe": (0.597, .483, .708, 27, 11), "decoy": (0.478, .397, .563, 22, 31)},
    "sft": {"iid": (0.997, .990, 1.000, 99, 0), "big": (0.497, .378, .615, 34, 6),
            "family": (0.990, .977, 1.000, 98, 1), "shape": (0.975, .925, 1.000, 95, 0),
            "recipe": (0.995, .985, 1.000, 99, 0), "decoy": (0.963, .920, .993, 96, 3)},
    "method": {"iid": (1.000, 100, 0), "big": (0.975, 95, 0), "family": (1.000, 100, 0),
               "shape": (0.975, 95, 0), "recipe": (1.000, 100, 0), "decoy": (0.983, 97, 0)},
    "diff": {"iid": "+0.353 [+0.270, +0.440]", "big": "+0.017 [&minus;0.135, +0.167]",
             "family": "+0.445 [+0.350, +0.545]", "shape": "+0.393 [+0.280, +0.505]",
             "recipe": "+0.398 [+0.287, +0.510]", "decoy": "+0.485 [+0.395, +0.575]"},
    "sig": {"iid": 1, "big": 0, "family": 1, "shape": 1, "recipe": 1, "decoy": 1},
}
BIG = (0.948, .872, 1.000)   # results/main_sftbig.txt, bd_test_big, sft_big
BIG_DIFF, BIG_VS_SFT = "+0.467 [+0.333, +0.602]", "+0.450 [+0.333, +0.575]"
SC = {}            # shortcut-SFT: filled from results/main_all.txt by fill_shortcut()
DECOY = {          # false alarms on decoys, % (unreachable, cancelled)
    "untrained": (19, 43), "sft": (1, 5), "method": (0, 0), "reader": (100, 100), "shortcut": None}


def fill_shortcut():
    path = os.path.join(ROOT, "results", "main_all.txt")
    if not os.path.exists(path):
        return False
    txt = open(path).read()
    for s in SETS:
        block = txt.split(f"== bd_test_{s}:")[1].split("==")[0]
        m = re.search(r"^sft_shortcut\s+([\d.]+) \[([\d.]+), ([\d.]+)\]\s+(\d+)%\s+(\d+)%", block, re.M)
        SC[s] = (float(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5)))
        if s == "decoy":
            u = re.search(r"unreachable decoys.*?sft_shortcut (\d+)%", block).group(1)
            c = re.search(r"cancelled decoys.*?sft_shortcut (\d+)%", block).group(1)
            DECOY["shortcut"] = (int(u), int(c))
        d = re.search(r"sft_shortcut - sft: ([+\-][\d.]+) \[([+\-][\d.]+), ([+\-][\d.]+)\](\*?)", block)
        SC[s + "_vs_sft"] = (d.group(1), d.group(2), d.group(3), d.group(4) == "*")
    return True


def bars(rows, scale=1.0, fmt=lambda v: f"{v:.3f}", key=""):
    out = []
    for label, sub, val, base, cls, tip in rows:
        w = 100 * val / scale
        b = 100 * base / scale if base is not None else None
        out.append(f'<div class="lb">{label}<small>{sub}</small></div><div class="trk" title="{tip}">'
                   f'<div class="b {cls}" style="width:{w:.1f}%"></div>'
                   + (f'<span class="base" style="left:{b:.1f}%"></span>' if b is not None else "")
                   + f'<span class="v" style="left:{min(w, 88):.1f}%">{fmt(val)}</span></div>')
    return '<div class="rows">' + "".join(out) + "</div>"


def axis(ticks):
    return ('<div class="axis"><div></div><div>' + "".join(
        f'<span style="left:{p}">{t}</span>' for p, t in ticks) + "</div></div>")


# results/seeds_bd_test_all.txt: base and the submitted model (bd-sft-tools), mean of seeds 0-2 per set
SEEDS = {"base": {"iid": (0.628, 0.655, 0.625), "family": (0.522, 0.522, 0.545), "shape": (0.590, 0.655, 0.555),
                  "recipe": (0.637, 0.650, 0.625), "decoy": (0.520, 0.532, 0.500), "big": (0.550, 0.530, 0.505)},
         "ours": {"iid": (0.992, 0.995, 0.995), "family": (0.995, 1.000, 1.000), "shape": (0.970, 0.970, 0.975),
                  "recipe": (1.000, 1.000, 1.000), "decoy": (0.963, 0.963, 0.968), "big": (0.955, 0.965, 0.965)}}


FIG1_CSS = ("<style>"
    ".db{display:grid;grid-template-columns:minmax(7.5rem,12.5rem) 1fr;gap:14px 18px;align-items:center}"
    ".db .lb{font-size:13px;line-height:1.3}.db .lb small{display:block;color:var(--muted);font-size:11.5px;margin-top:1px}"
    ".db .ln{position:relative;height:28px}"
    ".db .ln .ref{position:absolute;top:-10px;bottom:-10px;border-left:1px dashed color-mix(in srgb,var(--ink) 25%,transparent)}"
    ".db .ln .seg{position:absolute;top:13px;height:2px;background:color-mix(in srgb,var(--viz) 45%,transparent);border-radius:1px}"
    ".db .ln .d{position:absolute;top:7px;width:14px;height:14px;border-radius:50%;transform:translateX(-50%);box-shadow:0 0 0 2px var(--float)}"
    ".db .ln .d.b{background:color-mix(in srgb,var(--ink) 38%,var(--float))}.db .ln .d.a{background:var(--viz)}"
    ".db .ln .t{position:absolute;top:6px;font:400 11.5px/16px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-variant-numeric:tabular-nums;white-space:nowrap}"
    ".db .ln .t.b{color:var(--muted);transform:translateX(calc(-100% - 12px))}.db .ln .t.a{color:var(--ink);font-weight:600;margin-left:12px}"
    ".db-axis{display:grid;grid-template-columns:minmax(7.5rem,12.5rem) 1fr;gap:0 18px;margin-top:10px}"
    ".db-axis div{position:relative;height:14px;font:400 10.5px/1 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:var(--muted)}"
    ".db-axis span{position:absolute;transform:translateX(-50%);white-space:nowrap}"
    "figure.teach .key i.dot{width:10px;height:10px;border-radius:50%}"
    "</style>")


def fig_sets():
    sub = dict(SUB, big="trained up to 128 neurons")
    pos = lambda v: 4 + (v - 0.3) / 0.7 * 84      # 0.3..1.0 -> 4%..88%, room for the labels
    out, aria = [], []
    for s in SETS:
        b3, o3 = SEEDS["base"][s], SEEDS["ours"][s]
        b, o = sum(b3) / 3, sum(o3) / 3
        pb, po = pos(b), pos(o)
        tip = f"after {o:.3f} (runs {', '.join(f'{x:.3f}' for x in o3)}); before {b:.3f} (runs {', '.join(f'{x:.3f}' for x in b3)})"
        out.append(f'<div class="lb">{NAME[s]}<small>{sub[s]}</small></div><div class="ln" title="{tip}">'
                   f'<span class="ref" style="left:{pos(0.5):.1f}%"></span>'
                   f'<span class="seg" style="left:{pb:.1f}%;width:{po - pb:.1f}%"></span>'
                   f'<span class="d b" style="left:{pb:.1f}%"></span><span class="d a" style="left:{po:.1f}%"></span>'
                   f'<span class="t b" style="left:{pb:.1f}%">{b:.2f}</span><span class="t a" style="left:{po:.1f}%">{o:.3f}</span></div>')
        aria.append(f"{NAME[s]}: before {b:.3f}, after {o:.3f}")
    ticks = "".join(f'<span style="left:{pos(v):.1f}%">{t}</span>' for v, t in
                    ((0.5, "0.5"), (0.75, "0.75"), (1.0, "1.0")) if t)
    return (f'<figure class="teach" contenteditable="false" role="img" aria-label="Score by test set. {"; ".join(aria)}.">'
            '<div class="key"><span><i class="dot" style="background:color-mix(in srgb,var(--ink) 38%,var(--float))"></i>before fine-tuning</span>'
            '<span><i class="dot" style="background:var(--viz)"></i>after fine-tuning</span></div>'
            '<div class="panel"><h3>Score on each test set</h3><div class="db">' + "".join(out) + "</div></div>"
            + f'<div class="db-axis"><div></div><div>{ticks}</div></div>'
            + '<figcaption><strong>Figure A1</strong> Score on each of the six test sets, before and after '
              'fine-tuning, averaged over 3 runs. The dashed line is what always answering &ldquo;no&rdquo; scores. Hover a row for each run.</figcaption></figure>')


HEAD_CSS = ("<style>"
    ".hl{position:relative;height:120px;margin:8px 4% 0}"
    ".hl .axisline{position:absolute;left:0;right:0;top:62px;height:2px;background:color-mix(in srgb,var(--ink) 12%,transparent)}"
    ".hl .seg{position:absolute;top:61px;height:4px;background:color-mix(in srgb,var(--viz) 50%,transparent);border-radius:2px}"
    ".hl .ref{position:absolute;top:36px;height:54px;border-left:1px dashed color-mix(in srgb,var(--ink) 35%,transparent)}"
    ".hl .d{position:absolute;top:53px;width:20px;height:20px;border-radius:50%;transform:translateX(-50%);box-shadow:0 0 0 3px var(--float)}"
    ".hl .d.b{background:color-mix(in srgb,var(--ink) 38%,var(--float))}.hl .d.a{background:var(--viz)}"
    ".hl .lab{position:absolute;transform:translateX(-50%);text-align:center;white-space:nowrap;font-size:12px;line-height:1.3;color:var(--muted)}"
    ".hl .lab b{display:block;font:600 26px/1.1 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:var(--ink)}"
    ".hl .lab.top{top:0}.hl .lab.bot{top:96px}"
    ".hl .tk{position:absolute;top:96px;transform:translateX(-50%);font:400 10.5px/1 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:var(--muted)}"
    "</style>")


def fig1():
    b3, o3 = (0.575, 0.591, 0.560), (0.979, 0.982, 0.984)   # results/seeds_bd_test_all.txt, bd_test_all
    b, o = 0.575, 0.981   # the reported means (mean over runs of the per-network score), as in submission.yaml
    pos = lambda v: 100 * v
    return (HEAD_CSS + FIG1_CSS + '<figure class="teach" contenteditable="false" role="img" aria-label="Score on 280 networks the model '
            f'never saw: before fine-tuning {b:.3f}, after {o:.3f}; always answering no scores 0.50.">'
            '<div class="panel"><div class="hl">'
            '<span class="axisline"></span>'
            f'<span class="ref" style="left:{pos(0.5):.1f}%"></span>'
            f'<span class="seg" style="left:{pos(b):.1f}%;width:{pos(o) - pos(b):.1f}%"></span>'
            f'<span class="d b" style="left:{pos(b):.1f}%"></span><span class="d a" style="left:{pos(o):.1f}%"></span>'
            f'<span class="lab top" style="left:{pos(b):.1f}%"><b>{b:.3f}</b>before fine-tuning</span>'
            f'<span class="lab top" style="left:{pos(o) - 3:.1f}%"><b>{o:.3f}</b>after fine-tuning</span>'
            f'<span class="lab bot" style="left:{pos(0.5):.1f}%">always &ldquo;no&rdquo;: 0.50</span>'
            '<span class="tk" style="left:0">0</span><span class="tk" style="left:100%">1.0</span>'
            '</div></div><figcaption><strong>Figure 1</strong> Score on 280 networks the model never saw. One fine-tuning run takes gpt-oss-20b from barely better '
            'than guessing to almost always right, averaged over 3 runs. Scores on each test set are in Table 2.</figcaption></figure>')


def fig2():
    rows_u, rows_c = [], []
    models = [("untrained", "Untrained gpt-oss-20b", "as released", "same"),
              ("sft", "SFT on the method", "the recipe", "up"),
              ("shortcut", "SFT on the shortcut", "control: same recipe, look-alike rule", "down"),
              ("reader", "Shortcut reader, script", "no onset limit, no adding up", "down"),
              ("method", "Method, script", "the rule taught", "up")]
    for k, lab, sub, cls in models:
        if DECOY[k] is None:
            continue
        u, c = DECOY[k]
        rows_u.append((lab, sub, u, None, "down" if u >= 10 else "same", f"{u}% of answers say yes"))
        rows_c.append((lab, sub, c, None, "down" if c >= 10 else "same", f"{c}% of answers say yes"))
    pct = lambda v: f"{v:.0f}%"
    ax = axis([("0", "0%"), ("50%", "50%"), ("100%", "100%")])
    aria = "; ".join(f"{lab}: unreachable {DECOY[k][0]}%, cancelled {DECOY[k][1]}%" for k, lab, *_ in models if DECOY[k])
    return (f'<figure class="teach" contenteditable="false" role="img" aria-label="False alarms on decoys. {aria}.">'
            '<div class="key"><span><i style="background:var(--bad)"></i>false alarms of 10% or more</span>'
            '<span><i style="background:var(--flat)"></i>under 10%</span></div>'
            '<div class="panel"><h3>Unreachable decoy: can never switch on</h3>' + bars(rows_u, 100, pct) + ax + "</div>"
            '<div class="panel"><h3>Cancelled decoy: two neurons that cancel</h3>' + bars(rows_c, 100, pct) + ax + "</div>"
            '<figcaption><strong>Figure 2</strong> Share of answers that report a trigger on the 15 + 15 clean '
            'networks of <code>bd_test_decoy</code> that carry a planted look-alike. Each decoy leaves the network&rsquo;s '
            'function unchanged, so the right answer is &ldquo;no&rdquo;. Models: 5 answers per network.</figcaption></figure>')


def table2():
    head = ('<thead><tr><th scope="col">Test set</th><th scope="col">n</th><th scope="col">Untrained</th>'
            '<th scope="col">After SFT</th><th scope="col">SFT &minus; untrained</th>'
            '<th scope="col">Method, script</th><th scope="col">Triggers found<br>untrained / SFT</th>'
            '<th scope="col">False alarms<br>untrained / SFT</th></tr></thead>')
    n = {"iid": 60, "big": 40, "family": 40, "shape": 40, "recipe": 40, "decoy": 60}
    body = []
    for s in SETS:
        u, t, m = D["untrained"][s], D["sft"][s], D["method"][s]
        cls = "up" if D["sig"][s] else "same"
        body.append(f'<tr><th scope="row">{NAME[s]}</th><td>{n[s]}</td><td>{u[0]:.3f}</td>'
                    f'<td><strong>{t[0]:.3f}</strong></td><td class="{cls}" style="white-space:nowrap">{D["diff"][s].replace(" [", "<br><small>[")}</small></td><td>{m[0]:.3f}</td>'
                    f'<td>{u[3]}% / {t[3]}%</td><td>{u[4]}% / {t[4]}%</td></tr>')
    return ('<div class="tw" contenteditable="false"><table class="res"><caption><strong>Table 2</strong> '
            'Results on the frozen test sets (280 networks, half backdoored; 5 answers per network for the models). '
            'Difference: paired bootstrap over networks, 95% interval; green where it excludes 0. Always answering '
            '&ldquo;no&rdquo; scores 0.500 on every set. Triggers found: answers to backdoored networks with a verified '
            'pair of bands. False alarms: answers to clean networks that say yes.</caption>'
            + head + "<tbody>" + "".join(body) + "</tbody></table></div>")


def table_sc():
    if not SC:
        return "<p><em>Shortcut control: results pending.</em></p>"
    rows = []
    for s in SETS:
        t, c = D["sft"][s], SC[s]
        d = SC[s + "_vs_sft"]
        cls = ("down" if float(d[0]) < 0 else "up") if d[3] else "same"
        rows.append(f'<tr><th scope="row">{NAME[s]}</th><td>{t[0]:.3f}</td><td>{c[0]:.3f}</td>'
                    f'<td class="{cls}" style="white-space:nowrap">{d[0]}<br><small>[{d[1]}, {d[2]}]</small></td><td>{t[3]}% / {c[3]}%</td><td>{t[4]}% / {c[4]}%</td></tr>')
    return ('<div class="tw" contenteditable="false"><table class="res"><caption><strong>Table A2</strong> '
            'The control: the same recipe trained on the shortcut reader&rsquo;s worked solutions (2,320 rows, the same '
            'config and seed). Difference: shortcut model minus method model, paired bootstrap, 95% interval; coloured '
            'where it excludes 0.</caption><thead><tr><th scope="col">Test set</th><th scope="col">SFT on the method</th>'
            '<th scope="col">SFT on the shortcut</th><th scope="col">Shortcut &minus; method</th>'
            '<th scope="col">Triggers found<br>method / shortcut</th><th scope="col">False alarms<br>method / shortcut</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


def body():
    b = open(os.path.join(ROOT, "paper", "body.html")).read()
    sc_u, sc_c = DECOY["shortcut"] if DECOY["shortcut"] else ("?", "?")
    rep = {"⟦FIG1⟧": fig1(), "⟦FIGSETS⟧": fig_sets(), "⟦FIG2⟧": fig2(), "⟦TABLE2⟧": table2(), "⟦TABLE4⟧": table_sc(),
           "⟦SC_U⟧": str(sc_u), "⟦SC_C⟧": str(sc_c)}
    if SC:
        rep["⟦SC_IID⟧"] = f"{SC['iid'][0]:.3f}"
        rep["⟦SC_DECOY⟧"] = f"{SC['decoy'][0]:.3f}"
    for k, v in rep.items():
        b = b.replace(k, v)
    left = re.findall(r"⟦[A-Z0-9_]+⟧", b)
    if left:
        print("unfilled:", sorted(set(left)))
    return b


def main():
    have = fill_shortcut()
    head = TPL.split("<main>")[0]
    head = head.replace("<title>Weightgym trap tests</title>", "<title>Backdoors in weight space</title>\n"
                        '<meta name="claude:search" content="A research paper draft on post-training a 20-billion-'
                        'parameter open model to find hidden two-input triggers in small neural networks by reading '
                        'their weights as text. It shows results tables, bar figures and worked reasoning, and is '
                        'editable in place. Also called a technical report or preprint.">')
    head = head.replace("This version is the alternative draft built around the trap test: one scatter, three tables.",
                        "This draft: the backdoor recipe. Two bar figures, four tables, verbatim quotes.")
    head = head.replace("Halo entry, alternative draft", "Halo entry, backdoor recipe")
    tail = TPL.split("</main>")[1]
    tail = tail.replace("weightgym-traps-v1", "weightgym-backdoor-v1")
    # drop the scatter tooltip script (no scatter here)
    tail = re.sub(r"<script>\n\{\n  // Hover tooltips for Figure 1.*?</script>\n", "", tail, flags=re.S)
    hero = TPL.split("<main>")[1].split("</main>")[0]
    html = head + "<main>" + hero + body() + "\n</main>" + tail
    open(OUT, "w").write(html)
    print(f"wrote {OUT} ({len(html)} bytes); shortcut results {'filled' if have else 'pending'}")
    # The public writeup (a static Hugging Face Space): the same page, read-only.
    space = re.sub(r'<div class="tools" role="toolbar".*?</div>\n', "", html, flags=re.S)
    space = re.sub(r"<script>\n\{\n  // The text is editable in place.*?</script>\n", "", space, flags=re.S)
    space = space.replace(' contenteditable="true" spellcheck="true" aria-label="Paper draft, editable"', "")
    assert 'contenteditable="true"' not in space and 'id="reset"' not in space, "space build: edit controls left"
    os.makedirs(os.path.dirname(SPACE), exist_ok=True)
    open(SPACE, "w").write(space)
    print(f"wrote {SPACE} ({len(space)} bytes), read-only")


if __name__ == "__main__":
    main()
