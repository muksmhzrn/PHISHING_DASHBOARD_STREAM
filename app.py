"""
Phishing email detection under adversarial attack: results dashboard (v3).

Thesis: Random Forest (TF-IDF) vs BERT-base vs RoBERTa-base on Enron + Nazario emails, attacked with a
BERT-Attack-style word-substitution attack, defended with adversarial training, and checked for reliability.

Run:   streamlit run app.py
Data:  reads the outputs of notebooks 01-14 from an `email_datasets` folder:
       results/*.csv, results/attack/, results/reliability/, results/figures/, test.csv,
       and (optional, for the live demo) models/rf_best.joblib and models/rf_adv.joblib.
"""
import html
import json
import os
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Phishing Detection under Adversarial Attack", page_icon="🛡️", layout="wide")

# ----------------------------------------------------------------------------- look
st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; max-width: 1350px;}
  h1 {font-size: 1.9rem !important; font-weight: 650 !important; letter-spacing: -0.01em;}
  h2, h3 {font-weight: 600 !important;}
  [data-testid="stMetric"] {background: rgba(128,128,128,0.08); border: 1px solid rgba(128,128,128,0.28); border-radius: 8px; padding: 10px 14px;}
  [data-testid="stMetricLabel"] p {font-size: 0.82rem; opacity: 0.8;}
  [data-testid="stSidebar"] [role="radiogroup"] label {padding: 3px 0;}
  .sub {opacity: 0.75; font-size: 0.95rem; margin-top: -0.6rem; margin-bottom: 1rem;}
</style>""", unsafe_allow_html=True)

MODELS = ["Random Forest", "BERT-base", "RoBERTa-base"]
TAG = {"Random Forest": "rf", "BERT-base": "bert", "RoBERTa-base": "roberta"}
MCOL = ["#3A7D44", "#1F5A96", "#6A4C93"]                         # one colour per model, used everywhere
C_CLEAN, C_ATT, C_DEF, C_ALT = "#9AA3AE", "#C0392B", "#1F5A96", "#D98C3A"

# ----------------------------------------------------------------------------- data location
HERE = Path(__file__).resolve().parent
CAND = [os.environ.get("THESIS_DATA", ""), str(HERE / "email_datasets"), "email_datasets", "../email_datasets",
        "/content/drive/MyDrive/email_datasets"]
default = next((d for d in CAND if d and Path(d, "results").exists()), "email_datasets")
st.sidebar.markdown("### Phishing Detection under Adversarial Attack")
st.sidebar.caption("Random Forest · BERT · RoBERTa  |  Enron + Nazario, 10,506 emails")

PAGES = ["1. Overview", "2. Data", "3. Clean performance (Table 1)", "4. Attack (Table 2)",
         "5. Defence (Table 3)", "6. Defence checks", "7. Reliability (Table 4)", "8. Model comparison",
         "9. Attack explorer", "10. Live demo", "11. All figures"]
page = st.sidebar.radio("Section", PAGES, label_visibility="collapsed",
                        index=PAGES.index(os.environ["APP_TEST_PAGE"]) if os.environ.get("APP_TEST_PAGE") in PAGES else 0)
st.sidebar.divider()
DATA = Path(st.sidebar.text_input("Data folder (email_datasets)", default))
RES, ATT, REL, FIG, MOD = DATA / "results", DATA / "results" / "attack", DATA / "results" / "reliability", \
    DATA / "results" / "figures", DATA / "models"
if not RES.exists():
    st.error(f"Folder not found: `{RES}`. Enter the path to your `email_datasets` folder in the sidebar.")
    st.stop()


@st.cache_data
def load(path: str):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


F = {"t1": RES / "table1_baseline_results.csv", "ci": RES / "test_confidence_intervals.csv",
     "mc1": RES / "mcnemar_baseline.csv", "t2": RES / "table2_robustness.csv", "t2b": RES / "table2b_attack_quality.csv",
     "mc2": RES / "mcnemar_adversarial.csv", "ex": RES / "table2_attack_examples.csv", "t3": RES / "table3_defence.csv",
     "mc3": RES / "mcnemar_defence.csv", "t3b": RES / "table3b_attack_quality.csv", "t3c": RES / "table3c_asr_by_length.csv",
     "t3d": RES / "table3d_shortcut_check.csv", "t3dv": RES / "table3d_shortcut_verdict.csv",
     "t3e": RES / "table3e_transfer.csv", "tok": RES / "token_length_stats.csv", "topw": RES / "rf_top_words.csv",
     "t4a": REL / "table4a_overfitting.csv", "t4": REL / "table4_reliability_summary.csv",
     "cvrf": REL / "table4c_cv_rf.csv", "cvtf": REL / "table4c_cv_transformers.csv",
     "lcrf": REL / "table4b_learning_curve_rf.csv", "lctf": REL / "table4b_learning_curve_transformers.csv"}
T = {k: load(str(v)) for k, v in F.items()}


# ----------------------------------------------------------------------------- helpers
def header(title, sub):
    st.title(title)
    st.markdown(f"<div class='sub'>{sub}</div>", unsafe_allow_html=True)


def have(*keys):
    missing = [F[k].name for k in keys if T[k] is None]
    if missing:
        st.info("Not found: " + ", ".join(f"`{m}`" for m in missing))
    return not missing


def pfmt(df):
    d = df.copy()
    for c in d.columns:
        lc = c.lower()
        if (lc.startswith("p-value") or lc.startswith("p (") or lc.startswith("mcnemar p")) and pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].map(lambda v: f"{v:.3g}")
    return d


def show(df, name=None):
    st.dataframe(df, hide_index=True, width="stretch")
    if name:
        st.download_button("Download CSV", df.to_csv(index=False).encode(), file_name=name, mime="text/csv", key=f"dl_{name}")


def style(ch):
    return (ch.configure_view(strokeWidth=0)
              .configure_axis(labelFontSize=12, titleFontSize=12, gridColor="rgba(128,128,128,0.22)", domainColor="#8A929C", tickColor="#8A929C")
              .configure_title(fontSize=14, anchor="start", fontWeight=600, offset=10)
              .configure_legend(labelFontSize=12, titleFontSize=12, orient="bottom", labelLimit=320))


def plot(ch):
    st.altair_chart(style(ch), width="stretch")


def bars(df, x, y, color, title, domain, colors, fmt=".3f", ymin=None, ymax=None, height=320, xsort=None, ytitle=None):
    yscale = alt.Scale(domain=[ymin, ymax]) if ymin is not None else alt.Undefined
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=200), sort=xsort or (MODELS if x == "model" else None)),
        xOffset=alt.XOffset(f"{color}:N", sort=domain),
        y=alt.Y(f"{y}:Q", title=ytitle, scale=yscale),
        color=alt.Color(f"{color}:N", scale=alt.Scale(domain=domain, range=colors), sort=domain, legend=alt.Legend(title=None)),
        tooltip=[x, color, alt.Tooltip(f"{y}:Q", format=fmt)])
    return (base.mark_bar(clip=True) + base.mark_text(dy=-6, fontSize=11, clip=True).encode(
        text=alt.Text(f"{y}:Q", format=fmt))).properties(title=title, height=height)


def model_bars(df, y, title, fmt=".3f", ymin=None, ymax=None, height=300, ytitle=None):
    yscale = alt.Scale(domain=[ymin, ymax]) if ymin is not None else alt.Undefined
    base = alt.Chart(df).encode(
        x=alt.X("model:N", sort=MODELS, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:Q", title=ytitle, scale=yscale),
        color=alt.Color("model:N", scale=alt.Scale(domain=MODELS, range=MCOL), legend=None),
        tooltip=["model", alt.Tooltip(f"{y}:Q", format=fmt)])
    return (base.mark_bar(size=60, clip=True) + base.mark_text(dy=-7, fontSize=12, clip=True).encode(
        text=alt.Text(f"{y}:Q", format=fmt))).properties(title=title, height=height)


def pair(t, a, b, la="original", lb="adversarially trained"):
    return pd.concat([pd.DataFrame({"model": t["model"], "version": la, "v": t[a]}),
                      pd.DataFrame({"model": t["model"], "version": lb, "v": t[b]})])


def r(t, m):
    return t.set_index("model").loc[m]


def mcnemar_chart(mc, title):
    d = mc.copy()
    d["pair"] = d["model A"].str.replace("-base", "") + " vs " + d["model B"].str.replace("-base", "")
    long = pd.concat([pd.DataFrame({"pair": d["pair"], "who": "first model right only", "n": d["A right, B wrong"]}),
                      pd.DataFrame({"pair": d["pair"], "who": "second model right only", "n": d["A wrong, B right"]})])
    ch = bars(long, "pair", "n", "who", title, ["first model right only", "second model right only"], [C_ALT, C_DEF],
              fmt=".0f", xsort=list(d["pair"]), ytitle="emails")
    sig = d.assign(label=d["p (Bonferroni x3)"].map(lambda p: "p < 0.001" if p < 0.001 else f"p = {p:.2g}") + d["significant (0.05)"].map(
        lambda s: "  (significant)" if s == "yes" else "  (n.s.)"))
    return ch, sig[["pair", "label"]]


# ============================================================================= pages
try:
    if page == PAGES[0]:
        header("Phishing Detection under Adversarial Attack",
               "Three detectors are tested on clean emails, attacked with a word-substitution attack, defended with "
               "adversarial training, and attacked again.")
        if have("t1", "t3"):
            cols = st.columns(3)
            for c, m, col in zip(cols, MODELS, MCOL):
                a, b = r(T["t1"], m), r(T["t3"], m)
                c.markdown(f"<span style='color:{col};font-size:1.15rem;font-weight:650'>{m}</span>", unsafe_allow_html=True)
                x, y = c.columns(2)
                x.metric("Clean accuracy", f"{a['accuracy']:.1%}")
                y.metric("Attack success", f"{b['attack success rate % (original)']:.1f}%",
                         help="Share of attacked phishing emails that fooled the original model")
                x.metric("After defence", f"{b['attack success rate % (adv. trained)']:.1f}%",
                         delta=f"{b['attack success rate % (adv. trained)'] - b['attack success rate % (original)']:+.1f} pts",
                         delta_color="inverse", help="Attack success rate against the adversarially trained model")
                y.metric("Defended F1", f"{b['attacked macro-F1 (adv. trained)']:.3f}",
                         delta=f"{b['attacked macro-F1 gain (points)']:+.1f} pts", help="Macro-F1 under attack after adversarial training")
            t3 = T["t3"]
            st.markdown("")
            stg = ["clean", "under attack", "defended, under attack"]
            j = pd.concat([pd.DataFrame({"model": t3["model"], "stage": stg[0], "macro-F1": t3["clean macro-F1 (original)"]}),
                           pd.DataFrame({"model": t3["model"], "stage": stg[1], "macro-F1": t3["attacked macro-F1 (original)"]}),
                           pd.DataFrame({"model": t3["model"], "stage": stg[2], "macro-F1": t3["attacked macro-F1 (adv. trained)"]})])
            plot(bars(j, "model", "macro-F1", "stage", "Macro-F1 at each stage", stg, [C_CLEAN, C_ATT, C_DEF], ymin=0, ymax=1.08, height=360))
            h = pd.DataFrame([
                ["H1", "All models degrade significantly under attack; RF degrades most; RoBERTa most robust",
                 "Partly supported: all degrade significantly, but RoBERTa is least robust (65.4%) and RF most (45.5%)"],
                ["H2", "Adversarial training: ≥ 10 pts macro-F1 gain under attack, < 3 pts clean-accuracy loss",
                 "Supported for all three: +13.1 / +22.6 / +24.6 pts; clean loss ≤ 0.85 pts"]],
                columns=["", "Hypothesis", "Result"])
            st.subheader("Hypotheses")
            st.markdown("| | Hypothesis | Result |\n|---|---|---|\n" +
                        "\n".join(f"| **{a}** | {b} | {c} |" for a, b, c in h.itertuples(index=False)))

    elif page == PAGES[1]:
        header("Data", "Enron (legitimate) + Nazario (phishing); balanced, stratified 70/15/15 split; source-name leakage removed.")
        c = st.columns(4)
        for col, (lab, val) in zip(c, [("Emails", "10,506"), ("Training", "7,422"), ("Validation", "1,550"), ("Test", "1,534")]):
            col.metric(lab, val)
        if T["tok"] is not None:
            tok = T["tok"]
            a, b = st.columns([3, 2])
            with a:
                st.subheader("Email length (tokens)")
                show(tok, "token_length_stats.csv")
            with b:
                d = tok.copy()
                d["tok"] = d["tokenizer"].str.split(" ").str[0]
                plot(bars(d, "group", "% truncated", "tok", "Emails longer than 512 tokens (%)", sorted(d["tok"].unique()),
                          [C_DEF, MCOL[2]], fmt=".1f", ymin=0, ymax=max(15, d["% truncated"].max() * 1.2),
                          xsort=["all emails", "legitimate", "phishing"]))
        test = load(str(DATA / "test.csv"))
        if test is not None:
            st.subheader("Browse test emails")
            lab = st.radio("Class", ["phishing", "legitimate"], horizontal=True)
            sub = test[test["label"] == (1 if lab == "phishing" else 0)].reset_index(drop=True)
            i = st.slider("Email", 0, len(sub) - 1, 0)
            st.text_area("Text (as cleaned)", str(sub.loc[i, "text"])[:3000], height=180)

    elif page == PAGES[2]:
        header("Clean performance (Table 1)", "Test set: 1,534 unaltered emails (767 phishing, 767 legitimate).")
        if have("t1"):
            t1 = T["t1"]
            long = t1.melt(id_vars="model", value_vars=["accuracy", "macro_f1", "phishing_recall", "specificity", "mcc"],
                           var_name="metric", value_name="value")
            long["metric"] = long["metric"].replace({"macro_f1": "macro-F1", "phishing_recall": "recall", "mcc": "MCC"})
            a, b = st.columns([3, 2])
            with a:
                plot(bars(long, "metric", "value", "model", "Clean test metrics", MODELS, MCOL, ymin=0.9, ymax=1.0,
                          xsort=["accuracy", "macro-F1", "recall", "specificity", "MCC"]))
            with b:
                if T["ci"] is not None:
                    ci = T["ci"].copy()
                    ci[["lo", "hi"]] = ci["acc_95%_CI"].str.split(" to ", expand=True).astype(float)
                    pts = alt.Chart(ci).mark_point(filled=True, size=120).encode(
                        y=alt.Y("model:N", sort=MODELS, title=None),
                        x=alt.X("accuracy:Q", scale=alt.Scale(domain=[0.94, 0.995]), title="accuracy"),
                        color=alt.Color("model:N", scale=alt.Scale(domain=MODELS, range=MCOL), legend=None),
                        tooltip=["model", "accuracy", "acc_95%_CI"])
                    rule = alt.Chart(ci).mark_rule(strokeWidth=3).encode(
                        y=alt.Y("model:N", sort=MODELS), x=alt.X("lo:Q", scale=alt.Scale(domain=[0.94, 0.995])), x2="hi:Q",
                        color=alt.Color("model:N", scale=alt.Scale(domain=MODELS, range=MCOL), legend=None))
                    plot((rule + pts).properties(title="Accuracy with 95% bootstrap CI", height=300))
            st.subheader("Confusion matrices")
            cols = st.columns(3)
            for col, m, mc in zip(cols, MODELS, MCOL):
                x = r(t1, m)
                cm = pd.DataFrame({"true": ["phishing", "phishing", "legitimate", "legitimate"],
                                   "predicted": ["phishing", "legitimate", "phishing", "legitimate"],
                                   "n": [x["TP"], x["FN"], x["FP"], x["TN"]]})
                cm["correct"] = cm["true"] == cm["predicted"]
                base = alt.Chart(cm).encode(x=alt.X("predicted:N", sort=["phishing", "legitimate"], title="predicted",
                                                          axis=alt.Axis(labelAngle=0, orient="top")),
                                            y=alt.Y("true:N", sort=["phishing", "legitimate"], title="true"))
                hm = base.mark_rect().encode(color=alt.Color("correct:N", scale=alt.Scale(domain=[True, False], range=["#DCE8F5", "#F6D5D1"]),
                                                             legend=None))
                tx = base.mark_text(fontSize=20, fontWeight=600, color="#1B1F24").encode(text="n:Q")
                with col:
                    plot((hm + tx).properties(title=m, height=200))
            if T["mc1"] is not None:
                st.subheader("McNemar tests between models")
                a, b = st.columns([3, 2])
                ch, sig = mcnemar_chart(T["mc1"], "Emails only one model got right")
                with a:
                    plot(ch)
                with b:
                    show(sig.rename(columns={"label": "Bonferroni-corrected p"}))
            st.subheader("Table 1")
            show(t1, "table1_baseline_results.csv")
            c1, c2 = st.columns(2)
            with c1:
                if T["ci"] is not None:
                    st.subheader("95% confidence intervals")
                    show(T["ci"], "test_confidence_intervals.csv")
            with c2:
                if T["mc1"] is not None:
                    st.subheader("McNemar (full)")
                    show(pfmt(T["mc1"]), "mcnemar_baseline.csv")
            if T["topw"] is not None:
                st.subheader("Random Forest: most important words")
                tw = T["topw"].head(20)
                plot(alt.Chart(tw).mark_bar(color=MCOL[0]).encode(
                    y=alt.Y("word:N", sort="-x", title=None), x=alt.X("importance:Q", title="importance"),
                    tooltip=["word", alt.Tooltip("importance", format=".4f")]).properties(height=430))

    elif page == PAGES[3]:
        header("Attack (Table 2)", "BERT-Attack-style word substitution on all 767 phishing test emails, run against each "
                                   "model; at most 20% of words changed.")
        if have("t2"):
            t2 = T["t2"]
            c = st.columns(3)
            for col, m in zip(c, MODELS):
                x = r(t2, m)
                col.metric(f"{m}: attack success", f"{x['attack success rate (%)']:.1f}%",
                           delta=f"-{x['degradation (macro-F1 points)']:.1f} pts macro-F1", delta_color="normal")
            a, b = st.columns(2)
            with a:
                plot(bars(pair(t2, "clean macro-F1", "attacked macro-F1", "clean", "under attack"), "model", "v", "version",
                          "Macro-F1: clean vs under attack", ["clean", "under attack"], [C_CLEAN, C_ATT], ymin=0, ymax=1.08))
            with b:
                asr = t2[["model", "attack success rate (%)"]].copy()
                if T["t2b"] is not None:
                    asr = asr.merge(T["t2b"][["model", "ASR, meaning kept (sim >= 0.8) (%)"]], on="model")
                al = asr.melt(id_vars="model", var_name="measure", value_name="%")
                al["measure"] = al["measure"].replace({"attack success rate (%)": "all successful attacks",
                                                       "ASR, meaning kept (sim >= 0.8) (%)": "meaning kept (similarity ≥ 0.80)"})
                plot(bars(al, "model", "%", "measure", "Attack success rate (%)", ["all successful attacks", "meaning kept (similarity ≥ 0.80)"],
                          [C_ATT, C_ALT], fmt=".1f", ymin=0, ymax=80))
            if T["t2b"] is not None:
                q = T["t2b"]
                a, b, c3 = st.columns(3)
                with a:
                    plot(model_bars(q, "mean % words changed", "Words changed per success (%)", fmt=".1f", ymin=0, ymax=15))
                with b:
                    plot(model_bars(q, "mean similarity", "Meaning similarity of successes", fmt=".3f", ymin=0.7, ymax=1.0))
                with c3:
                    plot(model_bars(q, "mean queries", "Model queries per success", fmt=".0f", ymin=0, ymax=1000))
            if T["mc2"] is not None:
                st.subheader("McNemar tests between models under attack")
                a, b = st.columns([3, 2])
                ch, sig = mcnemar_chart(T["mc2"], "Attacked emails only one model got right")
                with a:
                    plot(ch)
                with b:
                    show(sig.rename(columns={"label": "Bonferroni-corrected p"}))
            st.subheader("Table 2")
            show(pfmt(t2.drop(columns=["status"], errors="ignore")), "table2_robustness.csv")
            c1, c2 = st.columns(2)
            with c1:
                if T["t2b"] is not None:
                    st.subheader("Attack quality")
                    show(T["t2b"], "table2b_attack_quality.csv")
            with c2:
                if T["mc2"] is not None:
                    st.subheader("McNemar (full)")
                    show(pfmt(T["mc2"]), "mcnemar_adversarial.csv")
            if T["ex"] is not None:
                st.subheader("Example successful attacks")
                show(T["ex"][["model", "% words changed", "similarity", "P(phishing) before", "P(phishing) after", "changes"]],
                     "table2_attack_examples.csv")

    elif page == PAGES[4]:
        header("Defence (Table 3)", "Adversarial training: 30% of training data (2,227 emails) replaced with adversarial "
                                    "phishing; each model then attacked again on the same 767 emails.")
        if have("t3"):
            t3 = T["t3"].copy()
            c = st.columns(3)
            for col, (_, x) in zip(c, t3.iterrows()):
                col.metric(f"{x['model']}: F1 gain under attack", f"{x['attacked macro-F1 gain (points)']:+.1f} pts")
                col.caption(f"Clean accuracy loss {x['clean accuracy loss (points)']:.2f} pts  ·  H2: "
                            f"{'supported' if x['H2 supported'] == 'yes' else 'not supported'}")
            dom, cl = ["original", "adversarially trained"], [C_ATT, C_DEF]
            a, b, c3 = st.columns(3)
            with a:
                plot(bars(pair(t3, "clean accuracy (original)", "clean accuracy (adv. trained)"), "model", "v", "version",
                          "Clean accuracy", dom, cl, ymin=0.9, ymax=1.0))
            with b:
                plot(bars(pair(t3, "attacked macro-F1 (original)", "attacked macro-F1 (adv. trained)"), "model", "v", "version",
                          "Macro-F1 under attack", dom, cl, ymin=0, ymax=1.08))
            with c3:
                plot(bars(pair(t3, "attack success rate % (original)", "attack success rate % (adv. trained)"), "model", "v", "version",
                          "Attack success rate (%)", dom, cl, fmt=".1f", ymin=0, ymax=80))
            for col_ci, val, thr, title, dom_x in [("gain 95% CI", "attacked macro-F1 gain (points)", 10,
                                                   "H2 test 1: macro-F1 gain under attack, 95% CI (must be ≥ 10)", [0, 30]),
                                                  ("clean loss 95% CI", "clean accuracy loss (points)", 3,
                                                   "H2 test 2: clean accuracy loss, 95% CI (must be < 3)", [-1, 4])]:
                t3[["lo", "hi"]] = t3[col_ci].str.strip("[]").str.split(",", expand=True).astype(float)
                pts = alt.Chart(t3).mark_point(filled=True, size=140).encode(
                    y=alt.Y("model:N", sort=MODELS, title=None), x=alt.X(f"{val}:Q", title="points", scale=alt.Scale(domain=dom_x)),
                    color=alt.Color("model:N", scale=alt.Scale(domain=MODELS, range=MCOL), legend=None),
                    tooltip=["model", val, col_ci])
                rule = alt.Chart(t3).mark_rule(strokeWidth=3).encode(y=alt.Y("model:N", sort=MODELS), x="lo:Q", x2="hi:Q",
                                                                      color=alt.Color("model:N", scale=alt.Scale(domain=MODELS, range=MCOL), legend=None))
                th = alt.Chart(pd.DataFrame({"x": [thr]})).mark_rule(color="#C0392B", strokeDash=[5, 4], strokeWidth=2).encode(x="x:Q")
                plot((rule + pts + th).properties(title=title, height=190))
            if T["mc3"] is not None:
                st.subheader("McNemar: original vs adversarially trained")
                show(pfmt(T["mc3"]), "mcnemar_defence.csv")
            st.subheader("Table 3")
            st.dataframe(T["t3"].set_index("model").T.astype(str), width="stretch")
            st.download_button("Download CSV", T["t3"].to_csv(index=False).encode(), "table3_defence.csv", "text/csv")

    elif page == PAGES[5]:
        header("Defence checks", "Shortcut test, transfer to other models' attacks, email length, and stricter attack measures.")
        if T["t3d"] is not None:
            st.subheader("Shortcut test: legitimate emails with 15% of words changed at random")
            d = T["t3d"].rename(columns={"false positive rate, clean legitimate (%)": "clean legitimate",
                                         "false positive rate, changed legitimate (%)": "legitimate, 15% words changed"})
            dl = d.melt(id_vars="model", value_vars=["clean legitimate", "legitimate, 15% words changed"], var_name="emails", value_name="FP (%)")
            plot(bars(dl, "model", "FP (%)", "emails", "False positive rate (%)", ["clean legitimate", "legitimate, 15% words changed"],
                      [C_CLEAN, C_ALT], fmt=".1f", xsort=list(d["model"]), ymin=0, ymax=8))
            a, b = st.columns(2)
            with a:
                show(T["t3d"], "table3d_shortcut_check.csv")
            with b:
                if T["t3dv"] is not None:
                    show(pfmt(T["t3dv"]), "table3d_shortcut_verdict.csv")
        if T["t3e"] is not None:
            st.subheader("Transfer: successful attacks against each original model, given to every model")
            a, b = st.columns([3, 2])
            with a:
                hm = alt.Chart(T["t3e"]).mark_rect().encode(
                    x=alt.X("evaluated on:N", sort=None, title=None, axis=alt.Axis(labelAngle=-25, labelLimit=220)),
                    y=alt.Y("attack made against:N", sort=MODELS, title="attacks made against"),
                    color=alt.Color("detected as phishing (%):Q", scale=alt.Scale(scheme="redyellowgreen", domain=[0, 100]),
                                    legend=alt.Legend(title="% still detected", orient="right")),
                    tooltip=list(T["t3e"].columns))
                tx = hm.mark_text(fontSize=13, fontWeight=600).encode(text=alt.Text("detected as phishing (%):Q", format=".0f"),
                                                                      color=alt.value("black"))
                plot((hm + tx).properties(height=250))
            with b:
                show(T["t3e"], "table3e_transfer.csv")
        if T["t3c"] is not None:
            st.subheader("Attack success by email length")
            d = T["t3c"].copy()
            d["family"] = d["model"].str.replace(" (adv. trained)", "", regex=False)
            d["version"] = np.where(d["model"].str.contains("adv. trained"), "adversarially trained", "original")
            ch = alt.Chart(d).mark_bar().encode(
                x=alt.X("length:N", sort=["<=100 words", "101-300 words", ">300 words"], title=None, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("version:N", sort=["original", "adversarially trained"]),
                y=alt.Y("ASR (%):Q", scale=alt.Scale(domain=[0, 100]), title="attack success (%)"),
                color=alt.Color("version:N", scale=alt.Scale(domain=["original", "adversarially trained"], range=[C_ATT, C_DEF]),
                                legend=alt.Legend(title=None)),
                tooltip=["model", "length", "attempted", "ASR (%)"]).properties(width=300, height=260)
            st.altair_chart(style(ch.facet(column=alt.Column("family:N", title=None, sort=MODELS))))
            show(d.drop(columns=["family", "version"]), "table3c_asr_by_length.csv")
        if T["t3b"] is not None:
            st.subheader("Attack success under stricter measures")
            q = T["t3b"].copy()
            meas = {"ASR (%)": "all attacks", "ASR, meaning kept (sim >= 0.8) (%)": "meaning kept",
                    "ASR if ties count as detected (%)": "RF ties as detected", "ASR on emails within 512 tokens (%)": "≤ 512 tokens"}
            ql = q.melt(id_vars="model", value_vars=list(meas), var_name="measure", value_name="%")
            ql["measure"] = ql["measure"].map(meas)
            plot(bars(ql, "model", "%", "measure", "Attack success rate (%) by measure", list(meas.values()),
                      [C_ATT, C_ALT, "#7F8C8D", "#5D6D7E"], fmt=".1f", xsort=list(q["model"]), ymin=0, ymax=75, height=340))
            show(q, "table3b_attack_quality.csv")

    elif page == PAGES[6]:
        header("Reliability (Table 4)", "Overfitting check, 5-fold cross-validation on train + validation, and learning curves "
                                        "on the untouched test set.")
        if T["t4a"] is not None:
            t = T["t4a"]
            long = t.melt(id_vars="model", value_vars=["train accuracy (clean train set)", "validation accuracy", "test accuracy"],
                          var_name="set", value_name="accuracy")
            long["set"] = long["set"].replace({"train accuracy (clean train set)": "train", "validation accuracy": "validation",
                                               "test accuracy": "test"})
            plot(bars(long, "model", "accuracy", "set", "Train vs validation vs test accuracy", ["train", "validation", "test"],
                      ["#C5CAD1", C_ALT, C_DEF], ymin=0.9, ymax=1.01, xsort=list(t["model"]), height=340))
            show(t, "table4a_overfitting.csv")
        a, b = st.columns(2)
        cvs = [d for d in [T["cvrf"], T["cvtf"]] if d is not None]
        if cvs:
            cv = pd.concat(cvs, ignore_index=True)
            with a:
                pts = alt.Chart(cv).mark_circle(size=110, opacity=0.85).encode(
                    x=alt.X("model:N", sort=MODELS, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0.94, 0.99]), title="accuracy on held-out fold"),
                    color=alt.Color("model:N", scale=alt.Scale(domain=MODELS, range=MCOL), legend=None),
                    tooltip=["model", "fold", alt.Tooltip("accuracy", format=".4f")])
                mean = alt.Chart(cv).mark_tick(thickness=3, size=45, color="#D98C3A").encode(x=alt.X("model:N", sort=MODELS), y="mean(accuracy):Q")
                plot((pts + mean).properties(title="5-fold cross-validation (dots = folds, orange bar = mean)", height=330))
        lcs = [d for d in [T["lcrf"], T["lctf"]] if d is not None]
        if lcs:
            lc = pd.concat(lcs, ignore_index=True).sort_values(["model", "train emails"])
            with b:
                plot(alt.Chart(lc).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2.5).encode(
                    x=alt.X("train emails:Q", title="training emails"),
                    y=alt.Y("test accuracy:Q", scale=alt.Scale(domain=[0.92, 0.99]), title="test accuracy"),
                    color=alt.Color("model:N", scale=alt.Scale(domain=MODELS, range=MCOL), legend=alt.Legend(title=None)),
                    tooltip=["model", "train emails", alt.Tooltip("test accuracy", format=".4f")]).properties(
                    title="Learning curves", height=330))
        if T["t4"] is not None:
            st.subheader("Table 4: summary")
            show(T["t4"], "table4_reliability_summary.csv")
        c1, c2 = st.columns(2)
        with c1:
            if cvs:
                st.subheader("Cross-validation folds")
                show(cv[["model", "fold", "train emails", "held-out emails", "accuracy", "macro_f1"]], "table4c_cv.csv")
        with c2:
            if lcs:
                st.subheader("Learning curves")
                show(lc[["model", "train share", "train emails", "train accuracy", "test accuracy", "test macro_f1"]], "table4b_learning_curves.csv")
        f = FIG / "fig14_training_curves.png"
        if f.exists():
            st.subheader("Training curves")
            st.image(str(f), width="stretch")

    elif page == PAGES[7]:
        header("Model comparison", "All key results in one scorecard; compare any two models head to head.")

        def val(key, model, col):
            t = T[key]
            return float(r(t, model)[col]) if t is not None and model in set(t["model"]) else np.nan

        def transfer(model):
            t = T["t3e"]
            if t is None:
                return np.nan
            d = t[(t["evaluated on"] == f"{model} (adv. trained)") & (t["attack made against"] != model)]
            return float(d["detected as phishing (%)"].mean()) if len(d) else np.nan

        # (stage, metric, source key, column, higher is better, format)
        spec = [("Clean", "Accuracy", "t1", "accuracy", True, "{:.2%}"), ("Clean", "Macro-F1", "t1", "macro_f1", True, "{:.4f}"),
                ("Clean", "Phishing recall", "t1", "phishing_recall", True, "{:.2%}"),
                ("Clean", "Specificity", "t1", "specificity", True, "{:.2%}"), ("Clean", "ROC-AUC", "t1", "roc_auc", True, "{:.4f}"),
                ("Clean", "MCC", "t1", "mcc", True, "{:.4f}"),
                ("Reliability", "5-fold CV accuracy (mean)", "t4", "CV accuracy mean", True, "{:.2%}"),
                ("Reliability", "5-fold CV spread (std, pts)", "t4", "CV accuracy std (points)", False, "{:.2f}"),
                ("Attack", "Attack success rate (%)", "t2", "attack success rate (%)", False, "{:.1f}"),
                ("Attack", "Attack success, meaning kept (%)", "t2b", "ASR, meaning kept (sim >= 0.8) (%)", False, "{:.1f}"),
                ("Attack", "Macro-F1 under attack", "t2", "attacked macro-F1", True, "{:.4f}"),
                ("Attack", "Macro-F1 drop (pts)", "t2", "degradation (macro-F1 points)", False, "{:.2f}"),
                ("Attack", "Words changed per successful attack (%)", "t2b", "mean % words changed", True, "{:.1f}"),
                ("Defence", "Attack success after defence (%)", "t3", "attack success rate % (adv. trained)", False, "{:.1f}"),
                ("Defence", "Macro-F1 under attack, defended", "t3", "attacked macro-F1 (adv. trained)", True, "{:.4f}"),
                ("Defence", "Macro-F1 gain (pts)", "t3", "attacked macro-F1 gain (points)", True, "{:+.2f}"),
                ("Defence", "Clean accuracy loss (pts)", "t3", "clean accuracy loss (points)", False, "{:.2f}")]
        rows = []
        for stage, name, key, col, hib, fmt in spec:
            rows.append({"stage": stage, "metric": name, "higher is better": hib, "fmt": fmt,
                         **{m: val(key, m, col) for m in MODELS}})
        rows.append({"stage": "Defence", "metric": "Other models' attacks caught (%)", "higher is better": True, "fmt": "{:.1f}",
                     **{m: transfer(m) for m in MODELS}})
        sc = pd.DataFrame(rows)

        st.subheader("Scorecard")
        st.caption("Best model per row in bold green.")
        disp = sc[["stage", "metric"] + MODELS].copy().astype({m: object for m in MODELS})
        for i, rw in sc.iterrows():
            for m in MODELS:
                disp.at[i, m] = rw["fmt"].format(rw[m]) if pd.notna(rw[m]) else "–"

        def hl(rw):
            vals = sc.loc[rw.name, MODELS].astype(float)
            if vals.isna().all():
                return [""] * len(rw)
            best = vals.max() if sc.loc[rw.name, "higher is better"] else vals.min()
            return ["", ""] + ["font-weight:700;color:#2E7D32" if v == best else "" for v in vals]
        st.dataframe(disp.style.apply(hl, axis=1), hide_index=True, width="stretch", height=36 * (len(disp) + 1) + 4)
        st.download_button("Download CSV", disp.to_csv(index=False).encode(), "model_scorecard.csv", "text/csv")

        st.subheader("Compare one metric")
        c1, c2 = st.columns([2, 3])
        metric = c1.selectbox("Metric", list(sc["metric"]), index=list(sc["metric"]).index("Macro-F1 under attack"))
        chosen = c2.multiselect("Models", MODELS, default=MODELS)
        rw = sc[sc["metric"] == metric].iloc[0]
        d = pd.DataFrame({"model": chosen, "value": [rw[m] for m in chosen]})
        plot(model_bars(d, "value", f"{metric}  ({'higher' if rw['higher is better'] else 'lower'} is better)",
                        fmt=".4f" if abs(d["value"]).max() < 2 else ".1f", height=300))

        st.subheader("Head to head")
        c1, c2 = st.columns(2)
        ma = c1.selectbox("Model A", MODELS, index=1)
        mb = c2.selectbox("Model B", MODELS, index=0)
        if ma == mb:
            st.info("Choose two different models.")
        else:
            h = sc[["stage", "metric", "higher is better", ma, mb]].copy()
            h["difference (A − B)"] = h[ma] - h[mb]
            h["better"] = np.where(h["difference (A − B)"].abs() < 1e-9, "tie",
                                   np.where((h["difference (A − B)"] > 0) == h["higher is better"], ma, mb))
            out = h.drop(columns=["higher is better"])
            for c in [ma, mb, "difference (A − B)"]:
                out[c] = out[c].map(lambda v: f"{v:.4g}" if pd.notna(v) else "–")
            wins = (h["better"] == ma).sum(), (h["better"] == mb).sum()
            x, y = st.columns(2)
            x.metric(f"{ma} better on", f"{wins[0]} of {len(h)} metrics")
            y.metric(f"{mb} better on", f"{wins[1]} of {len(h)} metrics")
            show(out)
            for key, label in [("mc1", "clean test"), ("mc2", "under attack")]:
                mc = T[key]
                if mc is None:
                    continue
                m = mc[((mc["model A"] == ma) & (mc["model B"] == mb)) | ((mc["model A"] == mb) & (mc["model B"] == ma))]
                if len(m):
                    p = float(m.iloc[0]["p (Bonferroni x3)"])
                    ptxt = "< 0.001" if p < 0.001 else f"= {p:.3g}"
                    st.markdown(f"McNemar, {label}: corrected p **{ptxt}** → "
                                f"{'**significant difference**' if p < 0.05 else 'no significant difference'}")

    elif page == PAGES[8]:
        header("Attack explorer", "Every attacked phishing email; changed words highlighted.")
        c1, c2, c3 = st.columns(3)
        fam = c1.selectbox("Model", MODELS)
        ver = c2.radio("Version", ["original", "adversarially trained"], horizontal=True)
        tag = TAG[fam] + ("_adv" if ver != "original" else "")
        df = load(str(ATT / f"adv_{tag}_test.csv"))
        if df is None:
            st.info(f"`attack/adv_{tag}_test.csv` not found.")
        else:
            status = c3.selectbox("Outcome", ["success", "failed", "skipped", "all"])
            sub = df if status == "all" else df[df["status"] == status]
            sub = sub.sort_values("pct_changed").reset_index(drop=True)
            counts = df["status"].value_counts()
            att = (df["status"] != "skipped").sum()
            m = st.columns(4)
            m[0].metric("Attacked", int(att))
            m[1].metric("Fooled (success)", int(counts.get("success", 0)))
            m[2].metric("Still detected", int(counts.get("failed", 0)))
            m[3].metric("Attack success rate", f"{100 * counts.get('success', 0) / max(att, 1):.1f}%")
            if len(sub):
                i = st.slider("Email (sorted by fewest words changed)", 0, len(sub) - 1, 0)
                row = sub.loc[i]
                k = st.columns(4)
                k[0].metric("P(phishing) before", f"{row['orig_prob_true']:.3f}")
                k[1].metric("P(phishing) after", f"{row['adv_prob_true']:.3f}", delta=f"{row['adv_prob_true'] - row['orig_prob_true']:+.3f}")
                k[2].metric("Words changed", f"{int(row['n_changed'])} of {int(row['n_words'])}")
                k[3].metric("Outcome", row["status"])
                changes = json.loads(row["changes"]) if isinstance(row["changes"], str) else []
                pos = {int(p): (o, n) for p, o, n in changes}
                if changes:
                    st.markdown("**Changes:** " + ", ".join(f"`{o}` → `{n}`" for _, o, n in changes))

                def render(words, which, limit=400):
                    out = []
                    for j, w in enumerate(words[:limit]):
                        w = html.escape(w)
                        if j in pos:
                            bg = "#F6D5D1" if which == "orig" else "#D4EADB"
                            out.append(f"<mark style='background:{bg};padding:0 3px;border-radius:3px'>{w}</mark>")
                        else:
                            out.append(w)
                    return "<div style='font-size:0.92rem;line-height:1.65'>" + " ".join(out) + (" …" if len(words) > limit else "") + "</div>"
                a, b = st.columns(2)
                a.markdown("**Original email**")
                a.markdown(render(str(row["original_text"]).split(), "orig"), unsafe_allow_html=True)
                b.markdown("**Attacked email**")
                b.markdown(render(str(row["adv_text"]).split(), "adv"), unsafe_allow_html=True)

    elif page == PAGES[9]:
        header("Live demo", "Paste or pick an email and see what all six models say: original and adversarially trained "
                            "Random Forest, BERT and RoBERTa.")

        def clean(t):
            t = t.lower()
            t = re.sub(r"(https?://\S+|www\.\S+)", " URL ", t)
            t = re.sub(r"\S+@\S+\.\S+", " EMAILADDR ", t)
            t = re.sub(r"\d+", " NUM ", t)
            t = re.sub(r"[^a-zA-Z\s]", " ", t)
            return re.sub(r"\s+", " ", t).strip()

        def model_dir(tag):                       # models/bert/final (or models/bert if saved directly)
            for d in [MOD / tag / "final", MOD / tag]:
                if (d / "config.json").exists():
                    return d
            return None

        try:
            import transformers  # noqa: F401  (only to know whether BERT/RoBERTa can run here)
            HAS_TF = True
        except Exception:
            HAS_TF = False

        # name, family, kind, file/folder, defended?
        ALL = [("Random Forest", "Random Forest", "rf", "rf_best.joblib", False),
               ("Random Forest (adv. trained)", "Random Forest", "rf", "rf_adv.joblib", True),
               ("BERT-base", "BERT-base", "tf", "bert", False),
               ("BERT-base (adv. trained)", "BERT-base", "tf", "bert_adv", True),
               ("RoBERTa-base", "RoBERTa-base", "tf", "roberta", False),
               ("RoBERTa-base (adv. trained)", "RoBERTa-base", "tf", "roberta_adv", True)]
        avail, missing = [], []
        for m in ALL:
            ok = (MOD / m[3]).exists() if m[2] == "rf" else (HAS_TF and model_dir(m[3]) is not None)
            (avail if ok else missing).append(m)
        if missing:
            why = ("PyTorch/transformers are not installed here (BERT and RoBERTa are about 440 MB each, too big for "
                   "the free Streamlit Cloud; run the dashboard from Colab notebook 13 to use them)") if not HAS_TF \
                else f"their files were not found in `{MOD}`"
            st.info(f"Not available here: {', '.join(m[0] for m in missing)}, because {why}.")

        @st.cache_resource(show_spinner="Loading Random Forest...")
        def load_rf(f):
            import joblib
            return joblib.load(MOD / f)

        @st.cache_resource(show_spinner="Loading transformer model (first time only, up to 1 minute)...")
        def load_tf(tag):
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            d = model_dir(tag)
            tok = AutoTokenizer.from_pretrained(d)
            mdl = AutoModelForSequenceClassification.from_pretrained(d).eval()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            return tok, mdl.to(dev), dev

        def p_phish(m, x):
            if m[2] == "rf":
                return float(load_rf(m[3]).predict_proba([x])[0][1])
            import torch
            tok, mdl, dev = load_tf(m[3])
            enc = tok(x, truncation=True, max_length=512, return_tensors="pt").to(dev)
            with torch.no_grad():
                return float(torch.softmax(mdl(**enc).logits, -1)[0, 1])

        # ---- choose the email
        SAMPLE = ("Dear customer, your account has been suspended due to unusual activity. Please verify your account "
                  "information within 24 hours by clicking the link below https://secure-login.example.com "
                  "Failure to verify will result in permanent account closure. Thank you, Security Team")
        src = st.radio("Email", ["Example phishing email", "A real attacked email (from the attack)", "Type my own"],
                       horizontal=True)
        default_text, note = SAMPLE, None
        if src.startswith("A real"):
            victim = st.selectbox("Attack made against", MODELS)
            adv = load(str(ATT / f"adv_{TAG[victim]}_test.csv"))
            if adv is None:
                st.info("Attack file not found.")
            else:
                ok = adv[adv["status"] == "success"].reset_index(drop=True)
                i = st.number_input(f"Successful attack number (1-{len(ok)})", 1, len(ok), 1) - 1
                r = ok.iloc[int(i)]
                version = st.radio("Show", ["attacked version", "original version"], horizontal=True)
                default_text = str(r["adv_text"] if version.startswith("attacked") else r["original_text"])
                note = (f"This phishing email fooled the original {victim} after changing {int(r['n_changed'])} words "
                        f"({r['pct_changed']:.1f}%). True label: phishing.")
        text = st.text_area("Email text", default_text, height=170, key=f"txt_{src}_{default_text[:40]}")
        if note:
            st.caption(note)
        chosen = st.multiselect("Models", [m[0] for m in avail], default=[m[0] for m in avail])

        if st.button("Classify", type="primary"):
            x = clean(text)
            run = [m for m in avail if m[0] in chosen]
            if not x or not run:
                st.warning("Enter an email and choose at least one model.")
            else:
                rows = []
                for m in run:
                    try:
                        rows.append({"model": m[0], "family": m[1],
                                     "version": "adv. trained" if m[4] else "original", "P(phishing)": p_phish(m, x)})
                    except Exception as e:
                        st.warning(f"{m[0]} could not run: {e}")
                if rows:
                    res = pd.DataFrame(rows)
                    res["prediction"] = np.where(res["P(phishing)"] > 0.5, "PHISHING", "legitimate")  # tie = legitimate, as in sklearn and the attack
                    for fam in [f for f in MODELS if f in set(res["family"])]:
                        sub = res[res["family"] == fam]
                        st.markdown(f"**{fam}**")
                        cols = st.columns(2)
                        for col, (_, rr) in zip(cols, sub.iterrows()):
                            col.metric(rr["version"], rr["prediction"], f"P(phishing) = {rr['P(phishing)']:.2f}",
                                       delta_color="off")
                    plot(alt.Chart(res).mark_bar().encode(
                        y=alt.Y("model:N", sort=[m[0] for m in ALL], title=None, axis=alt.Axis(labelLimit=260)),
                        x=alt.X("P(phishing):Q", scale=alt.Scale(domain=[0, 1]), title="probability of phishing"),
                        color=alt.Color("family:N", scale=alt.Scale(domain=MODELS, range=MCOL), legend=None),
                        tooltip=["model", alt.Tooltip("P(phishing)", format=".3f"), "prediction"]
                    ).properties(title="Probability of phishing (phishing only if above 0.5; exactly 0.5 counts as legitimate, as in the experiments)", height=alt.Step(30))
                         + alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4], color="#8A929C").encode(x="x"))

                    # word effects: RF only (fast); a transformer would need one model run per word
                    rf = next((m for m in run if m[2] == "rf"), None)
                    if rf:
                        m = load_rf(rf[3])
                        words = x.split()
                        uniq = list(dict.fromkeys(w for w in words if len(w) > 2))[:150]
                        if uniq:
                            base = float(m.predict_proba([x])[0][1])
                            probs = m.predict_proba([" ".join(w for w in words if w != u) for u in uniq])[:, 1]
                            eff = pd.DataFrame({"word": uniq, "effect": base - probs})
                            rd = eff["effect"].round(4)
                            eff = eff[(rd.map(rd.value_counts()) < 3) & (eff["effect"].abs() >= 0.002)]
                            eff = pd.concat([eff.nlargest(8, "effect"), eff.nsmallest(8, "effect")]).drop_duplicates("word")
                            if len(eff):
                                eff["pushes towards"] = np.where(eff["effect"] > 0, "phishing", "legitimate")
                                plot(alt.Chart(eff).mark_bar().encode(
                                    y=alt.Y("word:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelFontSize=12)),
                                    x=alt.X("effect:Q", title="change in P(phishing) caused by the word",
                                            axis=alt.Axis(format="+.1%", tickCount=6)),
                                    color=alt.Color("pushes towards:N", scale=alt.Scale(domain=["phishing", "legitimate"],
                                                    range=[C_ATT, MCOL[0]]), legend=alt.Legend(title=None)),
                                    tooltip=["word", alt.Tooltip("effect", format="+.2%")]).properties(
                                    title=f"Words driving the {rf[0]} decision (Random Forest only: fast to compute)",
                                    height=alt.Step(28)))
                    with st.expander("Cleaned text sent to the models"):
                        st.code(x)

    elif page == PAGES[10]:
        header("All figures", "Every PNG saved in results/figures.")
        figs = sorted(FIG.glob("*.png")) + sorted(RES.glob("*.png"))
        if not figs:
            st.info(f"No PNG figures found in `{FIG}`.")
        for f in figs:
            st.markdown(f"**{f.stem.replace('_', ' ')}**")
            st.image(str(f), width="stretch")
except Exception as err:
    st.error(f"This page could not be drawn: {type(err).__name__}: {err}")
    st.caption("The other pages still work. Check that the files from notebooks 09-14 are in the data folder.")
    with st.expander("Technical details"):
        st.exception(err)
