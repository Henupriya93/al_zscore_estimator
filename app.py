"""Streamlit app: Sri Lankan GCE A/L Z-score estimator (LightGBM)."""
import os, json
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib, streamlit as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="A/L Z-score Estimator", page_icon="🎓", layout="wide")

@st.cache_resource
def load():
    return joblib.load("model.pkl"), json.load(open("metrics.json"))

bundle, M = load()
model, CATS, RANK = bundle["model"], bundle["categories"], bundle["subject_rank"]
ZQ = np.array(bundle["z_quantiles"])
GRADES = {"A": 4, "B": 3, "C": 2, "S": 1, "F": 0}
INV = {v: k for k, v in GRADES.items()}

def img(name):
    """Charts live in assets/ (or next to app.py if uploaded without the folder)."""
    p = os.path.join("assets", name)
    return p if os.path.exists(p) else name
MAE = M["lightgbm"]["MAE"]
SUBJECTS = sorted(set(CATS["sub1"]) | set(CATS["sub2"]) | set(CATS["sub3"]))

st.markdown("""
<style>
.hero{background:linear-gradient(120deg,#12356b,#2a6fdb);color:#fff;padding:24px 30px;border-radius:16px;margin-bottom:14px}
.hero h1{margin:0;font-size:2rem}.hero p{margin:6px 0 0;opacity:.92}
.card{background:#f4f7fc;border-radius:14px;padding:16px 22px;border:1px solid #dbe5f5}
.big{font-size:3.2rem;font-weight:700;color:#12356b;line-height:1.1}
.small{color:#51607a;font-size:.9rem}
.step{background:#fff;border:1px solid #dbe5f5;border-radius:12px;padding:10px 14px;font-size:.92rem}
</style>
<div class="hero"><h1>🎓 GCE A/L Z-score Estimator</h1>
<p>Enter your stream, three subjects and grades. The app estimates your university-admission Z-score and shows where you stand among Sri Lankan A/L candidates.</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("About the model")
    st.write("**LightGBM** (gradient boosting) trained on A/L 2020 results of "
             f"{M['rows_final']:,} Sri Lankan candidates.")
    st.metric("Average error (MAE)", f"±{MAE:.2f} Z-score")
    st.metric("R² on unseen data", f"{M['lightgbm']['R2']:.3f}")
    st.caption("Estimate only, not an official result.")

tab1, tab2, tab3 = st.tabs(["🎯 Prediction", "📊 Model performance", "ℹ️ About & limitations"])

def predict(stream, syllabus, subs, grs, ge, cgt):
    order = sorted(range(3), key=lambda i: (RANK.get(subs[i], 2.0), i))     # same rule as train.py
    s = [subs[i] for i in order]; g = [grs[i] for i in order]
    row = pd.DataFrame([{"stream": stream, "syllabus": syllabus, "sub1": s[0], "sub2": s[1], "sub3": s[2],
                         "g1": g[0], "g2": g[1], "g3": g[2], "ge": ge, "cgt": cgt}])
    for c in bundle["cat"]:
        row[c] = pd.Categorical(row[c], categories=CATS[c])
    return float(model.predict(row[bundle["features"]])[0])

def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="step"><b>1.</b> Choose your stream and syllabus</div>', unsafe_allow_html=True)
    c2.markdown('<div class="step"><b>2.</b> Pick 3 subjects and your grades</div>', unsafe_allow_html=True)
    c3.markdown('<div class="step"><b>3.</b> Read your estimated Z-score on the right</div>', unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.subheader("Your details")
        streams = CATS["stream"]
        stream = st.selectbox("Stream", streams, index=streams.index("PHYSICAL SCIENCE"),
                              format_func=lambda s: "Not recorded / other" if s == "NOT RECORDED" else s.title(),
                              help="The A/L subject stream you sat the exam in.")
        syllabus = st.radio("Syllabus", ["new", "old"], horizontal=True, format_func=str.title)
        defaults = ["PHYSICS", "CHEMISTRY", "COMBINED MATHEMATICS"]
        chosen, grades = [], []
        for i in range(3):
            a, b = st.columns([2.2, 1])
            sub = a.selectbox(f"Subject {i+1}", SUBJECTS, index=SUBJECTS.index(defaults[i]), key=f"s{i}", format_func=str.title)
            gr = b.selectbox("Grade", list(GRADES), index=1, key=f"g{i}")
            chosen.append(sub); grades.append(GRADES[gr])
        a, b = st.columns(2)
        ge_opt = a.selectbox("General English grade", ["A", "B", "C", "S", "F", "Absent / not taken"], index=3)
        use_cgt = b.checkbox("I have a Common General Test mark", value=True)
        cgt = st.slider("Common General Test (CGT) mark", 0, 100, 46, disabled=not use_cgt,
                        help="Marks out of 100. Typical candidates score around 45.")
        with st.expander("What is a Z-score?"):
            st.write("The Z-score compares your marks with other candidates who sat the same subjects. "
                     "Sri Lankan universities use it, together with district cut-off marks, to select students. "
                     "A Z-score of 0 is average; +1 is one standard deviation above average.")

    with right:
        st.subheader("Your estimated result")
        if len(set(chosen)) < 3:
            st.warning("Please choose three different subjects.")
            st.stop()
        ge = np.nan if ge_opt.startswith("Absent") else GRADES[ge_opt]
        cg = cgt if use_cgt else np.nan
        z = predict(stream, syllabus, chosen, grades, ge, cg)
        pct = int(round(float(np.interp(z, ZQ, np.arange(0, 101)))))
        st.markdown(f'<div class="card"><div class="small">Estimated Z-score</div><div class="big">{z:+.3f}</div>'
                    f'<div class="small">Likely range {z-2*MAE:+.2f} to {z+2*MAE:+.2f} · typical error ±{MAE:.2f}</div></div>',
                    unsafe_allow_html=True)
        st.write("")
        m1, m2 = st.columns(2)
        m1.metric("Percentile", ordinal(pct), help="Share of 2020 candidates with a Z-score who scored below this estimate.")
        label = ("Top tier" if z >= 1.5 else "Above average" if z >= 0.8 else "Around average" if z >= 0.2 else "Below average")
        m2.metric("Standing", label)
        st.caption(f"Your estimate is higher than about {pct}% of A/L 2020 candidates who received a Z-score.")

        # distribution chart
        h = M["z_hist"]; edges = np.array(h["edges"]); counts = np.array(h["counts"])
        fig, ax = plt.subplots(figsize=(6, 2.6))
        ax.bar((edges[:-1] + edges[1:]) / 2, counts, width=np.diff(edges), color="#c9d8f2", edgecolor="white")
        ax.axvspan(z - 2 * MAE, z + 2 * MAE, color="#2a6fdb", alpha=.25, label="likely range")
        ax.axvline(z, color="#12356b", lw=2.5, label="your estimate")
        ax.set_yticks([]); ax.set_xlabel("Z-score"); ax.set_title("Where you stand among 2020 candidates", fontsize=10)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=8); fig.tight_layout()
        st.pyplot(fig); plt.close(fig)

        # what-if
        st.markdown("**What if one grade were higher?**")
        rows = []
        for i in range(3):
            if grades[i] < 4:
                g2 = list(grades); g2[i] += 1
                z2 = predict(stream, syllabus, chosen, g2, ge, cg)
                rows.append({"Subject": chosen[i].title(), "Grade change": f"{INV[grades[i]]} → {INV[g2[i]]}",
                             "New Z-score": round(z2, 3), "Gain": round(z2 - z, 3)})
        if rows:
            wi = pd.DataFrame(rows).sort_values("Gain", ascending=False)
            st.dataframe(wi, hide_index=True)
            st.caption(f"Biggest gain: improving {wi.iloc[0]['Subject']} by one grade ({wi.iloc[0]['Gain']:+.2f}).")
        else:
            st.success("All three subjects are already at grade A.")
        st.caption("This is a statistical estimate, not an official result. Admission also depends on district cut-off marks, course and quota.")

with tab2:
    st.subheader("Baseline vs LightGBM (20% unseen test set)")
    b, l = M["baseline"], M["lightgbm"]
    a1, a2, a3 = st.columns(3)
    a1.metric("MAE (LightGBM)", f"{l['MAE']:.4f}", f"{l['MAE']-b['MAE']:+.4f} vs baseline", delta_color="inverse")
    a2.metric("RMSE (LightGBM)", f"{l['RMSE']:.4f}", f"{l['RMSE']-b['RMSE']:+.4f} vs baseline", delta_color="inverse")
    a3.metric("R² (LightGBM)", f"{l['R2']:.4f}", f"{l['R2']-b['R2']:+.4f} vs baseline")
    st.dataframe(pd.DataFrame({"Linear Regression (baseline)": b, "LightGBM": l}).T.round(4))
    st.caption(f"LightGBM reduces the mean absolute error by {M['improvement_mae_pct']}% compared with the Linear Regression baseline.")
    x, y = st.columns(2)
    x.image(img("model_comparison.png")); y.image(img("feature_importance.png"))
    x.image(img("pred_vs_actual.png")); y.image(img("residuals.png"))
    st.write("Best hyperparameters:", M["best_params"])

with tab3:
    st.markdown(f"""
**Data:** GCE A/L 2020 results of Sri Lankan candidates (Kaggle dataset by Sasika Amarasinghe), {M['rows_raw']:,} records, of which {M['rows_final']:,} had a Z-score and valid grades.

**Features used:** stream, syllabus, three subjects and their grades, General English grade, CGT mark.
**Not used:** district rank and island rank (derived from the Z-score, so they would leak the answer), student index, birth date and gender (personal data, not appropriate for an admission-score estimate).

**Limitations**
- Trained on one exam year (2020, a COVID-affected year); Z-score scales change every year.
- Letter grades hide the real marks, so a typical error of about ±{MAE:.2f} remains.
- Candidates without a Z-score are not represented.
- District and medium of instruction are not in the dataset, so they cannot be used.
- The output is an estimate and not an official result.
""")
