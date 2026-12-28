"""Streamlit app: Sri Lankan GCE A/L Z-score estimator (LightGBM)."""
import os, json
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib, streamlit as st

st.set_page_config(page_title="A/L Z-score Estimator", page_icon="🎓", layout="wide")

@st.cache_resource
def load():
    bundle = joblib.load("model.pkl")
    metrics = json.load(open("metrics.json"))
    return bundle, metrics

bundle, M = load()
model, CATS, RANK, ZQ = bundle["model"], bundle["categories"], bundle["subject_rank"], np.array(bundle["z_quantiles"])
GRADES = {"A": 4, "B": 3, "C": 2, "S": 1, "F": 0}

st.markdown("""
<style>
.hero{background:linear-gradient(120deg,#12356b,#2a6fdb);color:#fff;padding:26px 30px;border-radius:16px;margin-bottom:18px}
.hero h1{margin:0;font-size:2rem}.hero p{margin:6px 0 0;opacity:.9}
.card{background:#f4f7fc;border-radius:14px;padding:18px 22px;border:1px solid #dbe5f5}
.big{font-size:3rem;font-weight:700;color:#12356b;line-height:1.1}
.small{color:#51607a;font-size:.9rem}
</style>
<div class="hero"><h1>🎓 GCE A/L Z-score Estimator</h1>
<p>Estimate a Sri Lankan A/L candidate's university-admission Z-score from subject grades, stream and test results. Model: LightGBM trained on 232,303 candidates (A/L 2020).</p></div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Prediction", "Model performance", "About & limitations"])

with tab1:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Candidate details")
        streams = [s for s in CATS["stream"]]
        stream = st.selectbox("Stream", streams, index=streams.index("PHYSICAL SCIENCE") if "PHYSICAL SCIENCE" in streams else 0,
                              format_func=lambda s: "Not recorded / other" if s == "NOT RECORDED" else s.title())
        syllabus = st.radio("Syllabus", ["new", "old"], horizontal=True, format_func=str.title)
        subjects = sorted(set(CATS["sub1"]) | set(CATS["sub2"]) | set(CATS["sub3"]))
        defaults = ["PHYSICS", "CHEMISTRY", "COMBINED MATHEMATICS"]
        chosen, grades = [], []
        for i in range(3):
            c1, c2 = st.columns([2.2, 1])
            sub = c1.selectbox(f"Subject {i+1}", subjects, index=subjects.index(defaults[i]) if defaults[i] in subjects else i, key=f"s{i}",
                               format_func=str.title)
            gr = c2.selectbox("Grade", list(GRADES), index=1, key=f"g{i}")
            chosen.append(sub); grades.append(GRADES[gr])
        c1, c2 = st.columns(2)
        ge_opt = c1.selectbox("General English grade", ["A", "B", "C", "S", "F", "Absent / not taken"], index=3)
        use_cgt = c2.checkbox("I have a Common General Test (CGT) mark", value=True)
        cgt = st.slider("CGT mark (0–100)", 0, 100, 46, disabled=not use_cgt)
    with right:
        st.subheader("Estimated Z-score")
        if len(set(chosen)) < 3:
            st.warning("Please choose three different subjects.")
        else:
            # canonical subject order (same rule as in train.py)
            order = sorted(range(3), key=lambda i: (RANK.get(chosen[i], 2.0), i))
            subs = [chosen[i] for i in order]; gr = [grades[i] for i in order]
            row = pd.DataFrame([{
                "stream": stream, "syllabus": syllabus, "sub1": subs[0], "sub2": subs[1], "sub3": subs[2],
                "g1": gr[0], "g2": gr[1], "g3": gr[2],
                "ge": np.nan if ge_opt.startswith("Absent") else GRADES[ge_opt],
                "cgt": cgt if use_cgt else np.nan}])
            for c in bundle["cat"]:
                row[c] = pd.Categorical(row[c], categories=CATS[c])
            z = float(model.predict(row[bundle["features"]])[0])
            pct = float(np.interp(z, ZQ, np.arange(0, 101)))
            mae = M["lightgbm"]["MAE"]
            st.markdown(f'<div class="card"><div class="small">Predicted Z-score</div><div class="big">{z:+.3f}</div>'
                        f'<div class="small">Typical error ±{mae:.2f} (mean absolute error on unseen candidates)</div></div>', unsafe_allow_html=True)
            st.write("")
            n = int(round(pct)); suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
            st.metric("Approximate percentile among 2020 candidates with a Z-score", f"{n}{suf}")
            st.progress(min(max(pct / 100, 0.0), 1.0))
            lo, hi = z - 2 * mae, z + 2 * mae
            st.caption(f"Plausible range: {lo:+.2f} to {hi:+.2f}")
            if z >= 1.5: msg = "Very strong result, in the top tier of candidates."
            elif z >= 0.8: msg = "Above-average result."
            elif z >= 0.2: msg = "Around the typical range of candidates."
            else: msg = "Below the typical range of candidates."
            st.info(msg)
            st.caption("This is an estimate, not an official result. University admission also depends on district cut-off marks, course and quota.")

with tab2:
    st.subheader("Baseline vs LightGBM (20% unseen test set)")
    b, l = M["baseline"], M["lightgbm"]
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE (LightGBM)", f"{l['MAE']:.4f}", f"{l['MAE']-b['MAE']:+.4f} vs baseline", delta_color="inverse")
    c2.metric("RMSE (LightGBM)", f"{l['RMSE']:.4f}", f"{l['RMSE']-b['RMSE']:+.4f} vs baseline", delta_color="inverse")
    c3.metric("R² (LightGBM)", f"{l['R2']:.4f}", f"{l['R2']-b['R2']:+.4f} vs baseline")
    st.dataframe(pd.DataFrame({"Linear Regression (baseline)": b, "LightGBM": l}).T.round(4))
    st.caption(f"LightGBM reduces the mean absolute error by {M['improvement_mae_pct']}% compared with the Linear Regression baseline.")
    a, b_ = st.columns(2)
    a.image("assets/model_comparison.png"); b_.image("assets/feature_importance.png")
    a.image("assets/pred_vs_actual.png"); b_.image("assets/residuals.png")
    st.write("Best hyperparameters:", M["best_params"])

with tab3:
    st.markdown(f"""
**Data:** GCE A/L 2020 results of Sri Lankan candidates (Kaggle dataset by Sasika Amarasinghe), {M['rows_raw']:,} records, of which {M['rows_final']:,} had a Z-score and valid grades.

**Features used:** stream, syllabus, three subjects and their grades, General English grade, CGT mark.
**Not used:** district rank and island rank (they are derived from the Z-score, which would leak the answer), student index, birth date and gender (personal data and not appropriate for an admission-score estimate).

**Limitations**
- Trained on one exam year (2020, a COVID-affected year); Z-score scales change every year.
- Letter grades hide the real marks, so a typical error of about ±{M['lightgbm']['MAE']:.2f} remains.
- Candidates without a Z-score (did not qualify) are not represented.
- District and medium of instruction are not in the dataset, so they cannot be used.
- Output is an estimate and not an official result.
""")
