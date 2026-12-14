"""
Step 8: web interface for the phishing detector.

    streamlit run app/app.py

The user enters an email subject and body; the app shows
  * Classification   : Phishing or Legitimate
  * Confidence score : probability of each class
  * Security warning : shown whenever phishing is detected
Predictions can come from BERT, FNet, DeBERTa, or all of them side by side.
Nothing typed into the app is stored or sent anywhere.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402
from common import PhishingDetector  # noqa: E402

st.set_page_config(page_title="Phishing Email Detector", page_icon="🛡️", layout="centered")

EXAMPLES = {
    "— choose an example —": ("", ""),
    "Suspicious: account suspended": (
        "Urgent: Your account has been suspended",
        "Dear customer, we detected unusual sign-in activity on your account. "
        "Verify your identity within 24 hours here: http://secure-verify.example-login.net "
        "or your account will be closed permanently."),
    "Normal: meeting reminder": (
        "Project meeting moved to 3pm",
        "Hi team, quick note that tomorrow's project meeting is moved to 3pm in room B. "
        "Agenda is unchanged. Thanks, Sara"),
}


@st.cache_resource(show_spinner="Loading model ...")
def get_detector(key: str):
    return PhishingDetector(key)


def available_models():
    # A model is usable if it is trained locally or published on Hugging Face.
    return [k for k, v in C.MODEL_REGISTRY.items()
            if (C.MODELS_DIR / k / "best").exists() or v.get("hub_repo")]


def show_result(name: str, r: dict, compact: bool = False):
    # Show one model's prediction. compact=True is used for the side-by-side view,
    # where each column is narrow: a short heading and one line of probabilities
    # instead of two large metric boxes (which would cut "100.00%" short).
    if compact:
        short, _, method = name.partition(" (")
        st.markdown(f"#### {short.split('-')[0]}")
        st.caption(method.rstrip(")") or name)
    else:
        st.subheader(name)
    if r["is_phishing"]:
        st.error(f"**Classification: PHISHING** — {r['prob_phishing']:.1%} confidence")
    else:
        st.success(f"**Classification: LEGITIMATE** — {r['prob_legitimate']:.1%} confidence")
    if compact:
        st.markdown(f"P(Phishing) **{r['prob_phishing']:.2%}**  \n"
                    f"P(Legitimate) **{r['prob_legitimate']:.2%}**")
    else:
        c1, c2 = st.columns(2)
        c1.metric("P(Phishing)", f"{r['prob_phishing']:.2%}")
        c2.metric("P(Legitimate)", f"{r['prob_legitimate']:.2%}")
    st.progress(r["prob_phishing"], text="Phishing probability")


def short_name(display_name: str) -> str:
    # "BERT-base (self-attention)" -> "BERT", "Logistic regression (TF-IDF)" -> "LogReg"
    name = display_name.split(" (")[0]
    return "LogReg" if name.startswith("Logistic") else name.split("-")[0]


def readable_results(df):
    # Make the results table easy to read: short model names, "GPU" / "CPU" instead
    # of PyTorch's device names ("cuda" is PyTorch's name for any GPU, also AMD's),
    # metrics to 4 decimals, times and sizes rounded, "-" where nothing applies.
    out = df.copy()
    out["Model"] = out["Model"].map(short_name)
    out["Device"] = out["Device"].map(lambda d: "GPU" if str(d).startswith("cuda") else "CPU")
    for c in ["Accuracy", "Precision", "Recall", "F1", "Macro-F1", "ROC-AUC"]:
        out[c] = out[c].round(4)
    for c in ["Params (M)", "Train time (min)", "Avg epoch (min)", "Inference (ms/email)"]:
        out[c] = out[c].round(2)
    out["Throughput (emails/s)"] = out["Throughput (emails/s)"].round(0).astype("Int64")
    out["Peak GPU mem (MB)"] = out["Peak GPU mem (MB)"].map(
        lambda v: "-" if pd.isna(v) else f"{v:,.0f}")
    return out


def readable_pairs(df):
    # Make the McNemar table fit the page: short model names, p-values that can be
    # read ("< 0.001" instead of 3e-77) and Yes / No instead of True / False.
    out = df.copy()
    out["Model A"] = out["Model A"].map(short_name)
    out["Model B"] = out["Model B"].map(short_name)
    out["p-value"] = out["McNemar p-value"].map(
        lambda v: "< 0.001" if v < 0.001 else (f"{v:.4f}" if v < 0.01 else f"{v:.3f}"))
    out["Real difference?"] = out["Significant (p<0.05)"].map(lambda v: "Yes" if v else "No")
    return out[["Model A", "Model B", "Only A correct", "Only B correct", "p-value", "Real difference?"]]


models = available_models()
st.title("🛡️ Phishing Email Detector")
st.caption("Fine-tuned Transformer encoders: BERT (self-attention), FNet (Fourier mixing) "
           "and DeBERTa-v3-xsmall (disentangled attention)")

tab_detect, tab_compare = st.tabs(["Analyze an email", "Model comparison"])

with tab_detect:
    if not models:
        st.warning("No trained model found in `models/`. Train one first: "
                   "`python src/train.py --model bert` and `--model fnet`.")
        st.stop()

    labels = {k: C.MODEL_REGISTRY[k]["display_name"] for k in models}
    options = list(labels.values()) + (["All (side by side)"] if len(models) > 1 else [])
    choice = st.radio("Model", options, horizontal=True)

    def load_example():
        st.session_state["subject"], st.session_state["body"] = EXAMPLES[st.session_state["example"]]

    st.selectbox("Load an example", list(EXAMPLES), key="example", on_change=load_example)
    subject = st.text_input("Email subject", key="subject", max_chars=500)
    body = st.text_area("Email body", key="body", height=220, max_chars=20000)

    if st.button("Analyze email", type="primary", width="stretch"):
        if not body.strip() and not subject.strip():
            st.warning("Please enter at least a subject or a body.")
            st.stop()
        keys = models if choice.startswith("All") else [k for k, v in labels.items() if v == choice]
        results = {}
        cols = st.columns(len(keys))
        for col, k in zip(cols, keys):
            with col:
                results[k] = get_detector(k).predict(subject, body)
                show_result(labels[k], results[k], compact=len(keys) > 1)

        if any(r["is_phishing"] for r in results.values()):
            st.error(
                "⚠️ **Security warning: this email shows signs of phishing.**\n\n"
                "- Do **not** click links or open attachments in it.\n"
                "- Do **not** enter passwords, card numbers or verification codes.\n"
                "- Verify the sender through an official channel you already know.\n"
                "- Report it to your IT/security team, then delete it.")
        else:
            st.info("No phishing detected. Stay cautious: no automatic filter is perfect.")
        if len({r["is_phishing"] for r in results.values()}) > 1:
            st.warning("The models disagree on this email — treat it as suspicious.")

    st.caption("Your email is used only for this prediction and is not stored. "
               "This is a university demo: avoid pasting real confidential emails.")

with tab_compare:
    table = C.RESULTS_DIR / "comparison" / "comparison.csv"
    if table.exists():
        st.markdown("**Results on the independent labelled test set (15%)**")
        fmt = {c: st.column_config.NumberColumn(format="%.4f") for c in
               ["Accuracy", "Precision", "Recall", "F1", "Macro-F1", "ROC-AUC"]}
        fmt.update({c: st.column_config.NumberColumn(format="%.2f") for c in
                    ["Params (M)", "Train time (min)", "Avg epoch (min)", "Inference (ms/email)"]})
        st.dataframe(readable_results(pd.read_csv(table)), hide_index=True, width="stretch",
                     column_config=fmt)
        for img in ["metrics_bar.png", "confusion_matrices.png", "efficiency.png"]:
            p = C.RESULTS_DIR / "comparison" / img
            if p.exists():
                st.image(str(p))
        pairs = C.RESULTS_DIR / "comparison" / "significance_pairs.csv"
        if pairs.exists():
            st.markdown("**Is the difference real? Exact McNemar test for every pair of models** "
                        "(p < 0.05: unlikely to be chance)")
            st.dataframe(readable_pairs(pd.read_csv(pairs)), hide_index=True, width="stretch")
    else:
        st.info("Run `python src/evaluate.py` for both models, then `python src/compare.py`.")
