"""
Step 8: web interface for the phishing detector.

    streamlit run app/app.py

The user enters an email subject and body; the app shows
  * Classification   : Phishing or Legitimate
  * Confidence score : probability of each class
  * Security warning : shown whenever phishing is detected
Predictions can come from BERT, FNet, DeBERTa, or all of them side by side.

The "Check a URL" tab (phase 2) checks a web address in up to three ways:
  1. the URL model reads the address (scheme + host, then the path)
  2. 13 attack rules and the attack model look for attack code in the address
  3. the page model reads the page's title and visible text, fetched safely as
     plain text (only in the hosted app; never on your own PC by default)
Nothing typed into the app is stored. Only check 3 contacts the site itself.
"""
import os
import sys
from pathlib import Path

from urllib.parse import unquote_plus, urlsplit

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402
from common import PhishingDetector  # noqa: E402
from page_fetch import fetch_allowed, read_page  # noqa: E402
from prepare_new_data import split_url  # noqa: E402
from url_attack_rules import check_url  # noqa: E402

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


HOSTED = Path(__file__).resolve().as_posix().startswith("/mount/src/")
# The free hosted app has little memory (about 2.7 GB), so it keeps at most three
# models loaded and swaps them as needed; on your own PC up to 12 stay loaded.
MAX_LOADED = int(os.environ.get("PHISH_MAX_LOADED", 3 if HOSTED else 12))


@st.cache_resource(show_spinner="Loading model ...", max_entries=MAX_LOADED)
def get_model(task: str, key: str):
    return PhishingDetector(key, task=task)


def get_detector(key: str):
    return get_model("email", key)


def available_models(task: str = "email"):
    # A model is usable if it is trained locally or published on Hugging Face.
    return [k for k in C.MODEL_REGISTRY
            if (C.model_dir(k, task) / "best").exists() or C.hub_repo(k, task)]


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

tab_detect, tab_url, tab_compare = st.tabs(["Analyze an email", "Check a URL", "Model comparison"])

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

URL_EXAMPLES = {
    "— choose an example —": "",
    "Suspicious: fake sign-in page (made up)": "http://secure-login.account-verify-paypa1.example.net/signin/update.php",
    "Attack: SQL injection in a parameter": "https://shop.example.com/item.php?id=5' OR '1'='1' --",
    "Attack: path traversal": "https://files.example.com/download?file=../../../../etc/passwd",
    "Normal: Wikipedia article": "https://en.wikipedia.org/wiki/Phishing",
}
SHORT = {"bert": "BERT", "fnet": "FNet", "deberta": "DeBERTa"}


def pct(p):
    return f"{p:.1%}"


def vote(results):
    # results: {model: prob}. Phishing / attack when most chosen models say so (>= 50%).
    return sum(p >= 0.5 for p in results.values()) * 2 > len(results)


with tab_url:
    st.markdown("Checks a **web address** for signs of phishing and for **attack code** "
                "(SQL injection, cross-site scripting, path traversal and 10 more types).")
    url_models = [k for k in ["bert", "fnet", "deberta"] if k in available_models("url")]
    if not url_models:
        st.warning("No URL model found. Train them first: `PHISH_TASK=url python src/train.py --model bert`.")
        st.stop()
    names = {k: SHORT[k] for k in url_models}
    opts = list(names.values()) + (["All three"] if len(url_models) > 1 else [])
    pick = st.radio("Model", opts, horizontal=True, key="url_model",
                    index=opts.index("DeBERTa") if "DeBERTa" in opts else 0)
    keys = url_models if pick == "All three" else [k for k, v in names.items() if v == pick]

    def load_url_example():
        st.session_state["url"] = URL_EXAMPLES[st.session_state["url_example"]]

    st.selectbox("Load an example", list(URL_EXAMPLES), key="url_example", on_change=load_url_example)
    url = st.text_input("Web address", key="url", max_chars=2000,
                        placeholder="https://www.example.com/some/page?x=1")
    can_fetch = fetch_allowed()
    read_it = st.checkbox(
        "Also read the page (title and visible text only, fetched safely)", value=can_fetch,
        disabled=not can_fetch,
        help="The page is downloaded as plain text by the server: no scripts run, nothing is "
             "shown or saved, private and local addresses are refused, 10 s and 2 MB limits.")
    if not can_fetch:
        st.caption("Page reading is off when the app runs on your own PC, so your computer never "
                   "contacts unknown sites. It is on in the hosted app.")

    if st.button("Check address", type="primary", width="stretch"):
        u = url.strip()
        if not u:
            st.warning("Please enter a web address.")
            st.stop()
        full = u if "://" in u else "http://" + u
        host, path = split_url(full)
        query = urlsplit(full).query

        # 1 - URL model: reads scheme + host, then the path (the query is left out,
        #     as in training; attacks in the query are checks 2a and 2b)
        url_probs = {k: get_model("url", k).predict(host, path, kind="url")["prob_phishing"] for k in keys}

        # 2a - attack rules (13 types), 2b - attack model on "GET /path" + query
        rules = check_url(full)
        attack_probs = {}
        # the models retrained with real parameters (task "attack") if they exist, else the
        # CSIC-only ones; parameters are decoded (%27 -> ') as in the training data
        atask = "attack" if available_models("attack") else "sqli"
        if query and available_models(atask):
            attack_probs = {k: get_model(atask, k).predict(f"GET {urlsplit(full).path or '/'}",
                                                            unquote_plus(query), kind="sqli")["prob_phishing"]
                            for k in keys if k in available_models(atask)}

        # 3 - page model (hosted app only)
        page, page_probs = None, {}
        if read_it and can_fetch:
            with st.spinner("Reading the page safely as text ..."):
                page = read_page(full)
            if page["ok"] and available_models("page"):
                page_probs = {k: get_model("page", k).predict(page["title"], page["text"],
                                                              kind="page")["prob_phishing"]
                              for k in keys if k in available_models("page")}

        # Phishing verdict: when the page was read, each model's URL and page probabilities
        # are averaged (the best combination on the test pages: fewer misses than either
        # model alone, few false alarms); otherwise the URL model decides alone.
        if page_probs:
            phish_probs = {k: (url_probs[k] + page_probs[k]) / 2 for k in page_probs}
        else:
            phish_probs = url_probs
        is_phish = vote(phish_probs)
        # Attack verdict: the 13 rules decide (0.2% false alarms on real addresses). The
        # attack model, retrained with real parameters, still has more false alarms
        # (about 2-8%), so on its own it only gives a "possible attack" warning.
        is_attack = bool(rules["categories"])
        model_attack = (atask == "attack" and bool(attack_probs) and vote(attack_probs)
                        and not is_attack)

        if is_attack:
            st.error("⛔ **Attack attempt**: this address contains code meant to attack a website.")
        if is_phish:
            st.error("⛔ **Phishing site**: this address shows signs of a phishing or scam page.")
        if model_attack:
            st.warning("⚠️ **Possible attack**: the attack model finds the parameters suspicious, "
                       "but no attack rule matched. Check the address carefully.")
        if not (is_attack or is_phish or model_attack):
            st.success("✅ **No warning signs found.**")

        rows = [{"Check": "1. URL model (address)", **{SHORT[k]: pct(v) for k, v in url_probs.items()},
                 "Result": "phishing" if vote(url_probs) else "looks normal"}]
        rows.append({"Check": "2a. Attack rules", **{SHORT[k]: "" for k in keys},
                     "Result": ", ".join(rules["categories"]) if rules["categories"] else "nothing found"})
        if attack_probs:
            rows.append({"Check": "2b. Attack model (parameters)",
                         **{SHORT[k]: pct(v) for k, v in attack_probs.items()},
                         "Result": ("attack" if vote(attack_probs) else "looks normal")
                         + (" (alone: 'possible attack' only*)" if atask == "attack"
                            else " (information only, not used for the verdict*)")})
        else:
            rows.append({"Check": "2b. Attack model (parameters)", **{SHORT[k]: "" for k in keys},
                         "Result": "not needed: the address has no parameters (?...)"})
        if page_probs:
            rows.append({"Check": "3. Page model (title + text)",
                         **{SHORT[k]: pct(v) for k, v in page_probs.items()},
                         "Result": "phishing" if vote(page_probs) else "looks normal"})
            rows.append({"Check": "1 + 3. Average of URL and page",
                         **{SHORT[k]: pct(v) for k, v in phish_probs.items()},
                         "Result": "phishing" if is_phish else "looks normal"})
        elif page is not None:
            rows.append({"Check": "3. Page model (title + text)", **{SHORT[k]: "" for k in keys},
                         "Result": f"page not checked: {page['error']}"})
        st.markdown("**Each check** (numbers = probability of phishing or attack):")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        if page is not None and page.get("ok"):
            facts = []
            if page["has_password"]:
                facts.append("asks for a **password**")
            if page["external_form"]:
                facts.append("has a form that sends data to **another site**")
            if page["n_iframes"]:
                facts.append(f"embeds **{page['n_iframes']}** frame(s) from elsewhere")
            if page["meta_refresh"]:
                facts.append("**redirects** itself automatically")
            st.caption(f"Page title: *{page['title'][:120] or '(none)'}*"
                       + (" — the page " + "; ".join(facts) + "." if facts else ""))
        if attack_probs and atask == "attack":
            st.caption("*On parameters of real addresses the attack models raise false alarms on "
                       "about 2-8% of normal addresses (DeBERTa 2.3%), the 13 rules on 0.2%. So the "
                       "rules decide whether it is an attack attempt; the model alone only gives a "
                       "'possible attack' warning.")
        elif attack_probs:
            st.caption("*The attack models were trained on requests to one test shop (CSIC 2010). "
                       "On other sites they mark almost any parameter as an attack, so only the 13 "
                       "rules decide whether an address is an attack attempt.")
        if rules["matches"]:
            st.caption("Attack rules matched: " + "; ".join(f"{c}" for c, _ in rules["matches"]))

        if is_attack or is_phish:
            st.warning("Do **not** open this address or enter any details on it. "
                       "If it came in a message, report it to your IT/security team.")
        elif page is None or not page.get("ok"):
            st.info("Only the address was checked, not the page itself, so stay cautious.")
        if len(keys) > 1 and len({vote({k: v}) for k, v in phish_probs.items()}) > 1:
            st.warning("The models disagree about this address — treat it as suspicious.")

    st.caption("Addresses are used only for this check and are not stored. Never test the app with "
               "sites you are not allowed to probe: the attack check only reads the address text.")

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

    p2 = C.RESULTS_DIR / "comparison_phase2"
    if (p2 / "task_metrics.csv").exists():
        st.divider()
        st.markdown("### Phase 2: web addresses, web pages and web attacks")
        st.markdown("Each model on its own task's test set. URL and page test sets are the official "
                    "PhreshPhish test split (pages collected after the training pages).")
        t2 = pd.read_csv(p2 / "task_metrics.csv")
        show = t2[["Task", "Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC",
                   "FN (missed)", "FP (false alarms)", "Test rows"]].copy()
        for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
            show[c] = show[c].round(4)
        st.dataframe(show, hide_index=True, width="stretch")
        for img in ["f1_by_task.png", "email_kept.png"]:
            if (p2 / img).exists():
                st.image(str(p2 / img))
        if (p2 / "attack_rules_vs_models.csv").exists():
            st.markdown("**Attack detection: the 13 rules, each model, and both together**")
            a = pd.read_csv(p2 / "attack_rules_vs_models.csv")
            st.dataframe(a.round(4), hide_index=True, width="stretch")
        if (p2 / "attack_real_params.csv").exists():
            st.markdown("**Attack detection on real web addresses** (normal parameters from real "
                        "addresses, and the same parameters with a held-out attack payload)")
            ar = pd.read_csv(p2 / "attack_real_params.csv")
            st.dataframe(ar.round(4), hide_index=True, width="stretch")
        if (p2 / "url_plus_page.csv").exists():
            st.markdown("**Does reading the page help? URL model, page model and both together**")
            st.dataframe(pd.read_csv(p2 / "url_plus_page.csv").round(4), hide_index=True, width="stretch")
        if (p2 / "significance_pairs.csv").exists():
            st.markdown("**Is the difference real? McNemar test per task**")
            sp = pd.read_csv(p2 / "significance_pairs.csv")
            sp["p-value"] = sp["McNemar p-value"].map(
                lambda v: "< 0.001" if v < 0.001 else (f"{v:.4f}" if v < 0.01 else f"{v:.3f}"))
            sp["Real difference?"] = sp["Significant (p<0.05)"].map(lambda v: "Yes" if v else "No")
            st.dataframe(sp[["Task", "Model A", "Model B", "Only A correct", "Only B correct",
                             "p-value", "Real difference?"]], hide_index=True, width="stretch")
