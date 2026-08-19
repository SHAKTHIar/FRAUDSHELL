import streamlit as st
import joblib
import os
import datetime
import numpy as np

# ==============================================================================
# Page Configuration
# ==============================================================================
st.set_page_config(
    page_title="FraudShield — Job Posting Fraud Detector",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# Global CSS
# ==============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Geist', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background-color: #f7f9fb;
    color: #191c1e;
}
#MainMenu, footer, header { visibility: hidden; }

.block-container {
    padding-top: 1.75rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* ── Typography & Headers ── */
.fs-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    border-bottom: 1px solid #e0e3e5;
    padding-bottom: 1rem;
    margin-bottom: 2rem;
}
.fs-brand    { font-size: 20px; font-weight: 600; color: #191c1e; letter-spacing: -0.02em; }
.fs-subtitle { font-size: 14px; color: #434655; }
.fs-section-h { font-size: 32px; font-weight: 600; color: #191c1e; letter-spacing: -0.02em; margin-bottom: 0.5rem; margin-top: 1.5rem; line-height: 40px; }
.fs-section-sub { font-size: 14px; color: #434655; margin-bottom: 1.5rem; }

/* ── Cards & Containers ── */
.fs-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 1.5rem;
    box-shadow: 0 1px 2px 0 rgba(15, 23, 42, 0.03);
    margin-bottom: 1rem;
}
.fs-card-title {
    font-size: 14px;
    font-weight: 600;
    color: #191c1e;
    letter-spacing: 0.02em;
    margin-bottom: 1rem;
    border-bottom: 1px solid #f2f4f6;
    padding-bottom: 0.5rem;
}

/* ── Badges ── */
.badge { display: inline-block; padding: 0.25rem 0.75rem; border-radius: 9999px; font-size: 14px; font-weight: 600; }
.badge-high   { background: #ffdad6; color: #93000a; border: 1px solid rgba(186,26,26,0.2); }
.badge-medium { background: #fef7e0; color: #b06000; border: 1px solid rgba(176,96,0,0.2); }
.badge-low    { background: #E2F5EA; color: #0F5132; border: 1px solid rgba(15,81,50,0.2); }

/* ── Animated Probability Bar ── */
.prob-container {
    position: relative;
    width: 100%;
    height: 8px;
    background: #e0e3e5;
    border-radius: 9999px;
    overflow: hidden;
    margin: 0.5rem 0 1rem 0;
}
.prob-fill {
    position: absolute;
    top: 0; left: 0; height: 100%;
    border-radius: 9999px;
    transition: width 1.5s cubic-bezier(0.4, 0, 0.2, 1);
}
.prob-fill-high   { background: #ba1a1a; }
.prob-fill-medium { background: #b06000; }
.prob-fill-low    { background: #0F5132; }
.prob-marker {
    position: absolute;
    top: 0; width: 1px; height: 100%; background: #ffffff;
}

/* ── Metric grid (Side/Top metrics) ── */
.fs-metric-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 2rem; }
.fs-metric { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 4px; padding: 1.2rem; }
.fs-metric-val { font-size: 24px; font-weight: 600; color: #191c1e; }
.fs-metric-lbl { font-size: 14px; color: #434655; margin-top: 0.25rem; line-height: 20px; }

/* ── Animations ── */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}
.animate-result { animation: fadeInUp 0.5s ease-out forwards; }

/* ── Counters ── */
.fs-counter { font-size: 12px; color: #737686; text-align: right; margin-top: -0.4rem; margin-bottom: 0.5rem; }
.fs-counter-warn { font-size: 12px; color: #ba1a1a; text-align: right; margin-top: -0.4rem; margin-bottom: 0.5rem; }

/* ── Feature bars ── */
.feat-bar-pos { background: #ba1a1a; height: 8px; border-radius: 2px; }
.feat-bar-neg { background: #0F5132; height: 8px; border-radius: 2px; }

/* ── Footer ── */
.fs-footer { font-size: 12px; color: #737686; text-align: center; padding-top: 1.5rem; border-top: 1px solid #e2e8f0; margin-top: 2rem; }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# Load Model and Vectorizer
# ==============================================================================
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    for fname in ("model.pkl", "vectorizer.pkl"):
        if not os.path.exists(fname):
            st.error(f"Required file '{fname}' not found. Run train.py first.")
            st.stop()
    try:
        return joblib.load("model.pkl"), joblib.load("vectorizer.pkl")
    except Exception as exc:
        st.error(f"Failed to load artifacts: {exc}")
        st.stop()

model, vectorizer = load_artifacts()
FEATURE_NAMES = np.array(vectorizer.get_feature_names_out())
COEF = model.coef_[0]

# ==============================================================================
# Constants
# ==============================================================================
MIN_COMBINED_CHARS = 30
MAX_CHARS = 4000

SAMPLE_REAL = {
    "title": "Software Engineer II — Backend",
    "description": (
        "We are looking for an experienced backend software engineer to join our "
        "infrastructure team. You will design and maintain high-throughput data "
        "pipelines, contribute to system architecture decisions, and mentor junior "
        "engineers. The role is hybrid (3 days on-site, 2 remote) based in our "
        "London office. Salary range: £65,000–£80,000 dependent on experience."
    ),
    "requirements": (
        "Bachelor's degree in Computer Science, Engineering, or equivalent practical "
        "experience. 4+ years of professional experience in backend development. "
        "Proficiency in Python or Go. Familiarity with PostgreSQL and Redis. "
        "Experience with containerised deployments (Docker/Kubernetes). "
        "Strong written and verbal communication skills."
    ),
}

SAMPLE_FAKE = {
    "title": "Data Entry Clerk — Work From Home",
    "description": (
        "We are urgently hiring data entry clerks to work remotely from anywhere. "
        "No experience required. Earn $500–$800 per week guaranteed. "
        "Immediate start available. Training is provided at no cost to you. "
        "Limited positions available — apply now before they are gone. "
        "Do not miss this opportunity to work on your own schedule."
    ),
    "requirements": (
        "No qualifications needed. Must be 18 or older. "
        "Send your personal details and a copy of your ID to begin. "
        "You will need to provide a bank account for direct deposit of your weekly earnings. "
        "Contact us via WhatsApp or Telegram only. No phone calls."
    ),
}

# ==============================================================================
# Session State
# ==============================================================================
if "history" not in st.session_state:
    st.session_state.history = []
if "history_expanded" not in st.session_state:
    st.session_state.history_expanded = {}

# Resolve pending text injections BEFORE any widget is instantiated
for field in ("title", "description", "requirements"):
    pkey = f"_pending_{field}"
    wkey = f"field_{field}"
    if pkey in st.session_state:
        st.session_state[wkey] = st.session_state.pop(pkey)

# ==============================================================================
# Helpers
# ==============================================================================
def risk_tier(prob):
    if prob >= 0.50:
        return "High", "badge-high", "fs-bar-high"
    if prob >= 0.25:
        return "Medium", "badge-medium", "fs-bar-medium"
    return "Low", "badge-low", "fs-bar-low"


def get_ml_features(input_vec, top_n=5):
    input_arr = input_vec.toarray()[0]
    contributions = input_arr * COEF
    present = np.where(input_arr > 0)[0]
    if len(present) == 0:
        return []
    ranked = present[np.argsort(np.abs(contributions[present]))[::-1]][:top_n]
    return [{"word": FEATURE_NAMES[i], "contribution": float(contributions[i]),
             "tfidf": float(input_arr[i])} for i in ranked]


def detect_signals(text):
    """Return list of (name, severity, plain-English sentence) tuples."""
    tl = text.lower()
    signals = []

    urgency = ["urgent", "urgently", "immediately", "apply now", "limited positions",
               "do not miss", "before they are gone", "act now"]
    if any(w in tl for w in urgency):
        signals.append(("Urgency language", "high",
            "This posting uses urgent or high-pressure language — a common tactic in job scams "
            "designed to stop you from researching the employer carefully before applying."))

    earnings = ["guaranteed", "earn $", "earn up to", "per week guaranteed",
                "make money", "income guaranteed", "$500", "$800", "$1000"]
    if any(w in tl for w in earnings):
        signals.append(("Unrealistic earnings claim", "high",
            "This posting promises specific guaranteed earnings. Legitimate employers state "
            "salary ranges; they do not guarantee weekly income figures before employment begins."))

    personal = ["send your", "copy of your id", "personal details",
                "bank account", "wire transfer", "direct deposit"]
    if any(w in tl for w in personal):
        signals.append(("Request for personal or financial information", "high",
            "This posting asks for personal identification or bank details. Legitimate employers "
            "only request this information after an offer has been made, through secure official channels."))

    contact = ["whatsapp only", "telegram only", "whatsapp or telegram", "no phone calls"]
    if any(w in tl for w in contact):
        signals.append(("Non-standard contact method", "high",
            "This posting restricts contact to informal messaging platforms. Legitimate recruiters "
            "use company email addresses and are reachable by phone or official channels."))

    no_exp = ["no experience required", "no experience needed", "no qualifications needed"]
    if any(w in tl for w in no_exp):
        signals.append(("No qualifications required", "medium",
            "Most real jobs specify minimum skills or experience. Postings that require nothing "
            "often use this claim to attract a large pool of applicants for fraudulent purposes."))

    remote = ["work from home", "work from anywhere", "fully remote"]
    if any(w in tl for w in remote):
        signals.append(("Unverified remote arrangement", "medium",
            "This posting offers fully remote work without specifying a company location, team "
            "structure, or office. This is common in fraudulent postings and warrants verification."))

    return signals


def word_char_count(text):
    words = len(text.split()) if text.strip() else 0
    return words, len(text)


# ==============================================================================
# Sidebar
# ==============================================================================
with st.sidebar:
    st.markdown("#### About FraudShield")
    st.markdown(
        "FraudShield analyses job posting text and returns an estimated fraud-risk score. "
        "Results are probabilistic — they reflect learned patterns, not definitive "
        "determinations of fraud."
    )
    st.divider()
    st.markdown("#### Model Details")
    details = {
        "Training samples": "17,880",
        "Fraudulent in dataset": "4.84% (866)",
        "Algorithm": "Logistic Regression",
        "Features": "TF-IDF (5,000 terms)",
        "Test accuracy": "95.27%",
        "Fraud recall": "82.66%",
        "Fraud precision": "50.71%",
        "F1-score (fraud)": "0.63",
        "Decision threshold": "50%",
    }
    for k, v in details.items():
        st.markdown(
            f"<div style='display:flex;justify-content:space-between;font-size:0.8rem;"
            f"padding:3px 0;border-bottom:1px solid #f1f3f4'>"
            f"<span style='color:#5f6368'>{k}</span>"
            f"<span style='font-weight:600;color:#202124'>{v}</span></div>",
            unsafe_allow_html=True,
        )
    st.divider()
    with st.expander("Confusion Matrix (test set)", expanded=False):
        st.markdown("""
        <table class="cm-table">
            <tr><th></th><th>Predicted Legit.</th><th>Predicted Fraud</th></tr>
            <tr><td><b>Actual Legit.</b></td><td class="cm-tn">3,264 (TN)</td><td class="cm-fp">139 (FP)</td></tr>
            <tr><td><b>Actual Fraud</b></td><td class="cm-fn">30 (FN)</td><td class="cm-tp">143 (TP)</td></tr>
        </table>
        <div style="font-size:0.73rem;color:#5f6368;margin-top:0.5rem">
        At 50% threshold: catches 143 of 173 fraudulent postings,
        but 139 of 282 flagged postings are false positives.
        </div>""", unsafe_allow_html=True)
    st.caption("Version 1.0 — Logistic Regression + TF-IDF")

# ==============================================================================
# Header
# ==============================================================================
st.markdown(
    '<div class="fs-header">'
    '<div class="fs-brand">FraudShield</div>'
    '<div class="fs-subtitle">Job Posting Fraud Detector</div>'
    '</div>',
    unsafe_allow_html=True,
)

# ==============================================================================
# Input Section & Welcome
# ==============================================================================
st.markdown('<div class="fs-section-h">Check a job posting</div>', unsafe_allow_html=True)
st.markdown('<div class="fs-section-sub">Assess potential fraud risk before you apply.</div>', unsafe_allow_html=True)

# Main Input Card
with st.container(border=True):
    b1, b2, b3, b4 = st.columns([1.4, 1.5, 1.65, 1])
    with b1:
        analyze_clicked = st.button("Analyze Posting", type="primary", use_container_width=True)
    with b2:
        if st.button("Load Real Sample", type="secondary", use_container_width=True):
            st.session_state["_pending_title"]       = SAMPLE_REAL["title"]
            st.session_state["_pending_description"] = SAMPLE_REAL["description"]
            st.session_state["_pending_requirements"] = SAMPLE_REAL["requirements"]
            st.rerun()
    with b3:
        if st.button("Load Suspicious Sample", type="secondary", use_container_width=True):
            st.session_state["_pending_title"]       = SAMPLE_FAKE["title"]
            st.session_state["_pending_description"] = SAMPLE_FAKE["description"]
            st.session_state["_pending_requirements"] = SAMPLE_FAKE["requirements"]
            st.rerun()
    with b4:
        if st.button("Clear All", type="secondary", use_container_width=True):
            for f in ("title", "description", "requirements"):
                st.session_state[f"_pending_{f}"] = ""
            st.rerun()

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

    title_input = st.text_input(
        "Job Title",
        placeholder="e.g. Software Engineer, Marketing Coordinator",
        key="field_title",
    )
    desc_input = st.text_area(
        "Job Description",
        placeholder="Paste the full job description here...",
        height=160,
        max_chars=MAX_CHARS,
        key="field_description",
    )
    req_input = st.text_area(
        "Requirements",
        placeholder="Paste requirements, qualifications, and skills here...",
        height=130,
        max_chars=MAX_CHARS,
        key="field_requirements",
    )

    combined_raw = f"{title_input} {desc_input} {req_input}"
    total_words, total_chars = word_char_count(combined_raw)
    desc_words, desc_chars   = word_char_count(desc_input or "")
    req_words, req_chars     = word_char_count(req_input or "")

# ==============================================================================
# Prediction Logic
# ==============================================================================
if analyze_clicked:
    combined_text = combined_raw.strip()

    if len(combined_text) < MIN_COMBINED_CHARS:
        st.warning(
            f"Please provide more text (at least {MIN_COMBINED_CHARS} characters total) "
            "for a meaningful analysis."
        )
    else:
        try:
            input_vec  = vectorizer.transform([combined_text])
            prob       = float(model.predict_proba(input_vec)[0][1])
            pct        = prob * 100
            confidence = max(prob, 1 - prob) * 100
            tier, badge_cls, bar_cls = risk_tier(prob)
            ml_features = get_ml_features(input_vec, top_n=5)
            signals     = detect_signals(combined_text)

            # ── Verdict strings ────────────────────────────────────────────────
            if tier == "High":
                verdict_headline = "DO NOT APPLY — HIGH FRAUD RISK"
                verdict_bg     = "#fce8e6"
                verdict_border = "#c5221f"
                verdict_color  = "#c5221f"
                verdict_short  = "Fraudulent"
            elif tier == "Medium":
                verdict_headline = "PROCEED WITH CAUTION — MEDIUM RISK"
                verdict_bg     = "#fef7e0"
                verdict_border = "#b06000"
                verdict_color  = "#b06000"
                verdict_short  = "Review Required"
            else:
                verdict_headline = "APPEARS LEGITIMATE — LOW RISK"
                verdict_bg     = "#e6f4ea"
                verdict_border = "#137333"
                verdict_color  = "#137333"
                verdict_short  = "Legitimate"

            # ── Next steps, tier-specific ──────────────────────────────────────
            if tier == "High":
                next_steps = [
                    ("Do not send money or personal documents",
                     "No legitimate employer asks for payment, your bank details, or ID before you are hired."),
                    ("Verify the company independently",
                     "Search the company name on LinkedIn or your national business registry. Confirm the recruiter's email matches the company domain."),
                    ("Search for reviews and warnings",
                     "Search the company name with 'scam' or 'review'. Check Glassdoor, Trustpilot, or job forum threads."),
                    ("Report the posting",
                     "Report it to the platform where you found it and to your national consumer protection agency."),
                ]
            elif tier == "Medium":
                next_steps = [
                    ("Verify the company before applying",
                     "Confirm the company exists on LinkedIn or a business registry. Check the recruiter's email matches the company domain."),
                    ("Ask clarifying questions",
                     "A legitimate employer will answer questions about the role and hiring process clearly, without pressure."),
                    ("Never pay upfront fees",
                     "No legitimate employer asks you to pay for equipment, training, or background checks before starting."),
                ]
            else:
                next_steps = [
                    ("Still verify before sharing personal details",
                     "Even low-risk postings can be fraudulent. Confirm the company exists before submitting your CV."),
                    ("Apply through official channels",
                     "Use the company's own careers page rather than a third-party link where possible."),
                    ("Trust your instincts",
                     "If anything about the hiring process feels unusual or rushed, ask questions or disengage."),
                ]

            st.markdown('<div class="animate-result" style="margin-top:2rem;">', unsafe_allow_html=True)
            left_col, right_col = st.columns([1, 1.2], gap="medium")

            # ── LEFT: Assessment & Animated Bar ───────────────────────────────
            with left_col:
                import time
                anim_id = int(time.time() * 1000)
                fill_color_cls = "prob-fill-high" if tier == "High" else "prob-fill-medium" if tier == "Medium" else "prob-fill-low"

                html_card_1 = (
                    f'<div class="fs-card">'
                    f'<div style="font-size:12px;font-weight:600;color:#737686;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:0.5rem">Estimated Fraud Risk</div>'
                    f'<div style="display:flex;align-items:center;gap:1rem;margin-bottom:1.5rem">'
                    f'<span style="font-size:48px;font-weight:700;line-height:1;color:#191c1e">{pct:.1f}%</span>'
                    f'<span class="badge {badge_cls}">{tier} RISK</span>'
                    f'</div>'
                    f'<style>'
                    f'@keyframes fillBarAnim_{anim_id} {{ from {{ width: 0%; }} to {{ width: {pct}%; }} }}'
                    f'.animate-bar-width_{anim_id} {{ animation: fillBarAnim_{anim_id} 1.5s cubic-bezier(0.4, 0, 0.2, 1) forwards; }}'
                    f'</style>'
                    f'<div style="display:flex;justify-content:space-between;font-size:12px;color:#737686;margin-bottom:4px;padding:0 4px">'
                    f'<span>LOW</span><span>MEDIUM</span><span>HIGH</span>'
                    f'</div>'
                    f'<div class="prob-container">'
                    f'<div class="prob-fill {fill_color_cls} animate-bar-width_{anim_id}"></div>'
                    f'<div class="prob-marker" style="left: 33%;"></div>'
                    f'<div class="prob-marker" style="left: 66%;"></div>'
                    f'</div>'
                    f'<div style="border-top:1px solid #e0e3e5;margin-top:1.5rem;padding-top:1rem">'
                    f'<div style="display:flex;justify-content:space-between;margin-bottom:0.5rem">'
                    f'<span style="font-size:14px;color:#434655">Model Confidence</span>'
                    f'<span style="font-size:14px;font-weight:600;color:#191c1e">{confidence:.1f}%</span>'
                    f'</div>'
                    f'<div style="display:flex;justify-content:space-between;margin-bottom:0.5rem">'
                    f'<span style="font-size:14px;color:#434655">Decision Threshold</span>'
                    f'<span style="font-size:14px;font-weight:600;color:#191c1e">50.0%</span>'
                    f'</div>'
                    f'<div style="font-size:12px;color:#737686;margin-top:1rem;line-height:1.5">'
                    f'Postings with fraud probability above 50% are classified as fraudulent based on historical training data.'
                    f'</div>'
                    f'</div>'
                    f'</div>'
                )
                st.markdown(html_card_1, unsafe_allow_html=True)

                # 4. What to do next
                html_card_2 = (
                    f'<div class="fs-card" style="margin-top:1rem">'
                    f'<div style="font-size:16px;font-weight:600;color:#191c1e;margin-bottom:1rem">What to do next</div>'
                )
                for step_title, step_detail in next_steps:
                    html_card_2 += (
                        f'<div style="margin-bottom:1rem;padding-left:1rem;border-left:2px solid #e2e8f0">'
                        f'<div style="font-size:14px;font-weight:600;color:#191c1e;margin-bottom:0.25rem">{step_title}</div>'
                        f'<div style="font-size:14px;color:#434655;line-height:1.5">{step_detail}</div>'
                        f'</div>'
                    )
                html_card_2 += '</div>'
                st.markdown(html_card_2, unsafe_allow_html=True)

            # ── RIGHT: Plain-English signals first, ML in expander ────────────
            with right_col:

                # A. Why it raised concern — plain English, colored cards
                html_card_3 = (
                    f'<div class="fs-card">'
                    f'<div style="font-size:16px;font-weight:600;color:#191c1e;margin-bottom:1rem">Why this posting raised concern</div>'
                )

                if signals:
                    color_map = {
                        "high":   ("#ffdad6", "rgba(186,26,26,0.2)"),
                        "medium": ("#fef7e0", "rgba(176,96,0,0.2)"),
                        "low":    ("#E2F5EA", "rgba(15,81,50,0.2)"),
                    }
                    for name, severity, explanation in signals:
                        bg, border = color_map.get(severity, color_map["medium"])
                        html_card_3 += (
                            f'<div style="background:{bg};border:1px solid {border};'
                            f'border-radius:4px;padding:1rem;margin-bottom:0.75rem">'
                            f'<div style="font-size:14px;font-weight:600;color:#191c1e;'
                            f'margin-bottom:0.25rem">{name}</div>'
                            f'<div style="font-size:14px;color:#434655;line-height:1.5">'
                            f'{explanation}</div></div>'
                        )
                else:
                    html_card_3 += (
                        f'<div style="background:#E2F5EA;border:1px solid rgba(15,81,50,0.2);'
                        f'border-radius:4px;padding:1rem;margin-bottom:0.75rem">'
                        f'<div style="font-size:14px;font-weight:600;color:#0F5132">'
                        f'No suspicious patterns detected</div>'
                        f'<div style="font-size:14px;color:#434655;margin-top:0.25rem">'
                        f'No high-risk phrases were found. The model score is based on overall '
                        f'vocabulary patterns rather than specific flagged phrases.</div></div>'
                    )
                html_card_3 += '</div>'
                st.markdown(html_card_3, unsafe_allow_html=True)

                # B. Technical ML details — hidden for non-technical users
                with st.expander("View technical details (ML model features)", expanded=False):
                    st.markdown(
                        '<div style="font-size:14px;color:#434655;margin-bottom:1rem">'
                        'The following terms had the strongest influence on the model score '
                        'for this input. Contribution = TF-IDF weight x logistic regression '
                        'coefficient. Positive values push toward Fraudulent.'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                    if ml_features:
                        max_abs = max(abs(f["contribution"]) for f in ml_features) or 1.0
                        for feat in ml_features:
                            pct_bar   = abs(feat["contribution"]) / max_abs * 100
                            direction = "toward fraud" if feat["contribution"] > 0 else "toward legitimate"
                            sign      = "+" if feat["contribution"] > 0 else ""
                            bar_color = "feat-bar-pos" if feat["contribution"] > 0 else "feat-bar-neg"
                            st.markdown(
                                f'<div style="margin-bottom:1rem">'
                                f'<div style="display:flex;justify-content:space-between;'
                                f'font-size:14px;margin-bottom:0.25rem">'
                                f'<span style="font-weight:600;color:#191c1e">{feat["word"]}</span>'
                                f'<span style="color:#737686">{sign}{feat["contribution"]:.3f} ({direction})</span>'
                                f'</div>'
                                f'<div style="background:#e0e3e5;border-radius:2px;height:8px">'
                                f'<div class="{bar_color}" style="width:{pct_bar:.0f}%"></div>'
                                f'</div></div>',
                                unsafe_allow_html=True,
                            )
                    else:
                        st.markdown(
                            '<div style="font-size:14px;color:#737686">'
                            'No vocabulary-matched terms found in this input.</div>',
                            unsafe_allow_html=True,
                        )
                    st.markdown(
                        '<div style="font-size:12px;color:#737686;margin-top:0.5rem">'
                        'Individual term contributions are post-hoc approximations. '
                        'The final score is determined by all terms jointly.</div>',
                        unsafe_allow_html=True,
                    )

                # (Expander is already a native Streamlit widget, so it doesn't need to be in the HTML card)

            st.markdown('</div>', unsafe_allow_html=True) # Close animate-result wrapper
            st.markdown(
                '<div style="font-size:0.72rem;color:#9aa0a6;border-top:1px solid #f1f3f4;'
                'margin-top:0.5rem;padding-top:0.55rem">'
                '<b>Disclaimer:</b> Trained on 17,880 job postings (4.84% fraudulent). '
                '50.71% precision — approximately 1 in 2 flagged postings may be false positives. '
                'Results should be independently verified before action.'
                '</div>',
                unsafe_allow_html=True,
            )

            # Save to history
            history_id = datetime.datetime.now().strftime("%H%M%S%f")
            st.session_state.history.insert(0, {
                "id": history_id,
                "time": datetime.datetime.now().strftime("%H:%M:%S"),
                "title": (title_input[:45] + "...") if len(title_input) > 45 else (title_input or "(no title)"),
                "prob": prob,
                "pct": f"{pct:.1f}%",
                "tier": tier,
                "badge_cls": badge_cls,
                "verdict": verdict_headline,
                "ml_features": ml_features,
                "signals": signals,
            })
            st.session_state.history = st.session_state.history[:10]

        except Exception as exc:
            st.error(f"An error occurred during analysis: {exc}")

# ==============================================================================
# History Section
# ==============================================================================
if st.session_state.history:
    st.markdown('<div class="fs-section-h" style="margin-top:3rem;">Recent Analyses</div>', unsafe_allow_html=True)
    st.markdown('<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:4px;display:flex;flex-direction:column;">', unsafe_allow_html=True)

    for i, entry in enumerate(st.session_state.history):
        eid      = entry["id"]
        expanded = st.session_state.history_expanded.get(eid, False)
        
        border_b = "border-bottom:1px solid #f2f4f6;" if i < len(st.session_state.history) - 1 else ""

        if "High" in entry["tier"]:
            vc = "#c5221f"
            bg = "#ffdad6"
            bc = "rgba(186,26,26,0.2)"
        elif "Medium" in entry["tier"]:
            vc = "#b06000"
            bg = "#fef7e0"
            bc = "rgba(176,96,0,0.2)"
        else:
            vc = "#0F5132"
            bg = "#E2F5EA"
            bc = "rgba(15,81,50,0.2)"

        st.markdown(
            f'<div style="display:flex;align-items:center;justify-content:space-between;padding:1rem 1.5rem;{border_b}">'
            f'<div style="display:flex;flex-direction:column;gap:4px">'
            f'<span style="font-size:14px;font-weight:600;color:#191c1e">{entry["title"]}</span>'
            f'<span style="font-size:12px;color:#434655">Probability: {entry["pct"]}</span>'
            f'</div>'
            f'<div style="display:flex;align-items:center;gap:1rem">'
            f'<span style="padding:0.25rem 0.5rem;border-radius:4px;background:{bg};color:{vc};font-size:12px;font-weight:600;border:1px solid {bc}">{entry["tier"]} Risk</span>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        dc, _ = st.columns([1, 6])
        with dc:
            # We'll use a standard Streamlit button for the expander toggle to keep logic simple
            if st.button("Hide Details" if expanded else "View Details", key=f"expand_{eid}", type="secondary", use_container_width=True):
                st.session_state.history_expanded[eid] = not expanded
                st.rerun()

        if expanded:
            with st.container(border=False):
                st.markdown(
                    f'<div style="padding:1rem 1.5rem;background:#f7f9fb;border-bottom:1px solid #e2e8f0;margin-top:-1rem;">'
                    f'<div style="font-size:14px;color:#191c1e;margin-bottom:0.5rem">'
                    f'Verdict: <b style="color:{vc}">{entry["verdict"]}</b></div>',
                    unsafe_allow_html=True,
                )
                if entry.get("signals"):
                    st.markdown("**Indicators detected:**")
                    for name, _, explanation in entry["signals"]:
                        st.markdown(f"<span style='font-size:14px;color:#434655;'>- **{name}** — {explanation}</span>", unsafe_allow_html=True)
                if entry.get("ml_features"):
                    st.markdown("**Top ML features:**")
                    for feat in entry["ml_features"]:
                        sign = "+" if feat["contribution"] > 0 else ""
                        st.markdown(f"<span style='font-size:14px;color:#434655;'>- `{feat['word']}` {sign}{feat['contribution']:.3f}</span>", unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    if st.button("Clear All History", type="secondary"):
        st.session_state.history = []
        st.session_state.history_expanded = {}
        st.rerun()

# ==============================================================================
# Footer
# ==============================================================================
st.markdown(
    "<div class='fs-footer'>"
    "&copy; 2026 FraudShield &nbsp;|&nbsp; "
    "Logistic Regression + TF-IDF &nbsp;|&nbsp; "
    "82.66% fraud recall at 50% threshold &nbsp;|&nbsp; "
    "Results are probabilistic estimates, not determinations of fraud"
    "</div>",
    unsafe_allow_html=True,
)
