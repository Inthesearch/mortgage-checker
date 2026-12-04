import os

import streamlit as st

try:  # Streamlit Cloud: secrets -> environment, before anything imports src
    for key, value in st.secrets.items():
        os.environ.setdefault(key, str(value))
except Exception:
    pass  # running locally: the variables are already in the environment

from src.agent import ask_detailed, run_detailed  # noqa: E402
def safe_call(fn, arg, spinner_text):
    """Run an agent call, turning a crash into a friendly message."""
    try:
        with st.spinner(spinner_text):
            return fn(arg)
    except Exception as e:
        st.error("The model service isn't reachable right now. Please try again in a moment.")
        st.caption(f"({type(e).__name__})")
        return None

st.set_page_config(page_title="Mortgage rule checker")
st.title("Mortgage rule checker")
st.caption("Portfolio project on public OSFI and CMHC documents. Not financial advice.")

question = st.text_input("Ask about mortgage rules",
                         placeholder="What is the stress-test floor rate?")

if st.button("Ask", disabled=not question.strip()):

    out = safe_call(ask_detailed, question, "Searching the documents...")
    if out is None:
        st.stop()

    if out["answer"].startswith("ERROR:"):
        st.error(out["answer"])
    elif out.get("refused"):
        st.warning(out["answer"])
    else:
        st.write(out["answer"])
        if out.get("cited_ids"):
            st.caption("Chunks cited: " + ", ".join(out["cited_ids"]))
        if not out.get("citations_ok", True):
            st.error("Citation check failed: the answer cited a chunk that wasn't retrieved.")


st.divider()
st.subheader("Check an application")

application = st.text_area(
    "Paste the application",
    height=160,
    placeholder="Gross salary $120,000. House $500,000 with $100,000 down. "
                "4% fixed, 25 years. Property tax $3,600/year, heating $100/month. "
                "Car loan $500/month. No condo fees.",
)

if st.button("Assess", disabled=not application.strip()):
    out = safe_call(run_detailed, application, "Running the stress test...")
    if out is None:
        st.stop()

    if out["refused"]:
        st.warning(out["answer"])
        if out["reason"] not in out["answer"]:
            st.caption(f"Reason: {out['reason']}")
    else:
        st.write(out["answer"])
        with st.expander("Calculated figures"):
            st.json(out["result"])