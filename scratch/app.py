# app.py
import streamlit as st
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.agent import ask_detailed

st.title("Mortgage rule checker")

question = st.text_input("Ask about mortgage rules")

if st.button("Ask"):
    out = ask_detailed(question)
    if out["refused"]:
        st.warning(out["answer"])
    else:
        st.write(out["answer"])
        st.write(out["answer"])
        st.caption("Sources: " + ", ".join(out["cited_ids"]))