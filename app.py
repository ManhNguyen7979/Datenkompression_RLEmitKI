
import streamlit as st

st.set_page_config(
    page_title="Datenkompression – Weitere KI-Modelle",
    layout="wide",
)

st.title("Weitere Ergebnisse mit anderen Deep-Learning-Modellen")
st.caption("Vergleich von DnCNN, MPRNet und SwinIR")

st.iframe(
    "/app/static/index.html",
    height=900,
)
