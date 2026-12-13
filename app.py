import numpy as np
import streamlit as st
from core import incidence, analyze, task1_dependency, task5_eigen, task7_lu
from cases import TOPICS, make_case

st.set_page_config(page_title="Solver SPL Portofolio", layout="wide")

with st.sidebar:
    topic = st.selectbox("Topik", list(TOPICS))
    group = st.text_input("Kode kelompok", value="K01")
    n = st.radio("Ukuran matriks", [4, 5, 6], horizontal=True)

edges, b = make_case(group, topic, n)
A = incidence(n, edges)
res = analyze(A, b)
label = TOPICS[topic]["node"]

st.title(f"Solver SPL · {topic}")
st.write(f"rank(A) = {res['rA']} · rank[A|b] = {res['rAb']} · status: **{res['status']}**")

t1, t5, t7 = st.tabs(["1. Dependensi", "5. Eigen", "7. LU & SVD"])
with t1:
    r = task1_dependency(A)
    st.write(f"Rank = {r['rank']}, dimensi ruang null = {r['nullity']}")
with t5:
    e = task5_eigen(A)
    st.code(np.array2string(np.round(e["vals"], 4)))
    if not e["diagonalizable"]:
        st.warning("Tidak dapat didiagonalisasi.")
with t7:
    d = task7_lu(A)
    st.write(f"Pivot nol di U: {d['zero_pivots']} · nilai singular: {np.round(d['sv'], 4).tolist()}")
