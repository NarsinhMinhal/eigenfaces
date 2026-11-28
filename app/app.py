"""Run from project root:  streamlit run app/app.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
import matplotlib.pyplot as plt
from db import store
from math_engine.pipeline import load_olivetti, evaluate
from math_engine.eigenfaces import project, reconstruct
from ds.knn import predict

st.set_page_config(page_title="Eigenfaces", layout="wide")
st.title("Face Recognition with Eigenfaces")
SIDE = 64

con = store.connect()
if con.execute("SELECT COUNT(*) FROM face_images").fetchone()[0] == 0:
    imgs, labels = load_olivetti()
    store.load_faces(con, imgs, labels)

solver = st.sidebar.radio("Eigen solver", ["eigh", "power"],
                          format_func=lambda s: "numpy eigh" if s == "eigh" else "power iteration + deflation (from scratch)")


@st.cache_data(show_spinner="Training...")
def train(method):
    c = store.connect()
    return evaluate(c, method=method)


mu, W, vals, accs = train(solver)

st.subheader("1. Mean face and top eigenfaces")
fig, axs = plt.subplots(2, 7, figsize=(14, 4))
for ax, im in zip(axs.ravel(), [mu] + [W[:, i] for i in range(13)]):
    ax.imshow(im.reshape(SIDE, SIDE), cmap="gray"); ax.axis("off")
axs[0, 0].set_title("mean")
st.pyplot(fig)

st.subheader("2. Reconstruction from k components")
te_ids, Xte, yte = store.get_split(con, "test")
idx = st.slider("Test face", 0, len(te_ids) - 1, 0)
c = project(Xte[idx], mu, W)
fig, axs = plt.subplots(1, 4, figsize=(10, 3))
axs[0].imshow(Xte[idx].reshape(SIDE, SIDE), cmap="gray"); axs[0].set_title("original")
for ax, k in zip(axs[1:], (5, 20, 50)):
    ax.imshow(reconstruct(c, mu, W, k).reshape(SIDE, SIDE), cmap="gray"); ax.set_title(f"k={k}")
for ax in axs: ax.axis("off")
st.pyplot(fig)

st.subheader("3. Accuracy vs number of components")
ks = sorted(accs)
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(ks, [accs[k] for k in ks], marker="o"); ax.set_xlabel("k"); ax.set_ylabel("accuracy"); ax.grid(alpha=.3)
st.pyplot(fig)

st.subheader("4. Recognise a face")
k = st.slider("Components used", 1, W.shape[1], min(50, W.shape[1]))
tr_ids, Xtr, ytr = store.get_split(con, "train")
pred, nn = predict(c[:k], project(Xtr, mu, W)[:, :k], ytr, 1)
a, b = st.columns(2)
a.image(Xte[idx].reshape(SIDE, SIDE), caption=f"query (true person {yte[idx]})", clamp=True, width=200)
b.image(Xtr[nn[0][1]].reshape(SIDE, SIDE), caption=f"nearest: person {pred}, distance {nn[0][0]:.2f}", clamp=True, width=200)
if pred == yte[idx]:
    st.success("Correct")
else:
    st.error("Wrong")
