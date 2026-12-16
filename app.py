import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ------------------------------------------------------------------
# KONFIGURASI HALAMAN
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Classification",
    page_icon="🎓",
    layout="wide",
)

DATA_PATH = "StudentsPerformance.csv"
CAT_COLS = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
]
SCORE_COLS = ["math score", "reading score", "writing score"]


# ------------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------------
@st.cache_data
def load_data(file):
    return pd.read_csv(file)


def get_dataframe():
    uploaded = st.sidebar.file_uploader("Upload CSV (opsional)", type=["csv"])
    if uploaded is not None:
        return load_data(uploaded)
    if os.path.exists(DATA_PATH):
        return load_data(DATA_PATH)
    return None


# ------------------------------------------------------------------
# MODEL
# ------------------------------------------------------------------
def build_model(name, num_cols, cat_cols):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
    }
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    return Pipeline([("pre", pre), ("clf", models[name])])


@st.cache_resource
def train_model(df, model_name, threshold, test_size):
    data = df.copy()
    data["target"] = (data["math score"] >= threshold).astype(int)
    num_cols = ["reading score", "writing score"]
    X = data[CAT_COLS + num_cols]
    y = data["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    pipe = build_model(model_name, num_cols, CAT_COLS)
    pipe.fit(X_train, y_train)
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
    return pipe, X_train, X_test, y_train, y_test, cv


# ------------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------------
st.sidebar.title("Pengaturan")
df = get_dataframe()

if df is None:
    st.title("Klasifikasi Kelulusan Nilai Matematika Siswa")
    st.warning(
        f"File `{DATA_PATH}` tidak ditemukan. Letakkan dataset di folder yang sama "
        "dengan app.py, atau upload CSV lewat sidebar."
    )
    st.stop()

missing = [c for c in CAT_COLS + SCORE_COLS if c not in df.columns]
if missing:
    st.error(f"Kolom berikut tidak ada di dataset: {missing}")
    st.stop()

model_name = st.sidebar.selectbox(
    "Pilih model",
    ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors"],
)
threshold = st.sidebar.slider("Batas kelulusan (math score ≥)", 40, 90, 60, 5)
test_size = st.sidebar.slider("Ukuran data uji", 0.1, 0.4, 0.2, 0.05)

# ------------------------------------------------------------------
# HEADER
# ------------------------------------------------------------------
st.title(" Klasifikasi Kelulusan Nilai Matematika Siswa")
st.caption(
    "Dataset: Students Performance in Exams | "
    "Tujuan: memprediksi apakah siswa LULUS atau TIDAK LULUS pada nilai matematika."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Dataset", "EDA", "Preprocessing", "Evaluasi Model", "Prediksi"]
)

# ------------------------------------------------------------------
# TAB 1: DATASET
# ------------------------------------------------------------------
with tab1:
    st.subheader("Gambaran Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", df.shape[0])
    c2.metric("Jumlah kolom", df.shape[1])
    c3.metric("Missing value", int(df.isna().sum().sum()))

    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("**Tipe data**")
    st.dataframe(
        pd.DataFrame({"dtype": df.dtypes.astype(str), "nunique": df.nunique()}),
        use_container_width=True,
    )
    st.markdown("**Statistik deskriptif**")
    st.dataframe(df.describe(), use_container_width=True)

# ------------------------------------------------------------------
# TAB 2: EDA
# ------------------------------------------------------------------
with tab2:
    st.subheader("Exploratory Data Analysis")

    st.markdown("#### Distribusi nilai")
    col = st.selectbox("Pilih nilai", SCORE_COLS)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.histplot(df[col], bins=20, kde=True, ax=ax)
    ax.axvline(threshold, color="red", linestyle="--", label=f"Batas = {threshold}")
    ax.legend()
    st.pyplot(fig)

    st.markdown("#### Nilai berdasarkan kategori")
    cat = st.selectbox("Pilih kategori", CAT_COLS)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x=cat, y=col, ax=ax)
    plt.xticks(rotation=30, ha="right")
    st.pyplot(fig)

    st.markdown("#### Korelasi antar nilai")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(df[SCORE_COLS].corr(), annot=True, cmap="Blues", fmt=".2f", ax=ax)
    st.pyplot(fig)

    st.markdown("#### Proporsi kelas target")
    target_counts = (df["math score"] >= threshold).map({True: "Lulus", False: "Tidak Lulus"})
    fig, ax = plt.subplots(figsize=(4, 3))
    target_counts.value_counts().plot(kind="bar", color=["#4C9F70", "#D9534F"], ax=ax)
    ax.set_ylabel("Jumlah siswa")
    plt.xticks(rotation=0)
    st.pyplot(fig)

# ------------------------------------------------------------------
# TRAIN
# ------------------------------------------------------------------
pipe, X_train, X_test, y_train, y_test, cv = train_model(
    df, model_name, threshold, test_size
)
y_pred = pipe.predict(X_test)
y_proba = pipe.predict_proba(X_test)[:, 1]

# ------------------------------------------------------------------
# TAB 3: PREPROCESSING
# ------------------------------------------------------------------
with tab3:
    st.subheader("Tahapan Preprocessing")
    st.markdown(
        f"""
1. **Pembuatan target**: `Lulus = 1` jika *math score* ≥ **{threshold}**, selain itu `0`.
2. **Fitur**: 5 kolom kategorikal + *reading score* + *writing score*
   (*math score* tidak dipakai sebagai fitur agar tidak terjadi data leakage).
3. **Encoding**: `OneHotEncoder` untuk kolom kategorikal.
4. **Scaling**: `StandardScaler` untuk kolom numerik.
5. **Split data**: {int((1 - test_size) * 100)}% latih dan {int(test_size * 100)}% uji (stratified, `random_state=42`).
"""
    )
    c1, c2 = st.columns(2)
    c1.metric("Data latih", X_train.shape[0])
    c2.metric("Data uji", X_test.shape[0])
    st.markdown("**Contoh data latih**")
    st.dataframe(X_train.head(), use_container_width=True)

# ------------------------------------------------------------------
# TAB 4: EVALUASI
# ------------------------------------------------------------------
with tab4:
    st.subheader(f"Evaluasi Model: {model_name}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
    m2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.3f}")
    m3.metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0):.3f}")
    m4.metric("F1-score", f"{f1_score(y_test, y_pred, zero_division=0):.3f}")
    m5.metric("ROC-AUC", f"{roc_auc_score(y_test, y_proba):.3f}")

    st.write(
        f"Cross-validation (5-fold) pada data latih: "
        f"**{cv.mean():.3f}** ± {cv.std():.3f}"
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion Matrix**")
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            display_labels=["Tidak Lulus", "Lulus"],
            cmap="Blues",
            ax=ax,
        )
        st.pyplot(fig)
    with right:
        st.markdown("**Kurva ROC**")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_proba):.3f}")
        ax.plot([0, 1], [0, 1], "k--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend()
        st.pyplot(fig)

    st.markdown("**Classification report**")
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Tidak Lulus", "Lulus"],
        output_dict=True,
        zero_division=0,
    )
    st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

    # Perbandingan semua model
    st.markdown("#### Perbandingan semua model")
    rows = []
    for name in ["Logistic Regression", "Decision Tree", "Random Forest", "K-Nearest Neighbors"]:
        p, _, xt, _, yt, _ = train_model(df, name, threshold, test_size)
        pr = p.predict(xt)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(yt, pr),
                "Precision": precision_score(yt, pr, zero_division=0),
                "Recall": recall_score(yt, pr, zero_division=0),
                "F1": f1_score(yt, pr, zero_division=0),
            }
        )
    st.dataframe(pd.DataFrame(rows).round(3), use_container_width=True)

# ------------------------------------------------------------------
# TAB 5: PREDIKSI
# ------------------------------------------------------------------
with tab5:
    st.subheader("Prediksi Kelulusan Siswa Baru")
    with st.form("predict_form"):
        c1, c2 = st.columns(2)
        inputs = {}
        for i, c in enumerate(CAT_COLS):
            target_col = c1 if i % 2 == 0 else c2
            inputs[c] = target_col.selectbox(c.title(), sorted(df[c].unique()))
        inputs["reading score"] = c1.slider("Reading score", 0, 100, 70)
        inputs["writing score"] = c2.slider("Writing score", 0, 100, 70)
        submitted = st.form_submit_button("Prediksi")

    if submitted:
        new = pd.DataFrame([inputs])[X_train.columns]
        pred = pipe.predict(new)[0]
        proba = pipe.predict_proba(new)[0][1]
        if pred == 1:
            st.success(f"✅ Diprediksi LULUS (probabilitas {proba:.1%})")
        else:
            st.error(f"❌ Diprediksi TIDAK LULUS (probabilitas lulus {proba:.1%})")

st.sidebar.markdown("---")
st.sidebar.caption("UAS Machine Learning Kelompok 15 - Student Performance")
