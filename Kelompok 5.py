import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, average_precision_score,
    PrecisionRecallDisplay
)

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)
st.title("💳 Credit Card Fraud Detection")

st.divider()
st.info("Unggah dataset CSV yang memiliki kolom target bernama **Class**. "
        "Nilai 0 berarti transaksi normal dan 1 berarti transaksi fraud.")

uploaded_file = st.sidebar.file_uploader("Upload dataset creditcard.csv", type=["csv"])

if uploaded_file is None:
    st.warning("Silakan unggah file creditcard.csv untuk memulai analisis.")
    st.markdown("""
    **Alur aplikasi**
    1. Upload dataset.
    2. Lihat ringkasan data dan EDA.
    3. Atur pembagian data training dan testing.
    4. Latih model Logistic Regression.
    5. Lihat hasil evaluasi dan unduh prediksi.
    """)
    st.stop()

try:
    raw_df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"File CSV tidak dapat dibaca: {exc}")
    st.stop()

if "Class" not in raw_df.columns:
    st.error("Kolom target 'Class' tidak ditemukan. Pastikan dataset memiliki kolom Class.")
    st.stop()

if raw_df.empty:
    st.error("Dataset tidak memiliki baris data.")
    st.stop()

st.header("1. Ringkasan Dataset")
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah Baris", f"{raw_df.shape[0]:,}")
c2.metric("Jumlah Kolom", f"{raw_df.shape[1]:,}")
c3.metric("Data Duplikat", f"{raw_df.duplicated().sum():,}")

st.subheader("Preview Data")
st.dataframe(raw_df.head(10), use_container_width=True)

st.subheader("Informasi dan Missing Values")
info_df = pd.DataFrame({
    "Tipe Data": raw_df.dtypes.astype(str),
    "Missing Values": raw_df.isna().sum(),
    "Nilai Unik": raw_df.nunique(dropna=False)
})
st.dataframe(info_df, use_container_width=True)

# Cleaning: remove exact duplicate rows and keep only valid binary target labels.
df = raw_df.drop_duplicates().copy()
df["Class"] = pd.to_numeric(df["Class"], errors="coerce")
df = df[df["Class"].isin([0, 1])].copy()
df["Class"] = df["Class"].astype(int)

if df.empty or df["Class"].nunique() < 2:
    st.error("Data setelah pembersihan harus memiliki kelas 0 dan 1.")
    st.stop()

st.caption(
    f"Setelah menghapus {len(raw_df) - len(df):,} baris duplikat atau label target tidak valid, "
    f"tersisa {len(df):,} baris."
)

st.header("2. Exploratory Data Analysis (EDA)")
left, right = st.columns(2)

with left:
    st.subheader("Distribusi Kelas")
    class_counts = df["Class"].value_counts().sort_index()
    fig, ax = plt.subplots()
    ax.bar(["Normal (0)", "Fraud (1)"], [class_counts.get(0, 0), class_counts.get(1, 0)])
    ax.set_ylabel("Jumlah Transaksi")
    ax.set_title("Distribusi Transaksi")
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Persentase Kelas")
    percentages = df["Class"].value_counts(normalize=True).sort_index() * 100
    percent_df = pd.DataFrame({
        "Kelas": ["Normal (0)", "Fraud (1)"],
        "Persentase": [percentages.get(0, 0), percentages.get(1, 0)]
    })
    st.dataframe(percent_df, use_container_width=True)
    st.write("Dataset fraud umumnya tidak seimbang karena transaksi normal jauh lebih banyak.")

if "Amount" in df.columns:
    st.subheader("Distribusi Nilai Transaksi (Amount)")
    fig, ax = plt.subplots()
    ax.hist(df["Amount"].dropna(), bins=40)
    ax.set_xlabel("Amount")
    ax.set_ylabel("Frekuensi")
    ax.set_title("Distribusi Amount")
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Korelasi Fitur dengan Class")
numeric_df = df.select_dtypes(include=np.number)
if numeric_df.shape[1] >= 2:
    corr = numeric_df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    image = ax.imshow(corr, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index, fontsize=7)
    ax.set_title("Correlation Matrix")
    fig.colorbar(image, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

st.header("3. Persiapan Data dan Training Model")
feature_df = df.drop(columns=["Class"])
# Convert non-numeric columns to numeric where possible; exclude columns that remain non-numeric.
feature_df = feature_df.apply(pd.to_numeric, errors="coerce")
# Exclude columns that contain no usable numeric values.
feature_df = feature_df.dropna(axis=1, how="all")
feature_df = feature_df.loc[:, feature_df.notna().any(axis=0)]

if feature_df.shape[1] == 0:
    st.error("Tidak ditemukan fitur numerik yang dapat digunakan untuk pelatihan.")
    st.stop()

X = feature_df
y = df["Class"]

test_size = st.sidebar.slider("Proporsi data testing", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
threshold = st.sidebar.slider("Batas prediksi fraud (threshold)", 0.05, 0.95, 0.50, 0.05)

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
except ValueError as exc:
    st.error(f"Pembagian data gagal. Pastikan setiap kelas memiliki data yang cukup. Detail: {exc}")
    st.stop()

model = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42
    ))
])

with st.spinner("Model sedang dilatih..."):
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

st.success("Model berhasil dilatih dan diuji.")

st.header("4. Evaluasi Model")
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
avg_precision = average_precision_score(y_test, probabilities)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Accuracy", f"{accuracy:.4f}")
m2.metric("Precision", f"{precision:.4f}")
m3.metric("Recall", f"{recall:.4f}")
m4.metric("F1-Score", f"{f1:.4f}")
m5.metric("Average Precision", f"{avg_precision:.4f}")

st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, predictions, labels=[0, 1])
fig, ax = plt.subplots()
ax.imshow(cm, interpolation="nearest")
ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")
ax.set_xticks([0, 1])
ax.set_xticklabels(["Normal", "Fraud"])
ax.set_yticks([0, 1])
ax.set_yticklabels(["Normal", "Fraud"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center")
st.pyplot(fig)
plt.close(fig)

st.subheader("Classification Report")
report = classification_report(
    y_test, predictions, labels=[0, 1],
    target_names=["Normal", "Fraud"], output_dict=True, zero_division=0
)
st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

st.subheader("Precision-Recall Curve")
fig, ax = plt.subplots()
PrecisionRecallDisplay.from_predictions(y_test, probabilities, ax=ax)
ax.set_title("Precision-Recall Curve")
st.pyplot(fig)
plt.close(fig)

st.header("5. Hasil Prediksi")
results = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": predictions,
    "Fraud Probability": probabilities
}, index=y_test.index)
results["Actual Label"] = results["Actual"].map({0: "Normal", 1: "Fraud"})
results["Predicted Label"] = results["Predicted"].map({0: "Normal", 1: "Fraud"})
st.dataframe(results.head(20), use_container_width=True)

csv_data = results.to_csv(index=True).encode("utf-8")
st.download_button(
    "Download Hasil Prediksi (CSV)",
    data=csv_data,
    file_name="hasil_prediksi_fraud.csv",
    mime="text/csv"
)

st.header("6. Kesimpulan Otomatis")
st.write(
    f"Model Logistic Regression menghasilkan Accuracy {accuracy:.4f}, "
    f"Precision {precision:.4f}, Recall {recall:.4f}, F1-Score {f1:.4f}, "
    f"dan Average Precision {avg_precision:.4f} pada data testing."
)
st.write(
    "Pada kasus deteksi fraud, Recall perlu diperhatikan karena menunjukkan kemampuan "
    "model menemukan transaksi fraud yang benar-benar terjadi. Precision juga penting "
    "untuk melihat ketepatan prediksi fraud. Nilai akhir harus dianalisis berdasarkan "
    "hasil pengujian dataset, bukan diasumsikan sebelum model dijalankan."
)

st.caption("Project UAS Machine Learning | Credit Card Fraud Detection")
