import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
# MENAMBAHKAN IMPORT BARU DI SINI
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support, confusion_matrix


# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("dataset.csv")


# =========================
# ACAK DATA
# =========================
df = df.sample(frac=1).reset_index(drop=True)


# =========================
# ENCODE JENIS KELAMIN
# =========================
gender_encoder = LabelEncoder()

df["jenis_kelamin"] = gender_encoder.fit_transform(
    df["jenis_kelamin"]
)


# =========================
# FEATURE & TARGET
# =========================
X = df[[
    "umur",
    "tinggi",
    "berat",
    "jenis_kelamin"
]]

y = df["kategori"]


# =========================
# SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =========================
# TRAIN MODEL
# =========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)


# =========================
# EVALUASI MODEL (DIPERBARUI)
# =========================
y_pred = model.predict(X_test)

# 1. Hitung Akurasi
accuracy = accuracy_score(y_test, y_pred)

# 2. Hitung Precision, Recall, F1-Score secara keseluruhan (macro average)
precision, recall, f1_score, _ = precision_recall_fscore_support(
    y_test, 
    y_pred, 
    average='macro' # Menggunakan 'macro' untuk merata-ratakan metrik tiap kelas
)

# 3. Hitung Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\n=============================")
print("      HASIL EVALUASI MODEL   ")
print("=============================")
print(f"Akurasi   : {round(accuracy * 100, 2)}%")
print(f"Precision : {round(precision * 100, 2)}%")
print(f"Recall    : {round(recall * 100, 2)}%")
print(f"F1-Score  : {round(f1_score * 100, 2)}%")

print("\nCONFUSION MATRIX:")
print(cm)

print("\nLAPEORAN DETAIL PER KELAS:")
print(classification_report(y_test, y_pred))

joblib.dump(
    model,
    "model.pkl"
)

print("\nMODEL BERHASIL DISIMPAN!")