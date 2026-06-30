from flask import Flask, render_template, request, redirect
import joblib
import sqlite3
from google import genai
import json
import time
from pydantic import BaseModel
from typing import List

client = genai.Client(api_key="AIzaSyDcU48pgYGU5VZet8XtP33UdZGEgwhQALo")  

def generate_weekly_report(history_data):
    if len(history_data) < 2:
        return "Data belum cukup untuk analisis mingguan."

    prompt = f"""
Berikut adalah riwayat BMI pengguna:

{history_data}

Analisis perkembangan pengguna secara singkat.

Fokus pada:
1. Tren berat badan
2. Konsistensi BMI
3. Saran singkat

Gunakan bahasa Indonesia.
Maksimal 4 kalimat.
Jangan gunakan format JSON.
"""

    start_time = time.time()

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    end_time = time.time()
    duration = end_time - start_time

    usage = response.usage_metadata

    print("\n=== [METRIK AI: WEEKLY REPORT] ===")
    print(f"Waktu Eksekusi : {duration:.2f} detik")
    print(f"Input Tokens   : {usage.prompt_token_count}")
    print(f"Output Tokens  : {usage.candidates_token_count}")
    print(f"Total Tokens   : {usage.total_token_count}")
    print("==================================\n")

    return response.text.strip()

app = Flask(__name__)

model = joblib.load("model.pkl")

def get_db_connection():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn

def create_table():
    conn = get_db_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            umur INTEGER,
            tinggi INTEGER,
            berat INTEGER,
            jenis_kelamin TEXT,
            kategori TEXT,
            nilai_bmi REAL,
            rekomendasi TEXT,
            tanggal TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

create_table()

# Definisi struktur skema JSON yang wajib dipatuhi oleh Gemini
class MealPlan(BaseModel):
    sarapan: List[str]
    makan_siang: List[str]
    makan_malam: List[str]

class RekomendasiSchema(BaseModel):
    makanan: List[str]
    olahraga: List[str]
    meal_plan: MealPlan
    tips: List[str]

def generate_rekomendasi(data):
    prompt = f"""
Seorang pengguna memiliki data:

Umur: {data['umur']} tahun
Tinggi: {data['tinggi']} cm
Berat: {data['berat']} kg
Kategori BMI: {data['kategori']}

Berikan rekomendasi makanan, olahraga, meal plan, dan tips kesehatan.

Aturan:
1. Gunakan bahasa Indonesia.
2. Sesuaikan menu dengan kategori BMI.
3. Gunakan makanan yang umum di Indonesia.
"""

    start_time = time.time()

    # Menggunakan config response_schema agar output dijamin 100% JSON valid sesuai skema
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": RekomendasiSchema
        }
    )

    end_time = time.time()
    duration = end_time - start_time

    usage = response.usage_metadata
    text = response.text.strip()

    print("\n=== [METRIK AI: REKOMENDASI] ===")
    print(f"Waktu Eksekusi : {duration:.2f} detik")
    print(f"Input Tokens   : {usage.prompt_token_count}")
    print(f"Output Tokens  : {usage.candidates_token_count}")
    print(f"Total Tokens   : {usage.total_token_count}")
    print("================================\n")

    print("DEBUG RAW AI RESPONSE:")
    print(text)

    hasil = json.loads(text)

    return hasil

@app.route("/", methods=["GET", "POST"])
def index():
    hasil = None

    if request.method == "POST":
        umur = int(request.form["umur"])
        tinggi = int(request.form["tinggi"])
        berat = int(request.form["berat"])
        jk = request.form["jk"]

        jk_encoded = 1 if jk == "L" else 0
        
        tinggi_meter = tinggi / 100
        nilai_bmi = round(berat / (tinggi_meter ** 2), 2)

        prediksi = model.predict([[umur, tinggi, berat, jk_encoded]])[0]

        data_user = {
            "umur": umur,
            "tinggi": tinggi,
            "berat": berat,
            "kategori": prediksi
        }

        rekomendasi = generate_rekomendasi(data_user)

        conn = get_db_connection()
        conn.execute("""
            INSERT INTO history (umur, tinggi, berat, jenis_kelamin, kategori, nilai_bmi, rekomendasi)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            umur,
            tinggi,
            berat,
            jk,
            prediksi,
            nilai_bmi,
            json.dumps(rekomendasi)
        ))
        conn.commit()
        conn.close()

        hasil = {
            "umur": umur,
            "tinggi": tinggi,
            "berat": berat,
            "jk": jk,
            "kategori": prediksi,
            "rekomendasi": rekomendasi
        }

    return render_template("index.html", hasil=hasil)

@app.route("/history")
def history():

    conn = get_db_connection()

    data = conn.execute("""
        SELECT * FROM history
        ORDER BY tanggal ASC
    """).fetchall()

    conn.close()

    labels = []
    bmi_values = []

    for row in data:
        labels.append(row["tanggal"])
        bmi = row["berat"] / ((row["tinggi"] / 100) ** 2)
        bmi_values.append(
            round(bmi, 1)
        )

    total_records = len(data)
    latest_bmi = 0
    bmi_change = 0

    if len(bmi_values) > 0:
        latest_bmi = bmi_values[-1]

    if len(bmi_values) > 1:
        bmi_change = round(
            bmi_values[-1] - bmi_values[0],
            1
        )

    last_7 = data[-7:]
    history_for_ai = []

    for row in last_7:
        history_for_ai.append({
            "umur": row["umur"],
            "tinggi": row["tinggi"],
            "berat": row["berat"],
            "kategori": row["kategori"]
        })

    weekly_report = generate_weekly_report(
        history_for_ai
    )

    return render_template(
        "history.html",
        data=data,
        labels=labels,
        bmi_values=bmi_values,
        total_records=total_records,
        latest_bmi=latest_bmi,
        bmi_change=bmi_change,
        weekly_report=weekly_report
    )

@app.route("/clear-history")
def clear_history():
    conn = get_db_connection()
    conn.execute("DELETE FROM history")
    conn.commit()
    conn.close()
    return redirect("/history")

if __name__ == "__main__":
    app.run(debug=True)