# Credit Card Fraud Detection - Streamlit

Aplikasi UAS Machine Learning untuk topik Credit Card Fraud Detection.

## Fitur
- Upload dataset CSV dengan kolom target `Class`
- Ringkasan data, missing values, dan duplikasi
- EDA: distribusi kelas, Amount, dan korelasi
- Pembersihan data dan pembagian train-test secara stratified
- Logistic Regression dengan `class_weight="balanced"`
- Evaluasi: Accuracy, Precision, Recall, F1-Score, Average Precision,
  Confusion Matrix, Classification Report, dan Precision-Recall Curve
- Download hasil prediksi CSV

## Menjalankan di komputer (Visual Studio Code)
1. Install Python.
2. Ekstrak ZIP ini.
3. Buka folder hasil ekstrak di Visual Studio Code.
4. Buka Terminal dan jalankan:

   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

5. Buka alamat lokal yang ditampilkan terminal.
6. Upload file `creditcard.csv` melalui aplikasi.

## Deploy gratis ke Streamlit Community Cloud
1. Buat akun GitHub dan Streamlit Community Cloud.
2. Buat repository GitHub baru, misalnya `credit-card-fraud-detection`.
3. Upload `app.py` dan `requirements.txt` ke repository.
4. Buka https://share.streamlit.io/ dan login dengan GitHub.
5. Pilih **Create app**, pilih repository, branch `main`, dan file utama `app.py`.
6. Klik **Deploy**.
7. Setelah proses selesai, salin URL aplikasi Streamlit yang diberikan.

## Format dataset
Dataset harus berupa CSV dan memiliki kolom target bernama `Class`:
- `0` = transaksi normal
- `1` = transaksi fraud

Dataset `creditcard.csv` tidak disertakan di dalam ZIP. Upload dataset tersebut langsung pada aplikasi ketika dijalankan.

## Catatan akademik
Nilai metrik tidak ditentukan di awal. Nilai akan dihitung oleh aplikasi berdasarkan dataset yang diunggah, pembagian data, dan threshold yang dipilih. Cantumkan URL deployment yang benar-benar sudah aktif pada laporan UAS.
