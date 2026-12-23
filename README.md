# BDC Prediction Challenge — SATria Data 2026

Aplikasi web evaluasi prediksi machine learning siap deploy ke **Streamlit Community Cloud**.

## Cara Deploy (Tanpa Coding)
1. Buat repository baru di GitHub (**Private** disarankan).
2. Klik **Add file → Upload files**, lalu unggah semua file dari folder ini (`app.py`, `requirements.txt`, `.streamlit/config.toml`, `.gitignore`).
   - **Jangan** unggah file kunci jawaban `submission_BDC True Score.csv` ke GitHub.
3. Buka [share.streamlit.io](https://share.streamlit.io), masuk dengan akun GitHub, klik **New app**, pilih repository tersebut, lalu set **Main file path** ke `app.py`.
4. Klik **Advanced settings... → Secrets**, lalu isi:
   ```toml
   ADMIN_PASSWORD = "PasswordRahasiaAnda"
   ```
5. Klik **Deploy!**
6. Setelah website aktif, buka menu **Admin Dashboard**, masuk dengan password Anda, lalu unggah file `submission_BDC True Score.csv` secara langsung melalui browser.
