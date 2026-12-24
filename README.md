# BDC Prediction Challenge — SATria Data 2026 (R Shiny)

Aplikasi web evaluasi prediksi machine learning berbasis **R Shiny**, siap di-deploy ke **Posit Connect Cloud**.

## Cara Deploy (Klik demi Klik — Tanpa Coding)
1. Ekstrak file ZIP ini.
2. Buat repository baru di GitHub (**Private** disarankan).
3. Klik **uploading an existing file**, lalu unggah semua file (`app.R`, `manifest.json`, `.gitignore`, `README.md`).
   - **Jangan** unggah file kunci jawaban `submission_BDC True Score.csv` ke GitHub.
4. Buka [connect.posit.cloud](https://connect.posit.cloud), login dengan akun GitHub.
5. Klik **Publish** → **Import from Git** → pilih repository Anda → branch `main`.
6. Pada bagian **Environment Variables**, tambahkan:
   - Name: `ADMIN_PASSWORD`
   - Value: *(password rahasia pilihan Anda)*
7. Klik **Deploy**.
8. Setelah website terbuka, buka tab **Admin Dashboard**, login dengan password Anda, lalu unggah file `submission_BDC True Score.csv` secara privat melalui browser.
