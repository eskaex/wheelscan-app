# WheelScan

Unggah foto kendaraan, aplikasi menebak jenisnya (mobil, motor, bus, truk, sepeda, kereta, kapal, pesawat).

Model deployment: **SVM**. Data: nirmalendu01/vehicle_dataset dan aryadytm/vehicle-classification-512x512 (Hugging Face).

## Deploy ke Streamlit Community Cloud

1. Unggah isi folder ini ke repo GitHub (publik).
2. Buka https://share.streamlit.io > *Create app* > pilih repo, branch `main`, main file `app.py`.
3. *Advanced settings* > Python **3.13** (harus sama dengan saat training), lalu *Deploy*.

Jalankan lokal: `pip install -r requirements.txt` lalu `streamlit run app.py`.
