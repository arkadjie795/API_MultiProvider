# API_MultiProvider

Gateway AI multi-provider dengan failover otomatis (OpenRouter, Groq, Google Gemini, NVIDIA, GitHub Models), endpoint kompatibel OpenAI di `http://127.0.0.1:38123/v1`, serta dashboard admin web. Siap dihubungkan ke Cline.

## Fitur
- Failover otomatis antar provider & kunci API saat kuota/habis atau error
- Cascade routes (waterfall model) dan model aliases
- History trimmer untuk menghemat konteks/token
- Dashboard admin (`http://127.0.0.1:38123/`) untuk mengelola kunci, provider, model, alias
- Endpoint OpenAI compatible: `/v1/chat/completions`, `/v1/models`

## 1. Prasyarat
- Python 3.10+ terinstall
- `pip` tersedia

## 2. Instalasi dependency
Clone repository ini, lalu buat dan aktifkan virtual environment (disarankan):

```powershell
# Di dalam folder API_MultiProvider
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 3. Siapkan konfigurasi (WAJIB sebelum menjalankan)

File `config.json` berisi API key pribadi Anda dan **tidak ikut disimpan ke Git** (sudah di `.gitignore`). Gunakan `config.example.json` sebagai templat:

```powershell
# Salin templat menjadi config.json asli (buat jika belum ada)
copy config.example.json config.json
```

Buka `config.json` dengan editor teks, lalu isi:
- `gateway_api_key`: kunci gabungan untuk proteksi gateway (diganti oleh Cline via header `Authorization: Bearer <key>`)
- `providers[].api_keys`: masukkan API key milik Anda per provider (format disesuaikan dengan masing-masing provider, misal OpenRouter, Groq, Google, NVIDIA, atau GitHub)
- `gateway_keys` / `openrouter_keys`: daftar kunci tambahan (bisa dikosongkan `[]` jika tidak digunakan)

> Penting: Jangan pernah membagikan atau meng-commit `config.json` yang berisi api key asli.

## 4. Jalankan server

Cara mudah (Windows, double-click):
```
start-visible.bat
```

ATAU di balik layar:
```
start-background.vbs
```

ATAU secara manual:
```powershell
.\.venv\Scripts\python.exe server.py
```

Server akan berjalan di:
- Dashboard: `http://127.0.0.1:38123/`
- API: `http://127.0.0.1:38123/v1`

## 5. Hubungkan ke Cline

Di Cline, tambahkan/pilih provider **OpenAI Compatible** (custom endpoint):

- **Base URL:** `http://127.0.0.1:38123/v1`
- **API Key:** isi dengan nilai `gateway_api_key` dari `config.json` (default contoh: `change-me-local-gateway-key`)
- **Model:** pilih salah satu model yang muncul dari `/v1/models` atau gunakan alias (contoh `gpt-4o`, `model-cepat`, `coding-berat`)

Cline akan mengirim request ke gateway, lalu gateway akan failover ke provider/kunci yang sehat secara otomatis.

## 6. Keamanan
- `config.json`, `.env`, `.venv/`, `venv/`, `__pycache__/`, dan `*.log` sudah dimasukkan ke `.gitignore` dan **tidak akan di-commit**.
- Repository hanya menyimpan `config.example.json` (tanpa api key asli) agar siap pakai oleh siapa saja setelah clone + isi sendiri.

## Lisensi
Bebas digunakan dan dikembangkan.