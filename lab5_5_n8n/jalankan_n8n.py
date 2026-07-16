import requests
import json

def main():
    # 1. Ambil URL Webhook dari n8n kamu (ganti ID di bawah sesuai milikmu)
    # Gunakan webhook-test agar jalannya terlihat live di layar n8n browser!
    url_webhook = "http://localhost:5678/webhook-test/MASUKKAN_ID_WEBHOOK_KAMU_DISINI"

    # 2. Data payload yang dikirim untuk dianalisis oleh AI Groq di n8n
    payload = {
        "nama_mahasiswa": "Hersanda Alfarizi",
        "pesan_input": "Halo AI, tolong konfirmasi bahwa integrasi Python ke n8n ini sukses!",
        "status_sistem": "Aktif Total"
    }
    
    headers = {"Content-Type": "application/json"}

    print("=== LIVE DEMO LAB 5.5 - AUTOMATION WORKFLOW ===")
    print(f"Menembak data ke Webhook n8n...")

    try:
        # Mengirimkan data via POST Request
        response = requests.post(url_webhook, data=json.dumps(payload), headers=headers)
        
        if response.status_code in [200, 201]:
            print("\n[SUKSES] Data terkirim! Cek layar browser n8n sekarang, Sob!")
            print(f"Respon n8n: {response.text}")
        else:
            print(f"\n[ERR] Gagal dengan status code: {response.status_code}")
    except Exception as e:
        print(f"\nKoneksi terputus. Pastikan n8n sudah 'npx n8n' di terminal! Error: {e}")

if __name__ == "__main__":
    main()