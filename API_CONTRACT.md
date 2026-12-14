# API Contract — WarungCerdas SKU Detector & Counter

Layanan REST API berbasis **YOLOv11s (ONNX Runtime)** untuk mendeteksi dan menghitung jumlah produk warung (satuan maupun tumpukan/bundle) dari satu foto.

- **Base URL (HTTPS):** `https://ali1618-warungcerdas-sku-detector.hf.space`
- **CORS:** Terbuka (**Open CORS** untuk semua origin browser & mobile)
- **Autentikasi:** Tidak diperlukan *(public endpoint)*
- **Interactive Visual Demo UI:** `https://ali1618-warungcerdas-sku-detector.hf.space/` *(untuk uji coba upload foto cepat di browser; untuk uji coba REST endpoint gunakan `curl`, Postman, atau `fetch` di bawah)*

---

## 1. Endpoint Produksi

| Method | Endpoint | Kegunaan |
|---|---|---|
| `GET` | `/health` | Cek kesiapan server & status model |
| `POST` | `/predict` | **Endpoint utama (direkomendasikan).** Menerima upload foto, mengembalikan data tabular SKU + jumlah (`items`) dan gambar ber-bounding-box (`annotated_image_base64`) dalam satu respons JSON |

---

## 2. Daftar SKU yang Dikenali (8 Kelas)

Gunakan nilai kolom **`sku`** sebagai kunci mapping ke database produk, dan **`display_name`** untuk tampilan UI:

| `class_id` | `sku` | `display_name` |
|---:|---|---|
| `0` | `aqua_botol_600ml` | Aqua Botol 600ml |
| `1` | `bear_brand_susu_steril_189ml` | Bear Brand Susu Steril 189ml |
| `2` | `indomie_mi_goreng_85g` | Indomie Mi Goreng 85g |
| `3` | `indomie_rasa_soto_mie_70g` | Indomie Rasa Soto Mie 70g |
| `4` | `le_minerale_botol_600ml` | Le Minerale Botol 600ml |
| `5` | `mie_sedaap_goreng_90g` | Mie Sedaap Goreng 90g |
| `6` | `teh_pucuk_harum_350ml` | Teh Pucuk Harum 350ml |
| `7` | `ultra_milk_uht_cokelat_200ml` | Ultra Milk UHT Cokelat 200ml |

---

## 3. Cara Mengirim Request (`POST /predict`)

### Spesifikasi
- **URL:** `POST https://ali1618-warungcerdas-sku-detector.hf.space/predict`
- **Content-Type:** `multipart/form-data`
  > **Penting:** Saat memakai `FormData` di JavaScript (`fetch` / `axios`), **jangan** set header `Content-Type` secara manual agar browser mengisi `boundary` secara otomatis.

### Form Body
| Field | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `file` | File (Binary) | **Ya** | Foto produk/bundle dalam format `.jpg`, `.jpeg`, `.png`, `.webp`, atau `.heic`/`.heif` (kamera iPhone). Maksimal **15 MB**. Rotasi EXIF dan resize ditangani otomatis oleh server. |

### Query Parameters (Opsional — Disarankan Pakai Default)
> **Saran:** Sebaiknya **biarkan seluruh query parameter pada nilai default** (cukup panggil `POST /predict` tanpa query string), karena nilai default sudah melalui kalibrasi (*semi-tuned*) terhadap kurva F1 dan pengujian foto produk nyata.

| Parameter | Default | Rentang | Keterangan |
|---|---|---|---|
| `conf` | `0.60` | `0.05 – 0.95` | Threshold keyakinan deteksi *(sudah dikalibrasi; ubah hanya jika benar-benar perlu)*. |
| `iou` | `0.45` | `0.10 – 0.90` | Ambang NMS untuk mencegah deteksi ganda pada satu barang. |
| `max_output_dim` | `1280` | `320 – 2048` | Ukuran sisi terpanjang (px) gambar output ber-bounding-box agar payload tetap ringan. |

### Contoh Request (`fetch` — JS / TS)
```javascript
const formData = new FormData();
formData.append("file", selectedFile);

const res = await fetch(
  "https://ali1618-warungcerdas-sku-detector.hf.space/predict",
  {
    method: "POST",
    body: formData,
  }
);

if (!res.ok) {
  const err = await res.json().catch(() => ({}));
  throw new Error(err.detail || `Request gagal (HTTP ${res.status})`);
}

const data = await res.json();
```

### Contoh Request (`curl`)
```bash
curl -X POST "https://ali1618-warungcerdas-sku-detector.hf.space/predict" \
  -F "file=@foto_stok.jpg"
```

---

## 4. Format Output (`200 OK`)

```json
{
  "total_items": 4,
  "items": [
    {
      "sku": "bear_brand_susu_steril_189ml",
      "display_name": "Bear Brand Susu Steril 189ml",
      "amount": 2
    },
    {
      "sku": "indomie_rasa_soto_mie_70g",
      "display_name": "Indomie Rasa Soto Mie 70g",
      "amount": 1
    },
    {
      "sku": "mie_sedaap_goreng_90g",
      "display_name": "Mie Sedaap Goreng 90g",
      "amount": 1
    }
  ],
  "annotated_image_base64": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQ...",
  "detections": [
    {
      "sku": "bear_brand_susu_steril_189ml",
      "display_name": "Bear Brand Susu Steril 189ml",
      "class_id": 1,
      "confidence": 0.9412,
      "bbox_xyxy": [112.4, 85.0, 248.9, 310.2]
    }
  ],
  "meta": {
    "inference_ms": 136.6,
    "image_width": 640,
    "image_height": 640,
    "conf_threshold": 0.6,
    "iou_threshold": 0.45,
    "provider": "CPUExecutionProvider"
  }
}
```

### Cara Memanfaatkan Output di Aplikasi
Satu respons `POST /predict` menyediakan dua output utama yang bisa disesuaikan dengan kebutuhan UI aplikasi:

1. **Preview Visual + Saran Input Stok *(Direkomendasikan)*:**
   - Tampilkan `data.annotated_image_base64` langsung di `<img src={data.annotated_image_base64} />` agar user dapat melihat kotak deteksi pada fotonya.
   - Gunakan `data.items` untuk otomatis mengisi daftar saran produk & jumlah (`sku`, `display_name`, `amount`) yang bisa dikonfirmasi atau disesuaikan manual oleh user sebelum disimpan ke stok.
2. **Saran Input Stok Saja (Tanpa Preview Gambar):**
   - Jika tampilan aplikasi tidak membutuhkan preview foto hasil deteksi, cukup ambil `data.items` dan `data.total_items`. Array `items` **hanya memuat SKU yang benar-benar terdeteksi** (`amount >= 1`).

---

## 5. Health Check (`GET /health`)

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": "models/warung_yolo11s_best.onnx",
  "providers": ["CPUExecutionProvider"],
  "num_classes": 8,
  "classes": [
    { "id": 0, "sku": "aqua_botol_600ml", "display_name": "Aqua Botol 600ml" }
  ],
  "error": null
}
```

> **Tips Integrasi:** Panggil `GET /health` secara ringan saat user membuka halaman scan. Jika Space sempat *sleep* (setelah 48 jam tanpa traffic), panggilan ini akan membangunkan server sebelum user mengunggah foto.

---

## 6. Penanganan Kasus & Error

| HTTP Status | Kondisi | Penanganan yang Disarankan |
|---|---|---|
| `200 OK` (`items: []`) | Foto valid, tetapi tidak ada SKU terdeteksi di atas threshold `conf` | Tampilkan pesan ramah *(mis. "Produk tidak terdeteksi, coba foto ulang dengan pencahayaan lebih jelas atau input manual")* |
| `400 Bad Request` | File kosong atau bukan gambar yang valid | Validasi tipe file di client sebelum dikirim |
| `413 Payload Too Large` | Ukuran file > `15 MB` | Kompres/resize foto (mis. max `1280px`) di client sebelum upload agar lebih cepat |
| `422 Unprocessable Entity` | Field form bukan `"file"` atau parameter query di luar rentang | Pastikan key `FormData` adalah `"file"` |
| `503 Service Unavailable` | Server/model sedang inisialisasi atau bangun dari mode sleep | Tampilkan loading dan lakukan retry otomatis beberapa detik kemudian |

---

## 7. Catatan — Yang **Tidak** Direkomendasikan untuk Integrasi Aplikasi

- **Jangan gunakan endpoint Gradio `/ui_detect` (`gradio_client` / `@gradio/client`):** Meskipun muncul di popup *"Use via API"* pada halaman Hugging Face Space, endpoint tersebut hanya untuk kebutuhan demo UI. Endpoint `/ui_detect` melewati antrean ZeroGPU (~8 detik/request), terkena batas kuota harian gratis ZeroGPU, dan butuh library khusus. Selalu gunakan **`POST /predict`** (~140 ms, bebas kuota ZeroGPU, REST standar).
- **Field `detections` dan endpoint `POST /predict/image`:** Tersedia di server, namun **tidak perlu digunakan** untuk alur normal aplikasi. Cukup pakai `items` dan `annotated_image_base64` dari `POST /predict` kecuali memang ada kebutuhan khusus (seperti menggambar bounding box interaktif sendiri di Canvas/SVG).
