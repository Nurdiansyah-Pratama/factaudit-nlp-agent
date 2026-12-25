# Panduan & Naskah Presentasi UAS NLP 2026 (Maksimal 10 Menit)

**Judul Proyek:** FactAudit Agent — Autonomous RAG & IndoNLI Claim Verification Agent untuk Penelitian & Pengabdian Kampus  
**Nama:** Nurdiansyah Pratama  
**Kelas:** NLP B — Agentic Campus (Bidang Penelitian atau Pengabdian)  
**Target Durasi:** **8 – 9,5 menit** *(aman di bawah batas maksimal 10 menit sesuai instruksi Asesmen CPMK0503)*

---

## Persiapan Sebelum Rekam Video (OBS Studio / Loom / Screen Recorder)
1. Buka terminal di folder `factaudit-nlp-agent` dan jalankan:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
2. Pastikan aplikasi sudah terbuka di browser (`http://localhost:8501`) dan model sudah selesai *loading* (coba klik 1 contoh dulu supaya cache hangat, jadi saat live demo responnya hanya ~0,2 detik!).
3. Siapkan 1 file `.txt` atau `.pdf` contoh (misalnya file skripsi/abstrak jurnal singkat) untuk demo Tab 2 (*Upload Dokumen*).
4. Siapkan notebook `03_UAS_FactAudit_Agent_EndToEnd.ipynb` (atau repo GitHub) di tab browser sebelah untuk ditunjukkan sekilas.

---

## Alur & Naskah Presentasi (8 Bagian — Total ~9 Menit)

### [00:00 – 01:00] 1. Pembukaan & Latar Belakang Masalah (Kelas B: Penelitian & Pengabdian)
> **Slide / Layar:** Halaman judul atau sidebar & header `app.py`
>
> **Naskah:**
> "Assalamualaikum warahmatullahi wabarakatuh. Perkenalkan saya Nurdiansyah Pratama dari kelas NLP B. Pada UAS Pemrosesan Bahasa Alami 2026 ini, saya mempresentasikan produk **FactAudit Agent**, yaitu Autonomous NLP Agent untuk verifikasi klaim dan audit sitasi pada **Bidang Penelitian dan Pengabdian Masyarakat** sesuai tema Agentic Campus Kelas B.
>
> Masalah yang diangkat sederhana namun krusial: mahasiswa dan peneliti kerap menemui ketidakcocokan data, salah kutip angka syarat skripsi/KKN, hingga halusinasi referensi dari penggunaan Generative AI. FactAudit Agent hadir untuk memeriksa apakah sebuah klaim ilmiah **didukung bukti (`SUPPORTED`)**, **bertentangan (`REFUTED`)**, atau **tidak cukup bukti (`NOT ENOUGH INFORMATION`)** berdasarkan korpus dokumen resmi yang dapat dilacak sitasinya."

---

### [01:00 – 02:30] 2. Kesinambungan Riset (TM → UTS → TS → UAS) & Arsitektur Agentic
> **Slide / Layar:** Diagram arsitektur di `README.md`
>
> **Naskah:**
> "Proyek UAS ini merupakan kelanjutan langsung dari asesmen sebelumnya:
> - Pada **UTS (`CPMK0502`)**, saya telah merancang prototipe *FactAudit* menggunakan pre-trained `indobenchmark/indobert-base-p1` dan dataset `IndoNLI`.
> - Pada **TS (`CPMK0501`)**, saya melengkapi chatbot FactAudit berbasis **Machine Learning** (`Scikit-Learn`) dan **Deep Learning** (`PyTorch` dengan arsitektur *Subword BiGRU-Attention* dan *DeepSubword NeuralNet* pada `intents.json` dengan 100% *Out-of-Scope rejection*).
> - Pada **UAS (`CPMK0503`)**, saya mengembangkannya menjadi **Autonomous Agentic RAG** yang mengikuti 4 pilar AI Agent:
>   1. **Perception & Guardrail:** membersihkan teks, memecah paragraf panjang menjadi klaim atomik, serta memblokir *prompt injection* dan input di luar domain.
>   2. **Planning:** menyusun rencana pencarian bukti dan mengekstrak entitas numerik untuk audit angka.
>   3. **Tool Use (Two-Stage Hybrid Retrieval + Transformer NLI):** menggabungkan **BM25Okapi** (kuat di istilah & angka eksak) dengan **Dense Semantic Embeddings** (`paraphrase-multilingual-MiniLM-L12-v2`) lewat **Reciprocal Rank Fusion (RRF)**, lalu memverifikasi dengan pre-trained Transformer IndoNLI (**IndoRoBERTa IndoNLI** & **IndoBERT-Lite IndoNLI**).
>   4. **Self-Critique, Grounding Gate & Memory:** jika relevansi dokumen terlalu rendah, agen memilih *abstain* (`NOT ENOUGH INFORMATION`) untuk mencegah halusinasi, menyimpan riwayat audit (*multi-turn memory*), dan mengekspor laporan Markdown bersitasi."

---

### [02:30 – 05:30] 3. Live Demo Produk End-to-End di Aplikasi Streamlit (`app.py`)
> **Skenario 1 — Tab 1 (`Audit Klaim & Paragraf`):**
> 1. Pilih preset **"✅ Paragraf Campuran (Skripsi & KKN — Ada Benar & Salah)"**, klik **Jalankan FactAudit Agent**.
> 2. Tunjukkan:
>    - Paragraf 3 kalimat otomatis dipecah menjadi **3 klaim atomik**.
>    - Klaim 1 (syarat 110 SKS, IPK 2,75) → **✅ SUPPORTED** lengkap dengan sitasi `[DOC-01 | Pedoman Skripsi — Halaman 12]`.
>    - Klaim 2 (batas plagiarisme 45%) → **❌ REFUTED** (karena di bukti batasnya 20%, plus catatan ketidaksesuaian angka!).
>    - Klaim 3 (KKN reguler 30 hari, 4 SKS) → **✅ SUPPORTED** (`[DOC-02 | Panduan KKN — Halaman 9]`).
>    - Buka expander **Agent Trace** untuk menunjukkan langkah Perception → Planning → Hybrid Retrieval → NLI → Self-Critique.
>    - Tunjukkan tombol **Ekspor Laporan Audit (.md)**.
>
> **Skenario 2 — Uji Anti-Halusinasi & Guardrail Keamanan (masih di Tab 1):**
> 1. Pilih preset **"⚠️ Klaim Tanpa Bukti"** (uang saku KKN Rp 150.000) → agen menjawab **⚠️ NOT ENOUGH INFORMATION**, membuktikan agen tidak mengarang fakta.
> 2. Pilih preset **"🛡️ Uji Guardrail Prompt Injection"** → agen langsung memblokir di tahap Perception & Guardrail.
>
> **Skenario 3 — Tab 2 (`Upload Dokumen PDF/TXT`) & Tab 3 (`WordPiece & NLI Inspector`):**
> 1. Di **Tab 2**, tempel 1 paragraf teks penelitian baru (atau unggah PDF), klik **Indeks ke Korpus**, tunjukkan jumlah potongan bukti bertambah *real-time*.
> 2. Di **Tab 3**, klik **Inspeksi WordPiece & Jalankan Verifikasi NLI** untuk menunjukkan visualisasi token subword `indobenchmark/indobert-base-p1` dan grafik probabilitas 3 kelas NLI.
> 3. *(Opsional singkat 20 detik)* Di **Tab 4**, kirim satu kalimat slang (`gmn cara cek hoax yg nyebar di grup?`) ke **Chatbot Deep Learning** untuk menunjukkan integrasi TS Part 2.

---

### [05:30 – 08:00] 4. Evaluasi Ilmiah, Ablation Study & Error Analysis (Tab 5 — Rubrik CPMK0503)
> **Layar:** Buka **Tab 5 (`Evaluasi & Error Analysis`)** di Streamlit.
>
> **Naskah:**
> "Untuk memenuhi evaluasi `CPMK0503` secara terukur, saya menyusun benchmark **60 kasus uji** domain Penelitian & Pengabdian yang mencakup fakta standar, parafrase, perubahan angka, negasi, klaim tanpa bukti, hingga kasus luar domain.
>
> - **Ablation Study Retrieval:** Hybrid RRF mencapai **Recall@3 sebesar 98,21%**, **Recall@5 100%**, dan **MRR 0,9568** dengan latensi hanya **15,8 ms**, memadukan ketepatan leksikal BM25 dan pemahaman makna Dense Embeddings.
> - **Perbandingan 3 Model End-to-End:**
>   - Baseline Classical ML (`TF-IDF + LogisticRegression`) hanya mencapai Macro-F1 **54,53%** karena gagal memahami negasi dan parafrase.
>   - Pre-trained `IndoBERT-Lite IndoNLI` melonjak ke Accuracy **81,67%** dan Macro-F1 **81,19%** (dengan akurasi negasi **100%**).
>   - Pre-trained `IndoRoBERTa IndoNLI` menjadi model terbaik dengan Accuracy **83,33%**, Macro-F1 **83,12%** (**+28,6 poin** di atas baseline ML), serta **Anti-Hallucination / NEI Recall 100%** (nol halusinasi pada seluruh klaim tanpa bukti & luar domain).
> - **Error Analysis:** Dari 10 kesalahan yang terjadi pada 60 kasus, saya mengelompokkannya ke 4 *failure mode* konkret: 4 kasus *over-cautious abstention*, 2 kasus parafrase semantik jauh, 2 kasus negasi implisit, dan 2 kasus sensitivitas angka halus (misalnya arah kenaikan vs penurunan skor 58,4 dan 84,6)."

---

### [08:00 – 09:15] 5. Keterbatasan, Etika (Responsible AI) & Pengembangan Lanjutan
> **Naskah:**
> "Sebagai refleksi kritis:
> 1. **Keterbatasan:** Akurasi masih bergantung pada kelengkapan korpus rujukan, dan klaim *multi-hop* lintas beberapa dokumen serta pembalikan arah numerik masih menjadi tantangan.
> 2. **Etika & Responsible AI:** FactAudit tidak mengambil keputusan final secara sepihak—sistem menerapkan *grounding gate* anti-halusinasi, proteksi *prompt injection*, dan diposisikan sebagai **asisten human-in-the-loop** yang wajib tetap diverifikasi peneliti/dosen.
> 3. **Pengembangan Lanjutan:** Penambahan *Cross-Encoder reranker* untuk klaim multi-hop, fine-tuning LoRA pada korpus jurnal Indonesia, serta integrasi API CrossRef/DOI untuk validasi referensi langsung.
>
> Demikian presentasi FactAudit Agent. Seluruh kode sumber, aplikasi web, 3 notebook tereksekusi, dan laporan evaluasi tersedia di repositori GitHub dan Google Drive yang saya lampirkan di Padlet. Wassalamualaikum warahmatullahi wabarakatuh."
