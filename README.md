# FactAudit Agent — Autonomous RAG & IndoNLI Claim Verification Agent

**Proyek Akhir (UAS CPMK0503) & Kelengkapan Asesmen (TS CPMK0501)**  
Mata Kuliah: **Pemrosesan Bahasa Alami (`201004-705-01-063`)** — Dr. Dian Sa'adillah Maylawati, S.Kom., M.T  
Program Studi Teknik Informatika, Fakultas Sains dan Teknologi, UIN Sunan Gunung Djati Bandung  

- **Pengembang:** Nurdiansyah Pratama
- **Kelas & Tema Agentic Campus:** **NLP B — Bidang Penelitian atau Pengabdian**

---

## Ringkasan Proyek

**FactAudit Agent** adalah sistem **Autonomous NLP Agent** berbasis **Two-Stage Hybrid Retrieval-Augmented Generation (RAG)** dan **Pre-trained Indonesian Natural Language Inference (IndoNLI) Transformer** untuk memverifikasi klaim ilmiah, kutipan pedoman penelitian, serta laporan pengabdian masyarakat secara *grounded* dengan sitasi sumber rujukan eksplisit.

Proyek ini menyatukan kesinambungan seluruh asesmen mata kuliah NLP 2026:
1. **Asesmen CPMK0501 (TM):** Fondasi pre-processing, TF-IDF + ML, dan Word Embedding + DL.
2. **Asesmen CPMK0502 (UTS):** Desain *FactAudit Agent* dengan `indobenchmark/indobert-base-p1` pada dataset `ir-nlp-csui/indonli` (WordPiece tokenization + klasifikasi `SUPPORTED` / `REFUTED` / `NOT ENOUGH INFORMATION`).
3. **Asesmen CPMK0501 (TS — Lengkap & Tereksekusi):**
   - `notebooks/01_TS_FactAudit_Chatbot_ML_Executed.ipynb` — Chatbot Basic Machine Learning (`Scikit-Learn`) bertema FactAudit yang dieksekusi penuh beserta seluruh metrik & confusion matrix.
   - `notebooks/02_TS_FactAudit_Chatbot_DL_FactAudit.ipynb` — Chatbot Deep Learning (`PyTorch`: perbandingan *Embedding MLP Baseline*, *Subword BiGRU + Self-Attention*, dan *DeepSubword NeuralNet*) menggunakan `data/intents.json` bertema FactAudit dengan 100% OOS Rejection Rate.
4. **Asesmen CPMK0503 (UAS — Final Project):**
   - Implementasi penuh **FactAudit Agent** (`src/factaudit_agent/`), aplikasi web interaktif **Streamlit** (`app.py`), notebook tereksekusi (`notebooks/03_UAS_FactAudit_Agent_EndToEnd.ipynb`), evaluasi 60 kasus benchmark, *ablation study*, *error analysis*, dan panduan presentasi 10 menit.

---

## Arsitektur Autonomous Agentic Loop

```mermaid
flowchart LR
    U["Input Klaim / Paragraf"] --> P["1. Perception & Safety Guardrail\n(Normalisasi, Dekomposisi Klaim,\nAnti Prompt-Injection & OOS)"]
    P --> PL["2. Planning\n(Ekstraksi Numerik &\nStrategi Retrieval)"]
    PL --> R1["3a. BM25Okapi\n(Leksikal / Angka Eksak)"]
    PL --> R2["3b. Dense Embeddings\n(paraphrase-multilingual-MiniLM-L12-v2)"]
    R1 --> RRF["Reciprocal Rank Fusion (RRF)\nTop-K Bukti + Sitasi"]
    R2 --> RRF
    RRF --> GG{"4. Grounding Gate\nBukti Cukup Relevan?"}
    GG -- "Tidak" --> AB["Abstain:\nNOT ENOUGH INFORMATION\n(Anti-Halusinasi)"]
    GG -- "Ya" --> NLI["5. Pre-trained Transformer NLI\n(IndoRoBERTa IndoNLI /\nIndoBERT-Lite IndoNLI)"]
    NLI --> SC["6. Self-Critique & Kalibrasi\n+ Audit Konsistensi Angka"]
    SC --> OUT["Laporan Audit Bersitasi (.md)\n+ Multi-Turn Memory"]
```

---

## Hasil Evaluasi Ilmiah (Tereksekusi & Reproducible)

### 1. Ablation Study Tahap Retrieval (56 Query In-Corpus, 12 Dokumen / 35 Chunks)

| Mode Retrieval | Recall@1 | Recall@3 | Recall@5 | MRR | Latensi Rata-rata |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BM25 Only (Leksikal)** | 0.9464 | 0.9821 | 1.0000 | 0.9658 | 18.42 ms |
| **Dense Only (Multilingual Transformer Emb.)** | 0.8750 | 0.9286 | 0.9821 | 0.9113 | 16.27 ms |
| **Hybrid RRF (BM25 + Dense)** | **0.9286** | **0.9821** | **1.0000** | **0.9568** | **15.76 ms** |

### 2. Perbandingan Model Verifikasi End-to-End (60 Kasus Benchmark Penelitian & Pengabdian)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Anti-Hallucination (NEI Recall) | Latensi / Klaim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline ML (`TF-IDF + LogReg`)** | 55.00% | 0.5625 | 0.5761 | 54.53% | 93.33% | 18.36 ms |
| **Pre-trained `IndoBERT-Lite IndoNLI`** (`LazarusNLP/...`) | 81.67% | 0.8229 | 0.8185 | 81.19% | 86.67% | 170.49 ms |
| **Pre-trained `IndoRoBERTa IndoNLI` (Utama)** (`w11wo/...`) | **83.33%** | **0.8806** | **0.8419** | **83.12%** | **100.00%** | **192.44 ms** |

- **Peningkatan terhadap Baseline ML:** **+28.59 poin Macro F1** (`54.53%` → `83.12%`).
- **Ketahanan (Robustness) `IndoRoBERTa IndoNLI`:** `out_of_domain` **100%**, `unanswerable` **100%**, `paraphrase` **85.7%**, `negation` **81.8%**, `numerical` **77.8%**.
- **Failure Modes Teridentifikasi (Error Analysis):** 4 *Over-Cautious Abstention*, 2 *Semantic Paraphrase*, 2 *Implicit Negation*, 2 *Numerical Sensitivity* (terdokumentasi lengkap di `artifacts/evaluation/uas_evaluation_report.json` dan tab Evaluasi Streamlit).

### 3. Evaluasi Chatbot Deep Learning — TS Part 2 (`data/intents.json`, 10 Intent, 242 Pola + 16 OOS)

| Arsitektur PyTorch | Val Macro-F1 | Test Accuracy | Test Macro-F1 | OOS Rejection Rate |
| :--- | :---: | :---: | :---: | :---: |
| `Embedding_MLP_Baseline` | 0.7888 | 65.31% | 63.86% | **100.0%** |
| `Subword_BiGRU_SelfAttention` | 0.7655 | 73.47% | 72.17% | **100.0%** |
| **`DeepSubword_NeuralNet_PyTorch` (Terpilih)** | **0.7853** | **75.51%** | **75.49%** | **100.0%** |

---

## Cara Menjalankan Proyek

### 1. Instalasi Lokal
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Jalankan Aplikasi Web Interaktif (Streamlit)
```bash
streamlit run app.py
```

### 3. Jalankan Evaluasi & Pengujian Otomatis
```bash
python scripts/run_ts_dl.py
python scripts/run_uas_evaluation.py
pytest -v tests/test_factaudit.py
```

### 4. Deploy Gratis ke Streamlit Community Cloud
1. Push repositori ini ke GitHub publik kamu.
2. Buka [share.streamlit.io](https://share.streamlit.io) → **New app** → pilih repo ini dan entry point `app.py`.
3. Klik **Deploy**.

---

## Struktur Repositori

```text
factaudit-nlp-agent/
├── app.py                                           # Aplikasi Web Interaktif Streamlit (5 Tab)
├── requirements.txt                                 # Daftar dependensi Python
├── data/
│   ├── intents.json                                 # Dataset intent FactAudit (10 intent, 242 pola + 16 OOS)
│   ├── claim_evidence_pairs.json                    # 90 pasangan klaim-bukti NLI Bahasa Indonesia
│   ├── corpus_penelitian_pengabdian.json            # 12 dokumen korpus Penelitian & Pengabdian (Kelas B)
│   └── factaudit_eval_benchmark.json                # 60 kasus uji benchmark UAS (CPMK0503)
├── src/
│   ├── factaudit_dl/                                # Modul Chatbot Deep Learning PyTorch (TS Part 2)
│   └── factaudit_agent/                             # Modul Autonomous RAG + Transformer NLI Agent (UAS)
├── notebooks/
│   ├── 01_TS_FactAudit_Chatbot_ML_Executed.ipynb    # TS Part 1 (ML) — tereksekusi penuh
│   ├── 02_TS_FactAudit_Chatbot_DL_FactAudit.ipynb   # TS Part 2 (DL FactAudit) — tereksekusi penuh
│   └── 03_UAS_FactAudit_Agent_EndToEnd.ipynb        # UAS (CPMK0503) — tereksekusi penuh
├── scripts/                                         # Script trainer, evaluasi, dan eksekusi notebook
├── tests/                                           # Unit & integration tests (pytest)
├── artifacts/                                       # Checkpoint model, laporan JSON, dan grafik PNG
└── docs/
    ├── PANDUAN_PRESENTASI_10_MENIT.md               # Naskah & struktur slide presentasi ≤10 menit
    └── TEMPLATE_PENGUMPULAN_PADLET.md               # Template teks komentar Padlet siap salin
```

---

## Etika & Responsible AI

- **Anti-Halusinasi (`Grounding Gate`):** Jika skor relevansi dokumen di korpus berada di bawah ambang batas, sistem secara eksplisit menahan keputusan (`NOT ENOUGH INFORMATION`) alih-alih mengarang jawaban.
- **Keamanan Input:** Dilengkapi *guardrail* untuk menolak pola *prompt injection* dan permintaan di luar domain verifikasi fakta.
- **Human-in-the-Loop:** FactAudit dirancang sebagai alat bantu verifikasi awal bagi mahasiswa/peneliti, bukan pengganti validasi dosen pembimbing, komite etik, atau reviewer jurnal.
