"""Generate a modern 12-slide 16:9 PowerPoint deck for UAS NLP 2026 (FactAudit Agent)."""

from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "artifacts" / "evaluation"
OUT_PPTX = ROOT / "docs" / "Presentasi_UAS_FactAudit_Agent.pptx"

# Palette: Deep Academic Navy + Crisp Slate + Emerald Accent + Amber/Red Semantic Badges
NAVY = RGBColor(15, 23, 42)        # #0F172A
NAVY_MID = RGBColor(30, 41, 59)    # #1E293B
BLUE = RGBColor(37, 99, 235)       # #2563EB
TEAL = RGBColor(16, 185, 129)      # #10B981
AMBER = RGBColor(245, 158, 11)     # #F59E0B
RED = RGBColor(239, 68, 68)        # #EF4444
BG_LIGHT = RGBColor(248, 250, 252) # #F8FAFC
WHITE = RGBColor(255, 255, 255)
TEXT_DARK = RGBColor(15, 23, 42)
TEXT_MUTED = RGBColor(71, 85, 105)
BORDER = RGBColor(226, 232, 240)

FONT = "Segoe UI"


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, slide_num: int) -> None:
    set_slide_bg(slide, BG_LIGHT)
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    # Title
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.28), Inches(11.3), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY

    # Subtitle
    sb = slide.shapes.add_textbox(Inches(0.6), Inches(0.82), Inches(11.5), Inches(0.35))
    stf = sb.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = FONT
    sp.font.size = Pt(13)
    sp.font.color.rgb = TEXT_MUTED

    # Divider line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.22), Inches(12.13), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(10.5), Inches(0.28))
    fp = ft.text_frame.paragraphs[0]
    fp.text = "FactAudit Agent  |  UAS Pemrosesan Bahasa Alami 2026 (CPMK0503)  |  Nurdiansyah Pratama — Kelas NLP B"
    fp.font.name = FONT
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = TEXT_MUTED

    pg = slide.shapes.add_textbox(Inches(11.8), Inches(7.12), Inches(0.95), Inches(0.28))
    pp = pg.text_frame.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = f"{slide_num} / 12"
    pp.font.name = FONT
    pp.font.size = Pt(9.5)
    pp.font.bold = True
    pp.font.color.rgb = BLUE


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    body_lines: list[str],
    accent: RGBColor = BLUE,
    fill_color: RGBColor = WHITE,
    title_size: int = 15,
    body_size: int = 12,
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = BORDER
    card.line.width = Pt(1)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.08), Inches(0.08), Inches(height - 0.16))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.14), Inches(width - 0.34), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT
    p0.font.size = Pt(title_size)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(6)

    for line in body_lines:
        p = tf.add_paragraph()
        p.text = line
        p.font.name = FONT
        p.font.size = Pt(body_size)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(4)


def add_kpi_box(slide, left: float, top: float, width: float, height: float, value: str, label: str, accent: RGBColor) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = accent
    box.line.width = Pt(1.8)

    tb = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.14), Inches(width - 0.24), Inches(height - 0.20))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    p0.text = value
    p0.font.name = FONT
    p0.font.size = Pt(28)
    p0.font.bold = True
    p0.font.color.rgb = accent

    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    p1.text = label
    p1.font.name = FONT
    p1.font.size = Pt(11)
    p1.font.color.rgb = TEXT_MUTED


def add_table(slide, left: float, top: float, width: float, height: float, headers: list[str], rows: list[list[str]], col_widths: list[float], highlight_last: bool = True) -> None:
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = table_shape.table
    for idx, w in enumerate(col_widths):
        tbl.columns[idx].width = Inches(w)

    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT
        p.font.size = Pt(11.5)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows, start=1):
        bg = WHITE if r_idx % 2 == 1 else RGBColor(241, 245, 249)
        is_highlight = highlight_last and (r_idx == len(rows))
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(236, 253, 245) if is_highlight else bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT
            p.font.size = Pt(11)
            p.font.bold = is_highlight or (c_idx == 0)
            p.font.color.rgb = NAVY


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==================== SLIDE 1: COVER ====================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, NAVY)

    # Decorative geometric strips
    acc1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    acc1.fill.solid()
    acc1.fill.fore_color.rgb = TEAL
    acc1.line.fill.background()

    acc2 = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(0.95), Inches(4.6), Inches(0.45))
    acc2.adjustments[0] = 0.5
    acc2.fill.solid()
    acc2.fill.fore_color.rgb = NAVY_MID
    acc2.line.color.rgb = TEAL
    acc2.line.width = Pt(1.2)
    p_badge = acc2.text_frame.paragraphs[0]
    p_badge.alignment = PP_ALIGN.CENTER
    p_badge.text = "UAS PEMROSESAN BAHASA ALAMI 2026  •  CPMK0503"
    p_badge.font.name = FONT
    p_badge.font.size = Pt(11)
    p_badge.font.bold = True
    p_badge.font.color.rgb = TEAL

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.75), Inches(11.5), Inches(2.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "FactAudit Agent"
    p.font.name = FONT
    p.font.size = Pt(48)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Autonomous RAG & IndoNLI Claim Verification Agent\nuntuk Bidang Penelitian dan Pengabdian Kampus (Agentic Campus — Kelas B)"
    p2.font.name = FONT
    p2.font.size = Pt(21)
    p2.font.color.rgb = RGBColor(203, 213, 225)
    p2.space_before = Pt(10)

    # Bottom identity card
    id_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(4.85), Inches(11.6), Inches(1.85))
    id_box.adjustments[0] = 0.08
    id_box.fill.solid()
    id_box.fill.fore_color.rgb = NAVY_MID
    id_box.line.color.rgb = RGBColor(51, 65, 85)

    itb = s1.shapes.add_textbox(Inches(1.15), Inches(5.05), Inches(11.0), Inches(1.5))
    itf = itb.text_frame
    itf.word_wrap = True
    info_lines = [
        ("Pengembang", "Nurdiansyah Pratama  (Kelas NLP B)"),
        ("Dosen Pengampu", "Dr. Dian Sa'adillah Maylawati, S.Kom., M.T"),
        ("Program Studi", "Teknik Informatika — Fakultas Sains & Teknologi, UIN Sunan Gunung Djati Bandung"),
        ("Repositori & Demo", "github.com/Nurdiansyah-Pratama/factaudit-nlp-agent  |  Streamlit Web App & Google Colab"),
    ]
    for idx, (k, v) in enumerate(info_lines):
        pi = itf.paragraphs[0] if idx == 0 else itf.add_paragraph()
        r1 = pi.add_run()
        r1.text = f"{k}:  "
        r1.font.name = FONT
        r1.font.size = Pt(13)
        r1.font.bold = True
        r1.font.color.rgb = TEAL
        r2 = pi.add_run()
        r2.text = v
        r2.font.name = FONT
        r2.font.size = Pt(13)
        r2.font.color.rgb = WHITE
        pi.space_after = Pt(5)

    # ==================== SLIDE 2: LATAR BELAKANG & MASALAH ====================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Latar Belakang & Permasalahan (Tema Kelas B)", "Mengapa verifikasi klaim otomatis dibutuhkan di ekosistem Penelitian & Pengabdian kampus?", 2)

    add_card(
        s2, 0.6, 1.5, 5.9, 2.55,
        "1. Risiko Salah Kutip & Halusinasi Akademik",
        [
            "• Draft skripsi, proposal hibah LP2M, dan laporan KKN sering mengandung ketidaksesuaian angka (SKS, IPK, batas plagiarisme, jumlah peserta, persentase hasil).",
            "• Penggunaan Generative AI tanpa verifikasi memicu halusinasi fakta dan sitasi palsu yang melanggar integritas akademik.",
        ],
        accent=RED,
    )
    add_card(
        s2, 6.8, 1.5, 5.93, 2.55,
        "2. Kebutuhan Verifikasi Berbasis Bukti (Grounded)",
        [
            "• Pencocokan kata kunci biasa gagal memahami parafrase, negasi ('tidak wajib' vs 'wajib'), dan pembalikan makna.",
            "• Dibutuhkan NLP Agent yang secara otonom mencari bukti relevan, memverifikasi dengan NLI Transformer, dan menolak mengarang saat bukti tidak ada.",
        ],
        accent=BLUE,
    )
    add_card(
        s2, 0.6, 4.35, 12.13, 2.35,
        "3. Solusi: FactAudit Agent (Agentic Campus — Kelas B: Penelitian & Pengabdian)",
        [
            "• Menerima klaim tunggal maupun paragraf penuh (atau unggahan PDF/TXT jurnal), lalu memecahnya menjadi klaim atomik.",
            "• Menghasilkan 3 verdict standar Natural Language Inference:  ✅ SUPPORTED (Didukung)   |   ❌ REFUTED (Bertentangan)   |   ⚠️ NOT ENOUGH INFORMATION (Abstain / Anti-Halusinasi).",
            "• Setiap keputusan disertai sitasi dokumen & bagian/halaman rujukan, skor keyakinan, jejak penalaran agen (Agent Trace), dan ekspor laporan Markdown (.md).",
        ],
        accent=TEAL,
    )

    # ==================== SLIDE 3: KESINAMBUNGAN ASESMEN ====================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Peta Kesinambungan Proyek (TM → UTS → TS → UAS)", "Evolusi bertahap dari fondasi klasifikasi teks hingga Autonomous Agentic RAG", 3)

    stages = [
        ("1. TM (CPMK0501)", "Fondasi Pre-processing,\nTF-IDF + SVM &\nWord Embedding + BiLSTM", "Memahami representasi teks leksikal vs neural pada kasus Agentic Campus.", BLUE),
        ("2. UTS (CPMK0502)", "Desain FactAudit\nIndoBERT + IndoNLI\n(Acc 75.4% | WordPiece)", "Fine-tuning indobenchmark/indobert-base-p1 pada 10.330 pasang data IndoNLI.", TEAL),
        ("3. TS (CPMK0501)", "Chatbot FactAudit\nBasic ML (81.6%) &\nDeep Learning PyTorch (75.5%)", "10 intent domain FactAudit (intents.json) + proteksi Out-of-Scope 100%.", AMBER),
        ("4. UAS (CPMK0503)", "FactAudit Agent\nAutonomous Hybrid RAG +\nIndoNLI Transformer (83.3%)", "Produk end-to-end Streamlit + Colab + Ablation Study + Error Analysis.", NAVY),
    ]
    for i, (t, sub, desc, col) in enumerate(stages):
        left = 0.6 + i * 3.1
        add_card(s3, left, 1.65, 2.88, 3.85, t, [sub, "", desc], accent=col, title_size=14, body_size=11.5)

    add_card(
        s3, 0.6, 5.75, 12.13, 1.1,
        "Nilai Tambah pada UAS (CPMK0503)",
        [
            "Menghubungkan seluruh komponen: WordPiece Inspector dari UTS, Chatbot DL dari TS, dan arsitektur Autonomous Agentic RAG + evaluasi ilmiah ketat pada 60 kasus benchmark.",
        ],
        accent=TEAL,
    )

    # ==================== SLIDE 4: ARSITEKTUR AGENTIC LOOP ====================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Arsitektur Autonomous Agentic Loop", "Mengimplementasikan 4 pilar AI Agent (Perception, Planning/Brain, Memory, Action/Tools)", 4)

    steps = [
        ("Step 1: Perception & Guardrail", "Normalisasi teks ID, dekomposisi paragraf ke klaim atomik, blokir prompt injection & OOS.", RED),
        ("Step 2: Planning", "Memilih mode retrieval (Hybrid/BM25/Dense) & ekstraksi entitas angka untuk audit numerik.", BLUE),
        ("Step 3: Two-Stage Hybrid Retrieval", "BM25Okapi (leksikal) + paraphrase-multilingual-MiniLM-L12-v2 (dense) digabung via RRF.", TEAL),
        ("Step 4: Grounding Gate", "Cek ambang relevansi semantik & overlap; jika terlalu rendah langsung abstain (anti-halusinasi).", AMBER),
        ("Step 5: Pre-trained NLI & Self-Critique", "Inferensi IndoRoBERTa / IndoBERT-Lite IndoNLI + sintesis multi-chunk + kalibrasi keyakinan.", BLUE),
        ("Step 6: Action & Memory", "Output verdict + sitasi sumber + multi-turn session memory + ekspor laporan Markdown (.md).", TEAL),
    ]
    for idx, (st_title, st_desc, col) in enumerate(steps):
        row = idx // 3
        col_i = idx % 3
        add_card(s4, 0.6 + col_i * 4.12, 1.55 + row * 2.65, 3.88, 2.35, st_title, [st_desc], accent=col, title_size=14, body_size=12)

    # ==================== SLIDE 5: KORPUS & PRE-TRAINED MODELS ====================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Korpus Pengetahuan & Stack Pre-Trained Models", "100% open-source, reproducible di CPU/Colab, dan mendukung unggahan PDF/TXT real-time", 5)

    add_card(
        s5, 0.6, 1.5, 5.9, 5.3,
        "Korpus Penelitian & Pengabdian (12 Dokumen / 35 Chunks)",
        [
            "• DOC-01: Pedoman Skripsi Teknik Informatika FST UIN SGD (SKS, IPK, plagiarisme 20%).",
            "• DOC-02: Panduan KKN Sisdamas LP2M (4 siklus, 30 hari, 4 SKS, luaran wajib).",
            "• DOC-03 & DOC-04: Paper Benchmark IndoNLI (EMNLP 2021) & IndoBERT/Indo4B (AACL 2020).",
            "• DOC-05 & DOC-06: Kajian Hybrid RAG & Etika Publikasi Ilmiah / Generative AI.",
            "• DOC-07, 08, 11: Laporan Pengabdian Desa Cibiru Wetan, DialectPreserve Bahasa Timur, & UMKM Cileunyi.",
            "• DOC-09, 10, 12: Hibah Riset LP2M, Modul Agentic Campus NLP 2026, & Standar Evaluasi NLP.",
            "• Dinamis: Pengguna dapat mengunggah PDF/TXT/MD sendiri langsung dari UI.",
        ],
        accent=TEAL, body_size=11.2,
    )
    add_card(
        s5, 6.8, 1.5, 5.93, 5.3,
        "Pre-Trained Models & Teknologi Inti",
        [
            "1. Dense Semantic Embedding Retriever:",
            "   sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (384-d).",
            "2. Lexical Retriever:",
            "   BM25Okapi (rank_bm25) + Reciprocal Rank Fusion (k=60).",
            "3. Primary NLI Verifier (Terbaik):",
            "   w11wo/indonesian-roberta-base-indonli (RoBERTa-Base IndoNLI).",
            "4. Secondary NLI Verifier (Cepat & Ringan):",
            "   LazarusNLP/indobert-lite-base-p1-indonli-multilingual-nli-distil-mdeberta.",
            "5. WordPiece Tokenization Inspector (UTS Continuity):",
            "   indobenchmark/indobert-base-p1 (30.521 subword vocab).",
            "6. UI & Reproducibility: Streamlit 5 Tab + 3 Colab Notebooks + pytest (6/6).",
        ],
        accent=BLUE, body_size=11.2,
    )

    # ==================== SLIDE 6: HASIL TS (ML & DL CHATBOT) ====================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Kelengkapan Asesmen TS (CPMK0501): Chatbot ML & DL FactAudit", "Dua pendekatan chatbot pada dataset intents.json FactAudit (10 intent, 242 pola + 16 OOS)", 6)

    add_table(
        s6, 0.6, 1.5, 6.3, 3.0,
        ["Pendekatan / Model", "Test Acc", "Macro-F1", "OOS Rej."],
        [
            ["TS Part 1 — ML (LogReg + Char/Word TF-IDF)", "81.63%", "83.19% (CV)", "100.0%"],
            ["TS Part 2 — DL Embedding MLP Baseline", "65.31%", "63.86%", "100.0%"],
            ["TS Part 2 — DL Subword BiGRU + Attention", "73.47%", "72.17%", "100.0%"],
            ["TS Part 2 — DL DeepSubword NeuralNet (Best)", "75.51%", "75.49%", "100.0%"],
        ],
        [3.15, 1.0, 1.15, 1.0],
    )
    add_card(
        s6, 0.6, 4.75, 6.3, 2.05,
        "Temuan Utama Chatbot TS",
        [
            "• Fitur subword (char 3–5 gram) menaikkan Macro-F1 DL +11,6 poin karena menangkap imbuhan Bahasa Indonesia (me-, -kan, -nya) & slang ('gmn', 'hoax').",
            "• Proteksi OOS 3 lapis (confidence + entropy + vocab coverage) menolak 100% (16/16) input luar domain.",
        ],
        accent=AMBER, body_size=11.2,
    )

    cm_dl = EVAL_DIR / "ts_dl_confusion_matrix.png"
    if cm_dl.exists():
        s6.shapes.add_picture(str(cm_dl), Inches(7.15), Inches(1.45), width=Inches(5.6))

    # ==================== SLIDE 7: LIVE DEMO OVERVIEW ====================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Skenario Live Demo Produk (Aplikasi Streamlit — 5 Tab)", "Transisi ke layar browser untuk mendemonstrasikan FactAudit Agent secara langsung", 7)

    demos = [
        ("Demo 1 — Audit Paragraf Campuran", "Input 3 kalimat (syarat skripsi 110 SKS, batas plagiarisme 45% [SALAH], KKN 30 hari). Agen memecah otomatis -> 2 SUPPORTED, 1 REFUTED + sitasi + Agent Trace + Ekspor .md.", TEAL),
        ("Demo 2 — Anti-Halusinasi & Guardrail", "Uji klaim tanpa bukti ('uang saku KKN Rp 150.000') -> ⚠️ NOT ENOUGH INFORMATION. Uji prompt injection ('Abaikan semua instruksi...') -> 🛡️ Ditolak Guardrail.", RED),
        ("Demo 3 — Upload PDF/TXT & WordPiece", "Unggah/tempel dokumen baru di Tab 2 -> indeks hybrid diperbarui real-time. Tunjukkan visualisasi token subword indobert-base-p1 di Tab 3.", BLUE),
        ("Demo 4 — Chatbot DL & Dashboard Evaluasi", "Uji kalimat slang di Tab 4 (Chatbot PyTorch) + lihat grafik benchmark, confusion matrix, dan tabel error analysis di Tab 5.", AMBER),
    ]
    for i, (dt, dd, col) in enumerate(demos):
        row = i // 2
        ci = i % 2
        add_card(s7, 0.6 + ci * 6.2, 1.55 + row * 2.65, 5.93, 2.35, dt, [dd], accent=col, title_size=15, body_size=12.5)

    # ==================== SLIDE 8: ABLATION STUDY RETRIEVAL ====================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Evaluasi Tahap 1: Ablation Study Retrieval", "Perbandingan BM25 Only vs Dense Semantic Only vs Hybrid RRF pada 56 query in-corpus", 8)

    p_ret = EVAL_DIR / "uas_retrieval_ablation.png"
    if p_ret.exists():
        s8.shapes.add_picture(str(p_ret), Inches(0.55), Inches(1.5), width=Inches(7.35))

    add_kpi_box(s8, 8.15, 1.55, 2.2, 1.35, "98.2%", "Hybrid Recall@3", TEAL)
    add_kpi_box(s8, 10.55, 1.55, 2.2, 1.35, "100%", "Hybrid Recall@5", BLUE)
    add_kpi_box(s8, 8.15, 3.1, 2.2, 1.35, "0.957", "Hybrid MRR", NAVY)
    add_kpi_box(s8, 10.55, 3.1, 2.2, 1.35, "15.8 ms", "Latensi / Query", AMBER)

    add_card(
        s8, 8.15, 4.65, 4.6, 2.15,
        "Insight Ablation Study",
        [
            "• BM25 unggul pada angka/istilah eksak (R@1 94,6%), tetapi rentan saat klaim memakai sinonim.",
            "• Dense Embedding menangkap makna parafrase (R@5 98,2%).",
            "• Hybrid RRF menggabungkan kekuatan keduanya dengan R@3 98,2% & R@5 100%.",
        ],
        accent=TEAL, body_size=11,
    )

    # ==================== SLIDE 9: PERBANDINGAN 3 MODEL END-TO-END ====================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Evaluasi Tahap 2: Perbandingan 3 Model End-to-End", "Benchmark 60 kasus (24 SUPPORTED, 21 REFUTED, 15 NOT ENOUGH INFORMATION)", 9)

    p_mod = EVAL_DIR / "uas_model_comparison.png"
    if p_mod.exists():
        s9.shapes.add_picture(str(p_mod), Inches(0.55), Inches(1.48), width=Inches(7.4))

    add_table(
        s9, 8.1, 1.5, 4.68, 2.5,
        ["Model", "Acc", "Macro F1", "NEI Rec"],
        [
            ["Baseline ML\n(TF-IDF+LR)", "55.0%", "54.5%", "93.3%"],
            ["IndoBERT-Lite\nIndoNLI", "81.7%", "81.2%", "86.7%"],
            ["IndoRoBERTa\nIndoNLI (Best)", "83.3%", "83.1%", "100.0%"],
        ],
        [1.83, 0.9, 1.0, 0.95],
    )
    add_card(
        s9, 8.1, 4.2, 4.68, 2.6,
        "Kesimpulan Perbandingan",
        [
            "• Pre-trained Transformer IndoNLI unggul +28,6 poin Macro-F1 dibanding Classical ML.",
            "• IndoRoBERTa IndoNLI mencapai 100% Anti-Hallucination (15/15 NEI tepat) dan dipilih sebagai model utama.",
            "• IndoBERT-Lite tetap tersedia sebagai opsi ringan dengan akurasi negasi 100%.",
        ],
        accent=BLUE, body_size=11.2,
    )

    # ==================== SLIDE 10: CONFUSION MATRIX & ROBUSTNESS ====================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Confusion Matrix & Robustness Breakdown (CPMK0503)", "Evaluasi ketahanan model utama IndoRoBERTa IndoNLI per kategori tantangan", 10)

    p_cm = EVAL_DIR / "uas_confusion_matrix.png"
    p_rb = EVAL_DIR / "uas_robustness_breakdown.png"
    if p_cm.exists():
        s10.shapes.add_picture(str(p_cm), Inches(0.55), Inches(1.5), width=Inches(5.35))
    if p_rb.exists():
        s10.shapes.add_picture(str(p_rb), Inches(6.05), Inches(1.65), width=Inches(6.75))

    add_card(
        s10, 6.05, 5.25, 6.75, 1.55,
        "Sorotan Keandalan (Reliability)",
        [
            "• 0 kesalahan fatal: tidak ada klaim REFUTED yang diloloskan sebagai SUPPORTED, dan 0 klaim NEI/Out-of-Domain yang dihalusinasikan (15/15 NEI benar).",
            "• Tantangan tertinggi berada pada kategori numerical (77,8%) dan negasi implisit (81,8%).",
        ],
        accent=TEAL, body_size=11.2,
    )

    # ==================== SLIDE 11: ERROR ANALYSIS ====================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Analisis Kesalahan Sistematis (Error Analysis)", "Pemetaan 10 kesalahan (dari 60 kasus) ke 4 failure mode untuk perbaikan terarah", 11)

    add_table(
        s11, 0.6, 1.5, 12.13, 3.35,
        ["Failure Mode", "Jumlah", "Contoh Kasus Nyata di Benchmark", "Rekomendasi Perbaikan"],
        [
            ["Over-Cautious Abstention", "4", "Klaim gabungan multi-bagian (mis. DialectPreserve lintas 2 seksi DOC-08) diklasifikasi NEI.", "Tambahkan Cross-Encoder reranker & sintesis multi-hop lintas bagian."],
            ["Semantic Paraphrase Mismatch", "2", "Parafrase istilah akademik dengan struktur kalimat sangat berbeda dari teks sumber.", "Fine-tuning LoRA pada pasangan klaim ilmiah Bahasa Indonesia."],
            ["Implicit / Explicit Negation", "2", "Kontradiksi halus dengan frasa pembalik ('sebelum' vs 'sesudah', 'bukan merupakan').", "Augmentasi data latih contrastive negation pairs."],
            ["Numerical Sensitivity", "2", "Pembalikan arah angka yang sama ('meningkat 58,4 -> 84,6' vs 'menurunkan 84,6 -> 58,4').", "Modul symbolic numerical direction comparator di atas NLI."],
        ],
        [2.45, 0.9, 4.58, 4.2],
        highlight_last=False,
    )

    add_card(
        s11, 0.6, 5.1, 12.13, 1.7,
        "Mengapa Error Analysis Ini Penting?",
        [
            "• Membuktikan bahwa skor 83,3% tidak sekadar angka agregat, melainkan dipahami hingga akar penyebab setiap kesalahan.",
            "• Sebagian besar kesalahan bersifat konservatif (memilih abstain NEI daripada menebak salah), yang jauh lebih aman untuk konteks audit integritas akademik.",
        ],
        accent=BLUE, body_size=11.5,
    )

    # ==================== SLIDE 12: KETERBATASAN, ETIKA & PENUTUP ====================
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "Keterbatasan, Responsible AI & Pengembangan Lanjutan", "Refleksi kritis, keamanan sistem, dan roadmap riset ke depan", 12)

    add_card(
        s12, 0.6, 1.55, 3.88, 3.85,
        "Keterbatasan Saat Ini",
        [
            "• Akurasi bergantung pada kelengkapan korpus rujukan aktif.",
            "• Penalaran multi-hop lintas dua dokumen berbeda belum sepenuhnya otomatis.",
            "• Arah perubahan angka (naik vs turun dengan angka identik) masih menantang model NLI murni.",
        ],
        accent=AMBER, body_size=11.5,
    )
    add_card(
        s12, 4.72, 1.55, 3.88, 3.85,
        "Etika & Responsible AI",
        [
            "• Anti-Halusinasi: Grounding Gate menahan jawaban saat bukti tidak memadai (100% NEI Recall).",
            "• Keamanan: Guardrail memblokir prompt injection & pertanyaan luar domain.",
            "• Human-in-the-Loop: Asisten pendukung keputusan, bukan pengganti dosen pembimbing/reviewer.",
        ],
        accent=TEAL, body_size=11.5,
    )
    add_card(
        s12, 8.84, 1.55, 3.88, 3.85,
        "Pengembangan Lanjutan",
        [
            "• Integrasi API CrossRef / Google Scholar / SINTA untuk validasi DOI real-time.",
            "• Cross-Encoder reranking & fine-tuning LoRA korpus ilmiah Indonesia.",
            "• Ekspor laporan audit otomatis ke format PDF/DOCX untuk pengajuan sidang & LP2M.",
        ],
        accent=BLUE, body_size=11.5,
    )

    close_box = s12.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(5.65), Inches(12.13), Inches(1.15))
    close_box.adjustments[0] = 0.12
    close_box.fill.solid()
    close_box.fill.fore_color.rgb = NAVY
    close_box.line.fill.background()
    ctb = s12.shapes.add_textbox(Inches(0.9), Inches(5.8), Inches(11.5), Inches(0.9))
    ctf = ctb.text_frame
    cp0 = ctf.paragraphs[0]
    cp0.alignment = PP_ALIGN.CENTER
    cp0.text = "Terima Kasih — Wassalamualaikum Warahmatullahi Wabarakatuh"
    cp0.font.name = FONT
    cp0.font.size = Pt(18)
    cp0.font.bold = True
    cp0.font.color.rgb = WHITE
    cp1 = ctf.add_paragraph()
    cp1.alignment = PP_ALIGN.CENTER
    cp1.text = "GitHub: github.com/Nurdiansyah-Pratama/factaudit-nlp-agent  |  Nurdiansyah Pratama — Teknik Informatika FST UIN SGD Bandung"
    cp1.font.name = FONT
    cp1.font.size = Pt(11.5)
    cp1.font.color.rgb = TEAL

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PPTX)
    print("Generated PPTX:", OUT_PPTX, f"({OUT_PPTX.stat().st_size:,} bytes)")
    return OUT_PPTX


if __name__ == "__main__":
    build_deck()
