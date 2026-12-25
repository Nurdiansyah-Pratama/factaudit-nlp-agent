"""Record a smooth 1280x720 30fps HD Live Demo video of all 5 Streamlit tabs with animated Intro & Outro."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "video"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
PORT = 8507
APP_URL = f"http://127.0.0.1:{PORT}"
W, H, FPS = 1280, 720, 30


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_quad(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 2 * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 2 / 2


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_animated_card(
    out_mp4: Path,
    duration_sec: float,
    badge_text: str,
    title_text: str,
    subtitle_line1: str,
    subtitle_line2: str,
    footer_text: str,
    accent_rgb=(16, 185, 129),
) -> Path:
    """Render a sleek 1280x720 30fps animated title/outro video using Pillow + FFmpeg."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    total_frames = int(duration_sec * FPS)

    f_badge = load_font(18, bold=True)
    f_title = load_font(64, bold=True)
    f_sub1 = load_font(26, bold=False)
    f_sub2 = load_font(22, bold=False)
    f_foot = load_font(19, bold=True)

    # Pre-create base deep-navy gradient image
    y_grad = np.linspace(0, 1, H)[:, None]
    x_grad = np.linspace(0, 1, W)[None, :]
    r = (15 + 12 * x_grad + 6 * y_grad).astype(np.uint8)
    g = (23 + 22 * x_grad + 14 * y_grad).astype(np.uint8)
    b = (42 + 42 * x_grad + 28 * y_grad).astype(np.uint8)
    base_rgb = np.stack([r, g, b], axis=-1)

    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    for idx in range(total_frames):
        t_sec = idx / FPS
        img = Image.fromarray(base_rgb.copy(), mode="RGB").convert("RGBA")
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # Left vertical emerald bar sweep-in (0.0s -> 0.7s)
        bar_p = ease_out_cubic(t_sec / 0.7)
        draw.rectangle([0, 0, 18, int(H * bar_p)], fill=(*accent_rgb, 255))

        # Subtle floating glowing circles in background
        cx1 = int(1060 + 25 * math.sin(t_sec * 1.1))
        cy1 = int(170 + 18 * math.cos(t_sec * 0.9))
        draw.ellipse([cx1 - 190, cy1 - 190, cx1 + 190, cy1 + 190], fill=(37, 99, 235, 34))
        cx2 = int(1120 - 20 * math.cos(t_sec * 0.8))
        cy2 = int(560 + 16 * math.sin(t_sec * 1.0))
        draw.ellipse([cx2 - 150, cy2 - 150, cx2 + 150, cy2 + 150], fill=(*accent_rgb, 30))

        # Badge fade & slide-in (0.2s -> 0.9s)
        p_badge = ease_out_cubic((t_sec - 0.15) / 0.65)
        if p_badge > 0:
            bx = 100
            by = int(165 + (1 - p_badge) * 26)
            a = int(255 * p_badge)
            bbox = draw.textbbox((0, 0), badge_text, font=f_badge)
            bw = (bbox[2] - bbox[0]) + 36
            draw.rounded_rectangle([bx, by, bx + bw, by + 40], radius=20, fill=(30, 41, 59, int(230 * p_badge)), outline=(*accent_rgb, a), width=2)
            draw.text((bx + 18, by + 9), badge_text, font=f_badge, fill=(110, 231, 183, a))

        # Main title fade & slide-up (0.45s -> 1.25s)
        p_title = ease_out_cubic((t_sec - 0.40) / 0.75)
        if p_title > 0:
            ty = int(232 + (1 - p_title) * 34)
            draw.text((100, ty), title_text, font=f_title, fill=(255, 255, 255, int(255 * p_title)))

        # Accent underline expanding under title (0.75s -> 1.45s)
        p_line = ease_out_cubic((t_sec - 0.75) / 0.65)
        if p_line > 0:
            draw.rounded_rectangle([100, 320, 100 + int(340 * p_line), 326], radius=3, fill=(*accent_rgb, int(255 * p_line)))

        # Subtitles (0.85s -> 1.65s)
        p_sub = ease_out_cubic((t_sec - 0.85) / 0.70)
        if p_sub > 0:
            sy = int(350 + (1 - p_sub) * 24)
            draw.text((100, sy), subtitle_line1, font=f_sub1, fill=(226, 232, 240, int(255 * p_sub)))
            draw.text((100, sy + 42), subtitle_line2, font=f_sub2, fill=(148, 163, 184, int(255 * p_sub)))

        # Bottom glass card (1.2s -> 1.95s)
        p_foot = ease_out_cubic((t_sec - 1.15) / 0.70)
        if p_foot > 0:
            fy = int(540 + (1 - p_foot) * 24)
            draw.rounded_rectangle(
                [100, fy, 1180, fy + 74],
                radius=14,
                fill=(30, 41, 59, int(220 * p_foot)),
                outline=(51, 65, 85, int(240 * p_foot)),
                width=2,
            )
            draw.text((128, fy + 23), footer_text, font=f_foot, fill=(241, 245, 249, int(255 * p_foot)))

        # Subtle bottom progress bar
        prog = ease_in_out_quad(t_sec / duration_sec)
        draw.rectangle([0, H - 6, int(W * prog), H], fill=(37, 99, 235, 255))

        comp = Image.alpha_composite(img, overlay).convert("RGB")
        # Fade out on last 0.45s
        if t_sec > duration_sec - 0.45:
            fade = max(0.0, (duration_sec - t_sec) / 0.45)
            arr = (np.asarray(comp, dtype=np.float32) * fade).astype(np.uint8)
        else:
            arr = np.asarray(comp, dtype=np.uint8)
        proc.stdin.write(arr.tobytes())

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed rendering {out_mp4}")
    return out_mp4


def wait_for_streamlit(timeout_sec: int = 45) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{APP_URL}/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("Streamlit server failed to start in time.")


def smooth_scroll(page: Page, target_y: int, steps: int = 24, delay: float = 0.04) -> None:
    """Smoothly scroll whichever container actually scrolls in Streamlit."""
    current_y = page.evaluate(
        """() => {
            const cands = [
                document.querySelector('[data-testid="stMain"]'),
                document.querySelector('[data-testid="stAppViewContainer"]'),
                document.querySelector('section.main'),
                document.documentElement
            ].filter(Boolean);
            for (const el of cands) {
                if (el.scrollHeight > el.clientHeight + 20) return el.scrollTop || 0;
            }
            return window.scrollY || 0;
        }"""
    )
    for i in range(1, steps + 1):
        p = ease_in_out_quad(i / steps)
        y = int(current_y + (target_y - current_y) * p)
        page.evaluate(
            """(y) => {
                const cands = [
                    document.querySelector('[data-testid="stMain"]'),
                    document.querySelector('[data-testid="stAppViewContainer"]'),
                    document.querySelector('section.main'),
                    document.documentElement
                ].filter(Boolean);
                for (const el of cands) {
                    if (el.scrollHeight > el.clientHeight + 20) el.scrollTo(0, y);
                }
                window.scrollTo(0, y);
            }""",
            y,
        )
        time.sleep(delay)


def get_max_scroll(page: Page) -> int:
    return int(
        page.evaluate(
            """() => {
                const cands = [
                    document.querySelector('[data-testid="stMain"]'),
                    document.querySelector('[data-testid="stAppViewContainer"]'),
                    document.querySelector('section.main'),
                    document.documentElement
                ].filter(Boolean);
                let best = 0;
                for (const el of cands) {
                    const m = (el.scrollHeight || 0) - (el.clientHeight || 720);
                    if (m > best) best = m;
                }
                return Math.max(0, best);
            }"""
        )
    )


def inject_cursor_overlay(page: Page) -> None:
    """Inject a sleek animated cursor ring so clicks and navigation are visually obvious in the recording."""
    page.add_init_script(
        """
        window.addEventListener('DOMContentLoaded', () => {
            const dot = document.createElement('div');
            dot.id = 'demo-cursor-dot';
            Object.assign(dot.style, {
                position: 'fixed', width: '18px', height: '18px', borderRadius: '50%',
                background: 'rgba(37, 99, 235, 0.35)', border: '2.5px solid #2563eb',
                pointerEvents: 'none', zIndex: '999999', transform: 'translate(-50%, -50%)',
                transition: 'width 0.15s ease, height 0.15s ease, background 0.15s ease',
                left: '-50px', top: '-50px'
            });
            document.body.appendChild(dot);
            document.addEventListener('mousemove', e => {
                dot.style.left = e.clientX + 'px';
                dot.style.top = e.clientY + 'px';
            }, true);
            document.addEventListener('mousedown', () => {
                dot.style.width = '28px'; dot.style.height = '28px';
                dot.style.background = 'rgba(16, 185, 129, 0.45)';
            }, true);
            document.addEventListener('mouseup', () => {
                dot.style.width = '18px'; dot.style.height = '18px';
                dot.style.background = 'rgba(37, 99, 235, 0.35)';
            }, true);
        });
        """
    )


def glide_and_click(page: Page, locator, pause_before: float = 0.45, pause_after: float = 0.8) -> None:
    locator.scroll_into_view_if_needed()
    time.sleep(0.25)
    box = locator.bounding_box()
    if box:
        tx = box["x"] + box["width"] * 0.5
        ty = box["y"] + box["height"] * 0.5
        page.mouse.move(tx, ty, steps=18)
        time.sleep(pause_before)
        page.mouse.click(tx, ty)
    else:
        locator.click()
    time.sleep(pause_after)


def select_preset(page: Page, option_substring: str) -> None:
    sb = page.get_by_role("combobox", name="Contoh Skenario Demo:")
    glide_and_click(page, sb, pause_before=0.35, pause_after=0.65)
    opt = page.get_by_role("option").filter(has_text=option_substring).first
    glide_and_click(page, opt, pause_before=0.35, pause_after=0.95)


def wait_streamlit_idle(page: Page, max_wait: float = 25.0) -> None:
    time.sleep(0.6)
    deadline = time.time() + max_wait
    while time.time() < deadline:
        running = page.locator('[data-testid="stStatusWidget"]').count()
        if running == 0:
            time.sleep(0.5)
            return
        time.sleep(0.35)


def record_streamlit_walkthrough(raw_video_dir: Path) -> Path:
    raw_video_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)

        # 1. Warmup context (pre-loads cached Transformer NLI + DL chatbot BEFORE recording starts!)
        print("[Warmup] Memuat cache model di Streamlit...")
        warm_ctx = browser.new_context(viewport={"width": W, "height": H})
        warm_page = warm_ctx.new_page()
        warm_page.goto(APP_URL, wait_until="networkidle")
        warm_page.wait_for_selector(".hero-banner", timeout=60000)
        wait_streamlit_idle(warm_page, max_wait=45.0)
        # Warmup: also warm up IndoRoBERTa for crisp 100% accurate live demo!
        warm_page.get_by_role("combobox", name="Model Pre-trained NLI").click()
        warm_page.get_by_role("option").filter(has_text="IndoRoBERTa").first.click()
        wait_streamlit_idle(warm_page, max_wait=45.0)
        # Warm up Tab 3 WordPiece & Tab 4 DL Chatbot silently
        warm_page.get_by_role("tab", name="🧩 WordPiece & NLI Inspector").click()
        warm_page.get_by_role("button", name="🔬 Inspeksi WordPiece & Jalankan Verifikasi NLI").click()
        wait_streamlit_idle(warm_page, max_wait=30.0)
        warm_page.get_by_role("tab", name="💬 Chatbot DL (TS Part 2)").click()
        wait_streamlit_idle(warm_page, max_wait=20.0)
        warm_ctx.close()
        print("[Warmup] Selesai! Mulai merekam live demo...")

        # 2. Recorded context — clean, smooth walkthrough of ALL 5 tabs!
        ctx = browser.new_context(
            viewport={"width": W, "height": H},
            record_video_dir=str(raw_video_dir),
            record_video_size={"width": W, "height": H},
        )
        page = ctx.new_page()
        inject_cursor_overlay(page)

        page.goto(APP_URL, wait_until="networkidle")
        page.wait_for_selector(".hero-banner", timeout=30000)
        wait_streamlit_idle(page)
        time.sleep(2.5)  # Let entrance animation shine!

        # Select primary best model (IndoRoBERTa Base IndoNLI) in sidebar for live demo
        sb_model = page.get_by_role("combobox", name="Model Pre-trained NLI")
        glide_and_click(page, sb_model, pause_before=0.3, pause_after=0.5)
        glide_and_click(page, page.get_by_role("option").filter(has_text="IndoRoBERTa").first, pause_before=0.3, pause_after=0.6)
        wait_streamlit_idle(page)
        time.sleep(1.5)

        # ==================== TAB 1: AUDIT KLAIM & PARAGRAF ====================
        print("[Record] Tab 1: Audit Paragraf Campuran...")
        select_preset(page, "Paragraf Campuran")
        time.sleep(1.6)
        run_btn = page.get_by_role("button", name="🚀 Jalankan FactAudit Agent")
        glide_and_click(page, run_btn, pause_before=0.4, pause_after=0.5)
        wait_streamlit_idle(page)
        time.sleep(3.5)  # Show KPI cards + Klaim #1 SUPPORTED

        # Scroll to Klaim #2 (REFUTED) and open its Agent Trace + Probability Bar Chart!
        smooth_scroll(page, 460)
        time.sleep(2.2)
        trace_expanders = page.locator("summary").filter(has_text="Distribusi Probabilitas & Agent Trace")
        if trace_expanders.count() >= 2:
            glide_and_click(page, trace_expanders.nth(1), pause_before=0.35, pause_after=1.0)
            smooth_scroll(page, 620)
            time.sleep(4.2)  # Clear look at bar chart & 5-step Agent Trace!

        # Scroll to Klaim #3 (SUPPORTED) + Download .md button
        smooth_scroll(page, 1080)
        time.sleep(3.2)

        # Scenario 1B: Anti-Hallucination (NEI)
        print("[Record] Tab 1: Uji Anti-Halusinasi (NEI)...")
        smooth_scroll(page, 0)
        time.sleep(0.8)
        select_preset(page, "Klaim Tanpa Bukti")
        time.sleep(1.3)
        glide_and_click(page, run_btn, pause_before=0.35, pause_after=0.5)
        wait_streamlit_idle(page)
        smooth_scroll(page, 310)
        time.sleep(3.8)  # Show NOT ENOUGH INFORMATION clearly

        # Scenario 1C: Prompt Injection Guardrail + Multi-Turn Memory
        print("[Record] Tab 1: Uji Guardrail Prompt Injection & Memory...")
        smooth_scroll(page, 0)
        time.sleep(0.6)
        select_preset(page, "Guardrail Prompt Injection")
        time.sleep(1.3)
        glide_and_click(page, run_btn, pause_before=0.35, pause_after=0.5)
        wait_streamlit_idle(page)
        smooth_scroll(page, 330)
        first_trace = page.locator("summary").filter(has_text="Distribusi Probabilitas & Agent Trace").first
        if first_trace.count() > 0:
            glide_and_click(page, first_trace, pause_before=0.3, pause_after=1.0)
        time.sleep(3.2)
        mem_exp = page.locator("summary").filter(has_text="Multi-Turn Agent Memory").first
        if mem_exp.count() > 0:
            glide_and_click(page, mem_exp, pause_before=0.3, pause_after=1.0)
            smooth_scroll(page, get_max_scroll(page))
            time.sleep(3.0)

        # ==================== TAB 2: UPLOAD DOKUMEN PDF/TXT ====================
        print("[Record] Tab 2: Upload / Indeks Dokumen Baru...")
        smooth_scroll(page, 0)
        time.sleep(0.6)
        glide_and_click(page, page.get_by_role("tab", name="📄 Upload Dokumen PDF/TXT"), pause_before=0.35, pause_after=1.6)

        title_in = page.get_by_label("Atau tempel teks rujukan langsung — Judul Dokumen:")
        glide_and_click(page, title_in, pause_before=0.3, pause_after=0.3)
        title_in.type("Laporan Riset Kampus 2026", delay=35)
        time.sleep(0.5)

        body_in = page.get_by_label("Isi Teks Rujukan:")
        glide_and_click(page, body_in, pause_before=0.3, pause_after=0.3)
        body_in.type(
            "Tim Riset AI FST UIN Sunan Gunung Djati Bandung merilis purwarupa FactAudit v2 pada Desember 2026 dengan akurasi pengujian 91 persen pada 120 artikel ilmiah berbahasa Indonesia.",
            delay=16,
        )
        time.sleep(0.8)

        idx_btn = page.get_by_role("button", name="📥 Indeks ke Korpus & Perbarui Hybrid Retriever")
        glide_and_click(page, idx_btn, pause_before=0.35, pause_after=0.5)
        wait_streamlit_idle(page)
        time.sleep(2.8)  # Show green success & sidebar chunk counter increment (35 -> 36)!

        kb_exp = page.locator("summary").filter(has_text="Lihat Daftar Dokumen di Korpus Aktif").first
        if kb_exp.count() > 0:
            glide_and_click(page, kb_exp, pause_before=0.3, pause_after=0.8)
            smooth_scroll(page, 420)
            time.sleep(3.5)

        # ==================== TAB 3: WORDPIECE & NLI INSPECTOR ====================
        print("[Record] Tab 3: WordPiece & NLI Inspector...")
        smooth_scroll(page, 0)
        time.sleep(0.6)
        glide_and_click(page, page.get_by_role("tab", name="🧩 WordPiece & NLI Inspector"), pause_before=0.35, pause_after=1.8)

        wp_btn = page.get_by_role("button", name="🔬 Inspeksi WordPiece & Jalankan Verifikasi NLI")
        glide_and_click(page, wp_btn, pause_before=0.35, pause_after=0.5)
        wait_streamlit_idle(page)
        smooth_scroll(page, 260)
        time.sleep(3.5)  # Show REFUTED + numerical note + bar chart
        smooth_scroll(page, 640)
        time.sleep(4.2)  # Show colorful WordPiece subword pills clearly!

        # ==================== TAB 4: CHATBOT DL (TS PART 2) ====================
        print("[Record] Tab 4: Chatbot Deep Learning (Slang + OOS)...")
        smooth_scroll(page, 0)
        time.sleep(0.6)
        glide_and_click(page, page.get_by_role("tab", name="💬 Chatbot DL (TS Part 2)"), pause_before=0.35, pause_after=1.8)

        chat_in = page.get_by_label("Tanyakan seputar FactAudit, cek hoaks, atau istilah NLI:")
        chat_btn = page.get_by_role("button", name="💬 Kirim ke Chatbot DL")

        glide_and_click(page, chat_in, pause_before=0.3, pause_after=0.3)
        chat_in.type("gmn cara cek hoax yg nyebar di grup?", delay=35)
        time.sleep(0.5)
        glide_and_click(page, chat_btn, pause_before=0.35, pause_after=0.6)
        wait_streamlit_idle(page)
        time.sleep(4.0)  # Show green Intent: fact_check + Top Attention Tokens clearly!

        glide_and_click(page, chat_in, pause_before=0.3, pause_after=0.3)
        chat_in.fill("")
        chat_in.type("Tolong buatkan resep rendang daging sapi padang", delay=30)
        time.sleep(0.5)
        glide_and_click(page, chat_btn, pause_before=0.35, pause_after=0.6)
        wait_streamlit_idle(page)
        time.sleep(4.0)  # Show yellow Out-of-Scope Fallback clearly!

        # ==================== TAB 5: EVALUASI & ERROR ANALYSIS ====================
        print("[Record] Tab 5: Dashboard Evaluasi & Error Analysis (CPMK0503)...")
        smooth_scroll(page, 0)
        time.sleep(0.6)
        glide_and_click(page, page.get_by_role("tab", name="📊 Evaluasi & Error Analysis (CPMK0503)"), pause_before=0.35, pause_after=1.0)
        wait_streamlit_idle(page)
        time.sleep(3.5)  # Show 4 top KPI metrics clearly!

        max_s = get_max_scroll(page)
        # Walk smoothly down Tab 5 in 5 well-paced stops so EVERY chart & table is readable!
        for frac, hold in [(0.20, 4.0), (0.42, 4.2), (0.65, 4.2), (0.85, 4.0), (1.0, 3.8)]:
            smooth_scroll(page, int(max_s * frac), steps=28, delay=0.045)
            time.sleep(hold)

        video_path = Path(page.video.path())
        ctx.close()
        browser.close()
        return video_path


def stitch_final_video(intro_mp4: Path, demo_webm: Path, outro_mp4: Path, final_mp4: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    demo_mp4 = VIDEO_DIR / "_demo_normalized.mp4"

    # 1. Convert Playwright webm to crisp 1280x720 30fps H.264 mp4
    subprocess.check_call(
        [
            ffmpeg, "-y", "-i", str(demo_webm),
            "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "18",
            "-an", str(demo_mp4),
        ],
        stderr=subprocess.DEVNULL,
    )

    # Measure exact durations using OpenCV
    def get_dur(p: Path) -> float:
        cap = cv2.VideoCapture(str(p))
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        cap.release()
        return frames / fps

    d_intro = get_dur(intro_mp4)
    d_demo = get_dur(demo_mp4)
    fade = 0.6
    off1 = max(0.5, d_intro - fade)
    off2 = max(1.0, d_intro + d_demo - 2 * fade)
    print(f"[FFmpeg] Stitching: Intro ({d_intro:.1f}s) + Demo ({d_demo:.1f}s) + Outro (3.5s)...")

    filter_complex = (
        f"[0:v][1:v]xfade=transition=fade:duration={fade}:offset={off1:.3f}[v01];"
        f"[v01][2:v]xfade=transition=fade:duration={fade}:offset={off2:.3f},format=yuv420p[vout]"
    )
    subprocess.check_call(
        [
            ffmpeg, "-y",
            "-i", str(intro_mp4),
            "-i", str(demo_mp4),
            "-i", str(outro_mp4),
            "-filter_complex", filter_complex,
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-movflags", "+faststart",
            str(final_mp4),
        ],
        stderr=subprocess.DEVNULL,
    )
    demo_mp4.unlink(missing_ok=True)
    final_dur = get_dur(final_mp4)
    print(f"[DONE] Final HD video saved: {final_mp4} ({final_dur:.1f}s, {final_mp4.stat().st_size / (1024*1024):.2f} MB)")


def main() -> None:
    intro_mp4 = VIDEO_DIR / "01_Intro_Animasi_FactAudit_Agent.mp4"
    outro_mp4 = VIDEO_DIR / "03_Outro_Animasi_FactAudit_Agent.mp4"
    final_mp4 = VIDEO_DIR / "Live_Demo_FactAudit_Agent_HD.mp4"
    raw_dir = VIDEO_DIR / "_raw_playwright"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)

    if not intro_mp4.exists() or not outro_mp4.exists():
        print("[1/4] Merender animasi Intro & Outro HD (1280x720 @ 30fps)...")
        render_animated_card(
            intro_mp4,
            duration_sec=4.5,
            badge_text="LIVE DEMO PRODUK  •  UAS NLP 2026 (CPMK0503)",
            title_text="FactAudit Agent",
            subtitle_line1="Autonomous Hybrid RAG & Pre-Trained IndoNLI Claim Verification Agent",
            subtitle_line2="Audit Klaim  •  Upload PDF/TXT  •  WordPiece Inspector  •  Chatbot DL  •  Evaluasi",
            footer_text="Nurdiansyah Pratama (Kelas NLP B — Bidang Penelitian & Pengabdian)  |  UIN SGD Bandung",
        )
        render_animated_card(
            outro_mp4,
            duration_sec=3.5,
            badge_text="END-TO-END LIVE DEMO SELESAI",
            title_text="FactAudit Agent",
            subtitle_line1="Accuracy 83.3%  •  Macro-F1 83.1%  •  Anti-Hallucination 100%",
            subtitle_line2="Kode Sumber, 3 Colab Notebooks, & Aplikasi Streamlit Tersedia di GitHub",
            footer_text="github.com/Nurdiansyah-Pratama/factaudit-nlp-agent  |  Terima Kasih",
        )
    else:
        print("[1/4] Menggunakan animasi Intro & Outro HD yang sudah dirender...")

    print("[2/4] Menjalankan Streamlit server lokal di port", PORT)
    st_cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.port", str(PORT), "--server.headless", "true"]
    st_proc = subprocess.Popen(st_cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_streamlit(timeout_sec=45)
        print("[3/4] Merekam skenario Live Demo lengkap (Tab 1 s.d. Tab 5)...")
        demo_webm = record_streamlit_walkthrough(raw_dir)
    finally:
        st_proc.terminate()
        try:
            st_proc.wait(timeout=8)
        except Exception:
            st_proc.kill()

    print("[4/4] Menggabungkan Intro + Live Demo + Outro menjadi MP4 siap OBS...")
    stitch_final_video(intro_mp4, demo_webm, outro_mp4, final_mp4)
    shutil.rmtree(raw_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
