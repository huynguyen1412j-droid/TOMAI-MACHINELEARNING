from __future__ import annotations

import base64
import io
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from inference_code2 import (
    load_code2_model,
    load_disease_info,
    load_image_safely,
    load_yolo_detector,
    predict_code2,
)

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "tomai_logo.jpg"
BG_PATH = BASE_DIR / "assets" / "greenhouse_walk_bg.jpg"
SAMPLES_DIR = BASE_DIR / "sample_images"
MODELS_DIR = BASE_DIR / "models"
INFO_PATH = BASE_DIR / "disease_info.json"
YOLO_PATH = MODELS_DIR / "yolo_leaf_wayA_best.pt"

MODEL_SPECS = {
    "ResNet50": MODELS_DIR / "resnet50_code2.pt",
    "EfficientNetB0": MODELS_DIR / "effnetb0_code2.pt",
    "MobileNetV2_B": MODELS_DIR / "mobilenetv2_code2.pt",
}

BENCHMARK_CODE2 = [
    {"Mô hình (CODE_2)": "ResNet50", "Best Val Acc (%)": 90.47, "Best Val Loss": 0.2890, "Số epoch": 25, "Kích thước": "90,0 MB", "Trọng số Ensemble": "45%", "Tiền xử lý": "Resize 224 + ImageNet Norm"},
    {"Mô hình (CODE_2)": "EfficientNetB0", "Best Val Acc (%)": 87.80, "Best Val Loss": 0.3889, "Số epoch": 30, "Kích thước": "15,6 MB", "Trọng số Ensemble": "30%", "Tiền xử lý": "Resize 224 + ImageNet Norm"},
    {"Mô hình (CODE_2)": "MobileNetV2_B", "Best Val Acc (%)": 86.04, "Best Val Loss": 0.8999, "Số epoch": 30, "Kích thước": "8,7 MB", "Trọng số Ensemble": "25%", "Tiền xử lý": "Cân sáng + Letterbox 224"},
]

BRAND_MESSAGE = (
    "TOMAI không chỉ là một mô hình trí tuệ nhân tạo nhận diện bệnh trên lá cà chua, "
    "mà còn là cầu nối giữa công nghệ và nông nghiệp. Thông qua việc phân tích hình ảnh "
    "và dự đoán tình trạng bệnh, TOMAI hướng đến hỗ trợ người nông dân phát hiện sớm nguy cơ, "
    "chăm sóc cây trồng hiệu quả và góp phần bảo vệ thành quả lao động."
)

GENERAL_PREVENTION = [
    ("🌱 Giống sạch & kháng bệnh", "Ưu tiên chọn hạt giống có nguồn gốc rõ ràng, có khả năng kháng nấm/virus (như gen Ty kháng TYLCV); xử lý hạt bằng nước ấm 50°C trong 25 phút trước khi gieo."),
    ("💧 Quản lý nước tưới & độ ẩm", "Tưới gốc hoặc tưới nhỏ giọt vào sáng sớm để lá khô nhanh; tránh tưới phun mưa lên tán lá vào chiều tối và giữ rãnh thoát nước tốt trong mùa mưa."),
    ("✂️ Mật độ trồng & cắt tỉa thoáng", "Làm giàn chắc chắn, tỉa chồi nách và cắt bỏ lá già cách mặt đất 20–30 cm giúp ánh nắng và gió lưu thông, hạn chế nấm mốc phát sinh."),
    ("🔄 Luân canh & vệ sinh đồng ruộng", "Luân canh cà chua với cây khác họ (họ Đậu, Lúa, Hành) sau 2–3 vụ; thu gom sạch tàn dư thực vật và khử trùng kéo cắt tỉa thường xuyên."),
    ("🛡️ Kiểm soát côn trùng môi giới", "Đặt bẫy dính vàng, che lưới chắn côn trùng giai đoạn cây con và theo dõi định kỳ mặt dưới lá để chặn sớm bọ phấn trắng và nhện đỏ."),
]

# (slug, page_key, icon_svg_or_emoji, display_label)
NAV_ITEMS = [
    ("tong-quan", "Tổng quan", "🏠", "Tổng quan"),
    ("nhan-dien", "Nhận diện", "🍃", "Nhận diện"),
    ("thu-vien", "Thư viện bệnh", "📖", "Thư viện bệnh"),
    ("lich-su", "Lịch sử", "🕒", "Lịch sử"),
    ("so-sanh", "So sánh mô hình", "📊", "So sánh mô hình"),
    ("huong-dan", "Hướng dẫn", "🛡️", "Hướng dẫn"),
]
SLUG_TO_PAGE = {slug: pk for slug, pk, _, _ in NAV_ITEMS}
PAGE_TO_SLUG = {pk: slug for slug, pk, _, _ in NAV_ITEMS}

page_icon = Image.open(LOGO_PATH) if LOGO_PATH.exists() else "🍅"
st.set_page_config(
    page_title="TOMAI — Nền tảng phân tích bệnh lá cà chua",
    page_icon=page_icon,
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_app_store() -> dict[str, Any]:
    return {
        "history": [],
        "selected_disease": "Tomato_Early_blight",
        "last_diagnosed": None,
        "last_sig": None,
    }


@st.cache_data
def file_to_b64(path_str: str) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    return base64.b64encode(p.read_bytes()).decode("ascii")


def pil_to_b64_jpeg(pil_img: Image.Image, size: tuple[int, int] | None = None, quality: int = 86) -> str:
    im = pil_img.convert("RGB")
    if size is not None:
        im = im.copy()
        im.thumbnail(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def get_sample_images(class_key: str) -> list[Path]:
    folder = SAMPLES_DIR / class_key
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})


@st.cache_resource
def get_model_cached(model_name: str, path_str: str, num_classes: int):
    return load_code2_model(model_name, path_str, num_classes=num_classes)


@st.cache_resource
def get_yolo_cached(path_str: str):
    return load_yolo_detector(path_str)


store = get_app_store()
class_names, disease_info = load_disease_info(INFO_PATH)
available = {name: p for name, p in MODEL_SPECS.items() if p.exists() and p.stat().st_size > 100_000}
has_yolo = YOLO_PATH.exists() and YOLO_PATH.stat().st_size > 100_000

model_options: list[str] = []
if len(available) >= 2:
    model_options.append("Ensemble (3 mô hình)")
model_options.extend(list(available.keys()))

# Resolve active page from URL query param (?page=...)
qp_slug = st.query_params.get("page", "nhan-dien")
if isinstance(qp_slug, list):
    qp_slug = qp_slug[0] if qp_slug else "nhan-dien"
active_page = SLUG_TO_PAGE.get(str(qp_slug), "Nhận diện")


def navigate_to(page_key: str):
    st.query_params["page"] = PAGE_TO_SLUG.get(page_key, "nhan-dien")
    st.rerun()


defaults = {
    "input_mode": "upload",
    "demo_sample_path": None,
    "cfg_model_choice": model_options[0] if model_options else None,
    "cfg_conf_threshold": 70,
    "cfg_use_yolo": has_yolo,
    "cfg_yolo_conf": 30,
    "cfg_use_bg_removal": True,
    "cfg_use_tta": True,
    "cfg_use_gradcam": True,
}
for k_def, v_def in defaults.items():
    if k_def not in st.session_state:
        st.session_state[k_def] = v_def

if model_options and st.session_state["cfg_model_choice"] not in model_options:
    st.session_state["cfg_model_choice"] = model_options[0]

logo_b64 = file_to_b64(str(LOGO_PATH))
bg_b64 = file_to_b64(str(BG_PATH))
bg_url_css = (
    f'background-image: url("data:image/jpeg;base64,{bg_b64}");'
    if bg_b64
    else "background: linear-gradient(135deg, #d7ecd8 0%, #f5f2e6 50%, #e1eedc 100%);"
)

# Build pure-HTML full-width top navigation bar matching the approved demo 1:1
logo_img_tag = f'<img class="tb-logo" src="data:image/jpeg;base64,{logo_b64}" alt="TOMAI"/>' if logo_b64 else '<span style="font-size:1.5rem;">🍅</span>'
nav_links_html = []
for slug, pk, icon, label in NAV_ITEMS:
    is_act = pk == active_page
    cls_str = "tb-link tb-link-active" if is_act else "tb-link"
    extra = f' <span class="tb-count">{len(store["history"])}</span>' if (pk == "Lịch sử" and store["history"]) else ""
    if pk == "Hướng dẫn":
        nav_links_html.append('<span class="tb-vsep"></span>')
    nav_links_html.append(f'<a class="{cls_str}" href="?page={slug}" target="_self"><span>{icon}</span><span>{label}</span>{extra}</a>')

css_and_chrome = f"""
<meta name="google" content="notranslate">
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {{
    font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}}
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu,
footer,
section[data-testid="stSidebar"],
button[data-testid="collapsedControl"] {{
    display: none !important;
}}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background: transparent !important;
}}
.block-container {{
    max-width: 1360px !important;
    padding-top: 78px !important;
    padding-bottom: 2rem !important;
    padding-left: 1.35rem !important;
    padding-right: 1.35rem !important;
    position: relative;
    z-index: 2;
}}
/* === FULL-WIDTH SOLID DARK FOREST-GREEN TOP NAVBAR (EXACT DEMO MATCH) === */
.tomai-topbar {{
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    height: 62px;
    z-index: 9999;
    background: linear-gradient(90deg, #0E3723 0%, #14482E 52%, #103C26 100%);
    box-shadow: 0 6px 24px rgba(7, 28, 17, 0.34);
    border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0 1.4rem;
}}
.tomai-topbar-inner {{
    width: 100%;
    max-width: 1340px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
}}
.tb-brand {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    text-decoration: none !important;
    flex-shrink: 0;
}}
.tb-logo {{
    width: 36px;
    height: 36px;
    border-radius: 10px;
    object-fit: cover;
    background: #FFFFFF;
    padding: 2px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
}}
.tb-title {{
    color: #FFFFFF !important;
    font-size: 1.32rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    line-height: 1;
}}
.tb-sep {{
    width: 1px;
    height: 22px;
    background: rgba(255, 255, 255, 0.30);
    margin: 0 0.15rem;
}}
.tb-sub {{
    color: #D6EADF !important;
    font-size: 0.84rem;
    font-weight: 500;
    white-space: nowrap;
}}
.tb-nav {{
    display: flex;
    align-items: center;
    gap: 0.32rem;
    flex-wrap: nowrap;
}}
.tb-vsep {{
    width: 1px;
    height: 22px;
    background: rgba(255, 255, 255, 0.24);
    margin: 0 0.35rem;
}}
.tb-link {{
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.46rem 0.88rem;
    border-radius: 11px;
    color: #EAF5EE !important;
    text-decoration: none !important;
    font-size: 0.86rem;
    font-weight: 600;
    white-space: nowrap;
    transition: background 0.18s ease, color 0.18s ease, transform 0.14s ease;
}}
.tb-link:hover {{
    background: rgba(255, 255, 255, 0.14);
    color: #FFFFFF !important;
}}
.tb-link-active {{
    background: linear-gradient(135deg, #E35D41 0%, #D2492E 100%) !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 14px rgba(223, 90, 63, 0.42);
}}
.tb-count {{
    background: rgba(255, 255, 255, 0.24);
    color: #FFFFFF;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.08rem 0.42rem;
    border-radius: 999px;
}}
/* === WALKING INTO A TOMATO GARDEN ANIMATED BACKGROUND === */
.tomai-bg-stage {{
    position: fixed;
    inset: 0;
    z-index: 0;
    overflow: hidden;
    pointer-events: none;
    background: #173420;
}}
.tomai-walk-base {{
    position: absolute;
    inset: -3%;
    {bg_url_css}
    background-size: cover;
    background-position: center 48%;
    filter: brightness(0.95) saturate(1.06);
}}
.tomai-walk-layer {{
    position: absolute;
    inset: -5%;
    {bg_url_css}
    background-size: cover;
    background-position: center 48%;
    transform-origin: 50% 48%;
    will-change: transform, opacity;
    filter: saturate(1.10) brightness(1.02);
}}
.tomai-walk-layer-1 {{ animation: tomaiWalkForward 20s linear infinite; }}
.tomai-walk-layer-2 {{ animation: tomaiWalkForward 20s linear -10s infinite; }}
@keyframes tomaiWalkForward {{
    0%   {{ transform: scale(1.00) translate3d(0, 0px, 0); opacity: 0; }}
    14%  {{ transform: scale(1.04) translate3d(0, -4px, 0); opacity: 1; }}
    30%  {{ transform: scale(1.09) translate3d(0, 3px, 0); opacity: 1; }}
    48%  {{ transform: scale(1.15) translate3d(0, -4px, 0); opacity: 1; }}
    66%  {{ transform: scale(1.21) translate3d(0, 3px, 0); opacity: 0.88; }}
    84%  {{ transform: scale(1.27) translate3d(0, -3px, 0); opacity: 0.35; }}
    100% {{ transform: scale(1.33) translate3d(0, 0px, 0); opacity: 0; }}
}}
.tomai-sunbeam {{
    position: absolute;
    top: -15%;
    left: 28%;
    width: 46%;
    height: 130%;
    background: radial-gradient(ellipse at 50% 25%, rgba(255, 248, 214, 0.34) 0%, rgba(255, 244, 200, 0.12) 48%, transparent 74%);
    animation: tomaiSunPulse 9s ease-in-out infinite alternate;
    filter: blur(16px);
}}
@keyframes tomaiSunPulse {{
    0%   {{ transform: scale(0.95) translateX(-2%); opacity: 0.55; }}
    100% {{ transform: scale(1.08) translateX(2%); opacity: 0.92; }}
}}
.tomai-bg-veil {{
    position: absolute;
    inset: 0;
    background:
        radial-gradient(ellipse 68% 54% at 54% 38%, rgba(252, 250, 244, 0.48) 0%, rgba(248, 248, 240, 0.22) 55%, rgba(16, 46, 28, 0.26) 100%),
        linear-gradient(180deg, rgba(16, 48, 30, 0.14) 0%, rgba(255, 252, 244, 0.12) 40%, rgba(16, 46, 28, 0.24) 100%);
}}
.tomai-particles {{ position: absolute; inset: 0; overflow: hidden; }}
.tomai-particles span {{
    position: absolute;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(255, 252, 224, 0.92) 0%, rgba(255, 234, 168, 0.38) 55%, transparent 76%);
    filter: blur(0.8px);
    animation: tomaiMoteDrift ease-in-out infinite;
}}
@keyframes tomaiMoteDrift {{
    0%   {{ transform: translate3d(0, 0, 0) scale(0.5); opacity: 0; }}
    25%  {{ opacity: 0.78; }}
    75%  {{ opacity: 0.55; }}
    100% {{ transform: translate3d(var(--dx, 40px), var(--dy, -70px), 0) scale(1.45); opacity: 0; }}
}}
.tomai-particles span:nth-child(1)  {{ left: 48%; top: 48%; width: 10px; height: 10px; --dx: -160px; --dy: -90px;  animation-duration: 9s;  animation-delay: 0s; }}
.tomai-particles span:nth-child(2)  {{ left: 52%; top: 46%; width: 14px; height: 14px; --dx: 170px;  --dy: -80px;  animation-duration: 11s; animation-delay: 1.5s; }}
.tomai-particles span:nth-child(3)  {{ left: 46%; top: 52%; width: 18px; height: 18px; --dx: -210px; --dy: 110px;  animation-duration: 13s; animation-delay: 3s; }}
.tomai-particles span:nth-child(4)  {{ left: 54%; top: 50%; width: 12px; height: 12px; --dx: 200px;  --dy: 120px;  animation-duration: 10s; animation-delay: 2s; }}
.tomai-particles span:nth-child(5)  {{ left: 50%; top: 44%; width: 22px; height: 22px; --dx: -110px; --dy: -140px; animation-duration: 14s; animation-delay: 4.5s; }}
.tomai-particles span:nth-child(6)  {{ left: 51%; top: 53%; width: 16px; height: 16px; --dx: 130px;  --dy: 150px;  animation-duration: 12s; animation-delay: 0.8s; }}
.tomai-particles span:nth-child(7)  {{ left: 44%; top: 46%; width: 11px; height: 11px; --dx: -240px; --dy: -30px;  animation-duration: 10s; animation-delay: 5s; }}
.tomai-particles span:nth-child(8)  {{ left: 56%; top: 47%; width: 15px; height: 15px; --dx: 240px;  --dy: -20px;  animation-duration: 11s; animation-delay: 6.2s; }}
.tomai-particles span:nth-child(9)  {{ left: 49%; top: 42%; width: 9px;  height: 9px;  --dx: 60px;   --dy: -160px; animation-duration: 9.5s; animation-delay: 3.6s; }}
.tomai-particles span:nth-child(10) {{ left: 47%; top: 55%; width: 20px; height: 20px; --dx: -150px; --dy: 140px;  animation-duration: 15s; animation-delay: 7s; }}
/* === FROSTED CREAM GLASS CARDS & LEFT VERTICAL RAIL === */
div[data-testid="stVerticalBlockBorderWrapper"],
[class*="st-key-tomai_left_rail"],
[class*="st-key-card_left"],
[class*="st-key-card_right"],
[class*="st-key-card_full"],
[class*="st-key-card_ref"] {{
    background: rgba(252, 250, 245, 0.94) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255, 255, 255, 0.92) !important;
    border-radius: 22px !important;
    box-shadow: 0 16px 38px rgba(10, 38, 22, 0.18) !important;
}}
div[data-testid="stVerticalBlockBorderWrapper"] > div {{
    padding: 0.35rem 0.45rem !important;
}}
.rail-steps {{ display: flex; flex-direction: column; gap: 0; margin-bottom: 0.7rem; }}
.rail-step-item {{ display: flex; align-items: center; gap: 0.68rem; }}
.rail-step-num {{
    width: 32px;
    height: 32px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.80rem;
    font-weight: 800;
    flex-shrink: 0;
}}
.rail-num-active {{ background: #DF5A3F; color: #FFFFFF; box-shadow: 0 4px 10px rgba(223, 90, 63, 0.36); }}
.rail-num-done   {{ background: #237A45; color: #FFFFFF; }}
.rail-num-idle   {{ background: #DCEAD5; color: #1B4E2F; }}
.rail-step-text {{ font-size: 0.90rem; font-weight: 700; color: #133B26; line-height: 1.2; }}
.rail-step-sub  {{ font-size: 0.72rem; color: #556E5F; line-height: 1.2; }}
.rail-vline {{ width: 2px; height: 18px; background: #C7D7C5; margin: 2px 0 2px 15px; border-radius: 2px; }}
.rail-vline-active {{ background: #DF5A3F; }}
.rail-section-title {{
    font-size: 0.88rem;
    font-weight: 800;
    color: #133B26;
    margin: 0.6rem 0 0.35rem 0;
    padding-top: 0.58rem;
    border-top: 1px solid #E2E9DF;
}}
/* === HERO HEADER === */
.tomai-page-hero {{
    text-align: center;
    margin: 0 auto 1rem auto;
    max-width: 760px;
    background: rgba(252, 250, 245, 0.78);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.82);
    border-radius: 18px;
    padding: 0.72rem 1.3rem 0.78rem 1.3rem;
    box-shadow: 0 8px 24px rgba(12, 42, 24, 0.12);
}}
.tomai-page-hero h1 {{
    color: #103A24 !important;
    font-size: 2.02rem !important;
    font-weight: 800 !important;
    margin: 0 !important;
    letter-spacing: -0.02em;
}}
.tomai-accent-line {{
    width: 54px;
    height: 3.5px;
    background: linear-gradient(90deg, #DF5A3F, #EA795D);
    border-radius: 99px;
    margin: 0.42rem auto 0.46rem auto;
}}
.tomai-page-hero p {{ color: #1F412E; font-size: 0.95rem; font-weight: 500; margin: 0; }}
/* === PREVIEW FRAME & BUTTONS === */
.tomai-preview-wrap {{
    position: relative;
    border-radius: 16px;
    overflow: hidden;
    background: #1A281F;
    box-shadow: 0 8px 22px rgba(15, 42, 26, 0.14);
    margin-bottom: 0.68rem;
}}
.tomai-preview-wrap img {{ width: 100%; height: 300px; object-fit: cover; display: block; }}
.tomai-preview-tag {{
    position: absolute;
    top: 12px;
    right: 12px;
    background: rgba(223, 90, 63, 0.93);
    color: #FFFFFF;
    font-size: 0.76rem;
    font-weight: 700;
    padding: 0.26rem 0.72rem;
    border-radius: 999px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.24);
}}
.tomai-preview-tag-green {{ background: rgba(18, 68, 42, 0.90); }}
[data-testid="stFileUploaderDropzone"] {{
    background: rgba(246, 243, 234, 0.90) !important;
    border: 2px dashed #B5C6B2 !important;
    border-radius: 14px !important;
    padding: 0.65rem 0.9rem !important;
}}
[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: #DF5A3F !important;
    background: rgba(253, 244, 240, 0.95) !important;
}}
button[kind="primary"] {{
    background: linear-gradient(135deg, #E25D42 0%, #D2492E 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 11px !important;
    font-weight: 700 !important;
    box-shadow: 0 5px 14px rgba(223, 90, 63, 0.30) !important;
}}
button[kind="secondary"] {{
    background: #FFFFFF !important;
    color: #164830 !important;
    border: 1.5px solid #BBD0BE !important;
    border-radius: 11px !important;
    font-weight: 600 !important;
}}
button[kind="secondary"]:hover {{
    border-color: #DF5A3F !important;
    color: #C8452B !important;
    background: #FFF7F4 !important;
}}
/* === RIGHT CARD RESULT COMPONENTS === */
.rc-header {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.85rem; }}
.rc-header-title {{ font-size: 1.08rem; font-weight: 800; color: #143D28; }}
.rc-pill-done {{ background: #DCEAD5; color: #205431; font-size: 0.78rem; font-weight: 700; padding: 0.26rem 0.78rem; border-radius: 999px; }}
.rc-pill-warn {{ background: #FDEFD1; color: #9A6700; font-size: 0.78rem; font-weight: 700; padding: 0.26rem 0.78rem; border-radius: 999px; }}
.rc-pill-err  {{ background: #FBE2DF; color: #B42B1E; font-size: 0.78rem; font-weight: 700; padding: 0.26rem 0.78rem; border-radius: 999px; }}
.rc-highlight {{
    background: linear-gradient(135deg, #FDF0EC 0%, #FCEAE5 100%);
    border: 1px solid #F6D8CE;
    border-radius: 16px;
    padding: 0.9rem 1rem;
    display: flex;
    align-items: center;
    gap: 0.85rem;
    margin-bottom: 0.95rem;
}}
.rc-highlight-healthy {{ background: linear-gradient(135deg, #ECF7EE 0%, #E3F3E7 100%); border: 1px solid #C6E5CD; }}
.rc-highlight-warn    {{ background: linear-gradient(135deg, #FEF7E4 0%, #FDF0CF 100%); border: 1px solid #F3D998; }}
.rc-thumb {{ width: 80px; height: 80px; border-radius: 12px; object-fit: cover; flex-shrink: 0; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12); border: 2px solid #FFFFFF; }}
.rc-vbar {{ width: 4px; height: 70px; border-radius: 99px; background: #DF5A3F; flex-shrink: 0; }}
.rc-vbar-green {{ background: #2D8A4E; }}
.rc-vbar-warn  {{ background: #D48806; }}
.rc-main-info {{ flex: 1; min-width: 0; }}
.rc-disease-name {{ color: #123D27; font-size: 1.24rem; font-weight: 800; margin: 0 0 0.12rem 0; line-height: 1.2; }}
.rc-sci-name {{ color: #7D463B; font-size: 0.78rem; font-style: italic; margin: 0 0 0.3rem 0; }}
.rc-conf-row {{ display: flex; align-items: center; gap: 0.65rem; }}
.rc-conf-pct {{ color: #DF5A3F; font-size: 1.78rem; font-weight: 800; line-height: 1; white-space: nowrap; }}
.rc-conf-pct-green {{ color: #1F7A41; }}
.rc-conf-bar-track {{ flex: 1; height: 9px; background: rgba(255, 255, 255, 0.80); border-radius: 999px; overflow: hidden; }}
.rc-conf-bar-fill {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, #DF5A3F 0%, #EA7459 100%); }}
.rc-conf-bar-fill-green {{ background: linear-gradient(90deg, #278649 0%, #52B16F 100%); }}
.rc-subhead {{ color: #143D28; font-size: 0.90rem; font-weight: 700; margin: 0.25rem 0 0.5rem 0; }}
.rc-prob-row {{ display: flex; align-items: center; gap: 0.55rem; padding: 0.38rem 0.55rem; border-radius: 10px; margin-bottom: 0.32rem; }}
.rc-prob-row-top {{ background: #FDF1ED; }}
.rc-prob-label {{ width: 136px; font-size: 0.82rem; font-weight: 600; color: #1D3E2B; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex-shrink: 0; }}
.rc-prob-row-top .rc-prob-label {{ color: #A83722; font-weight: 700; }}
.rc-prob-track {{ flex: 1; height: 8px; background: #E8ECE7; border-radius: 999px; overflow: hidden; }}
.rc-prob-fill-top {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, #DF5A3F 0%, #EC775C 100%); }}
.rc-prob-fill-other {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, #6EA355 0%, #8BB972 100%); }}
.rc-prob-val {{ width: 46px; text-align: right; font-size: 0.82rem; font-weight: 700; color: #2A4636; flex-shrink: 0; }}
.rc-prob-row-top .rc-prob-val {{ color: #C9462C; }}
.rc-signs-wrap {{ display: flex; flex-wrap: wrap; gap: 0.42rem; margin: 0.3rem 0 0.8rem 0; }}
.rc-sign-chip {{ background: #E8F1E3; color: #1D4B2E; border: 1px solid #D4E4CC; border-radius: 999px; padding: 0.28rem 0.72rem; font-size: 0.78rem; font-weight: 600; line-height: 1.3; }}
.rc-meta-line {{ display: flex; flex-wrap: wrap; gap: 0.35rem; margin-top: 0.32rem; }}
.rc-meta-tag {{ background: rgba(20, 66, 44, 0.09); color: #244935; font-size: 0.72rem; font-weight: 600; padding: 0.14rem 0.5rem; border-radius: 999px; }}
.rc-disclaimer {{ font-size: 0.76rem; color: #536B5D; line-height: 1.38; padding-top: 0.25rem; }}
.remedy-box {{ background: #FFFFFF; border: 1px solid #D7E5D7; border-top: 4px solid #1E7442; border-radius: 15px; padding: 1rem 1.1rem; height: 100%; box-shadow: 0 4px 14px rgba(18, 58, 36, 0.06); }}
.remedy-box h4 {{ margin: 0 0 0.4rem 0; color: #144A2C; font-size: 0.98rem; }}
.prevent-card {{ background: rgba(255, 255, 255, 0.92); border: 1px solid #D4E4D6; border-left: 5px solid #1E7A44; border-radius: 12px; padding: 0.82rem 1.05rem; margin-bottom: 0.62rem; }}
.badge-green {{ display: inline-block; background: #E3F3E7; color: #145A32; padding: 0.2rem 0.62rem; border-radius: 999px; font-size: 0.77rem; font-weight: 700; margin-right: 0.32rem; }}
.badge-red   {{ display: inline-block; background: #FDECEB; color: #B42B1E; padding: 0.2rem 0.62rem; border-radius: 999px; font-size: 0.77rem; font-weight: 700; margin-right: 0.32rem; }}
.badge-muted {{ display: inline-block; background: #EEF2EE; color: #40584A; padding: 0.2rem 0.62rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600; margin-right: 0.32rem; }}
</style>
<nav class="tomai-topbar" translate="no">
    <div class="tomai-topbar-inner">
        <a class="tb-brand" href="?page=nhan-dien" target="_self">
            {logo_img_tag}
            <span class="tb-title">TOMAI</span>
            <span class="tb-sep"></span>
            <span class="tb-sub">Nền tảng phân tích bệnh lá cà chua</span>
        </a>
        <div class="tb-nav">
            {"".join(nav_links_html)}
        </div>
    </div>
</nav>
<div class="tomai-bg-stage" aria-hidden="true">
    <div class="tomai-walk-base"></div>
    <div class="tomai-walk-layer tomai-walk-layer-1"></div>
    <div class="tomai-walk-layer tomai-walk-layer-2"></div>
    <div class="tomai-sunbeam"></div>
    <div class="tomai-bg-veil"></div>
    <div class="tomai-particles">
        <span></span><span></span><span></span><span></span><span></span>
        <span></span><span></span><span></span><span></span><span></span>
    </div>
</div>
"""
st.html("\n".join(ln.strip() for ln in css_and_chrome.splitlines() if ln.strip()))


def render_page_hero(title: str, subtitle: str):
    st.html(
        f'<div class="tomai-page-hero" translate="no">'
        f'<h1>{title}</h1>'
        f'<div class="tomai-accent-line"></div>'
        f'<p>{subtitle}</p></div>'
    )


# ==============================================================================
# MAIN 2-ZONE LAYOUT: LEFT VERTICAL CONTROL RAIL (KHUNG 2) + RIGHT WORKSPACE
# ==============================================================================
col_rail, col_main = st.columns([0.23, 0.77], gap="large")

with col_rail:
    with st.container(border=True, key="tomai_left_rail"):
        has_any_result = store["last_diagnosed"] is not None
        s1_cls = "rail-num-done" if has_any_result else "rail-num-active"
        s2_cls = "rail-num-done" if has_any_result else "rail-num-idle"
        s3_cls = "rail-num-active" if has_any_result else "rail-num-idle"
        vl_cls = "rail-vline rail-vline-active" if has_any_result else "rail-vline"

        st.html(
            f'<div class="rail-steps" translate="no">'
            f'<div class="rail-step-item"><span class="rail-step-num {s1_cls}">01</span>'
            f'<div><div class="rail-step-text">Tải ảnh</div><div class="rail-step-sub">Chọn hoặc chụp lá</div></div></div>'
            f'<div class="{vl_cls}"></div>'
            f'<div class="rail-step-item"><span class="rail-step-num {s2_cls}">02</span>'
            f'<div><div class="rail-step-text">Khoanh vùng lá</div><div class="rail-step-sub">YOLOv8n + rembg</div></div></div>'
            f'<div class="{vl_cls}"></div>'
            f'<div class="rail-step-item"><span class="rail-step-num {s3_cls}">03</span>'
            f'<div><div class="rail-step-text">Phân tích bệnh</div><div class="rail-step-sub">Dự đoán &amp; đối chứng</div></div></div>'
            f'</div>'
            f'<div class="rail-section-title" translate="no">Mô hình phân loại</div>'
        )
        if model_options:
            st.selectbox(
                "Chọn mô hình phân loại",
                model_options,
                key="cfg_model_choice",
                label_visibility="collapsed",
            )
        else:
            st.error("Chưa có file `.pt` trong `models/`.")

        st.html('<div class="rail-section-title" translate="no">Cài đặt nâng cao</div>')
        st.toggle("YOLOv8n khoanh lá", key="cfg_use_yolo", disabled=not has_yolo)
        if has_yolo and st.session_state["cfg_use_yolo"]:
            st.slider("Ngưỡng YOLO (%)", 20, 75, key="cfg_yolo_conf", step=5)
        st.toggle("Tách nền rembg", key="cfg_use_bg_removal")
        st.toggle("TTA ×4", key="cfg_use_tta")
        st.toggle("Grad-CAM++", key="cfg_use_gradcam")
        st.slider("Ngưỡng tin cậy (%)", 60, 95, key="cfg_conf_threshold", step=5)

        with st.expander("Trạng thái models/", expanded=False):
            for m_name, m_path in MODEL_SPECS.items():
                st.caption(f"{'✅' if m_name in available else '⏳'} `{m_path.name}`")
            st.caption(f"{'✅' if has_yolo else '⏳'} `yolo_leaf_wayA_best.pt`")


selected_choice = st.session_state["cfg_model_choice"]
selected_mode = None
if selected_choice:
    selected_mode = "Ensemble" if str(selected_choice).startswith("Ensemble") else str(selected_choice)
conf_threshold = int(st.session_state["cfg_conf_threshold"])
use_yolo = bool(st.session_state["cfg_use_yolo"]) and has_yolo
yolo_conf = float(st.session_state["cfg_yolo_conf"]) / 100.0
use_bg_removal = bool(st.session_state["cfg_use_bg_removal"])
use_tta = bool(st.session_state["cfg_use_tta"])
use_gradcam = bool(st.session_state["cfg_use_gradcam"])


# ==============================================================================
# RIGHT MAIN WORKSPACE PAGES
# ==============================================================================
with col_main:
    if active_page == "Nhận diện":
        render_page_hero(
            "Nhận diện bệnh lá cà chua",
            "Tải ảnh lá để phân tích, đối chiếu dấu hiệu và xem mức độ tin cậy.",
        )

        if not available or selected_mode is None:
            with st.container(border=True, key="card_full"):
                st.error("Chưa tìm thấy file trọng số CODE_2 (`resnet50_code2.pt`, `effnetb0_code2.pt`, `mobilenetv2_code2.pt`) trong thư mục `models/`.")
        else:
            col_left, col_right = st.columns([1.05, 1.0], gap="medium")

            pil_img = None
            source_name = None
            is_webcam = st.session_state["input_mode"] == "webcam"

            with col_left:
                with st.container(border=True, key="card_left"):
                    preview_slot = st.empty()
                    view_slot = st.empty()

                    uploaded = (
                        st.camera_input("Đưa 1 chiếc lá cà chua vào giữa khung hình và bấm chụp", key="cam_in")
                        if is_webcam
                        else st.file_uploader(
                            "Kéo thả ảnh vào đây hoặc chọn từ thiết bị",
                            type=["jpg", "jpeg", "png", "webp", "bmp", "jfif"],
                            key="file_in",
                        )
                    )

                    b1, b2 = st.columns(2, gap="small")
                    with b1:
                        if st.button(
                            "📤 Tải ảnh lên",
                            key="mode_btn_upload",
                            type="primary" if not is_webcam else "secondary",
                            width="stretch",
                        ):
                            st.session_state["input_mode"] = "upload"
                            st.rerun()
                    with b2:
                        if st.button(
                            "📷 Dùng webcam",
                            key="mode_btn_webcam",
                            type="primary" if is_webcam else "secondary",
                            width="stretch",
                        ):
                            st.session_state["input_mode"] = "webcam"
                            st.rerun()

                    st.html(
                        '<p style="text-align:center; font-size:0.76rem; color:#5A7163; margin:0.15rem 0 0 0;" translate="no">JPG, PNG, WEBP · tối đa 20 MB</p>'
                    )

                    if uploaded is not None:
                        st.session_state["demo_sample_path"] = None
                        raw_bytes = uploaded.getvalue()
                        source_name = "Webcam" if is_webcam else getattr(uploaded, "name", "Uploaded")
                        try:
                            pil_img = load_image_safely(raw_bytes)
                        except Exception as exc:
                            st.error(f"Không thể đọc file ảnh này ({exc}).")
                            pil_img = None
                    elif st.session_state["demo_sample_path"]:
                        dp = Path(st.session_state["demo_sample_path"])
                        if dp.exists():
                            raw_bytes = dp.read_bytes()
                            source_name = f"Mẫu: {dp.name}"
                            pil_img = load_image_safely(raw_bytes)

            result = None
            if pil_img is not None:
                with st.spinner("Đang khoanh vùng lá (YOLOv8n), tách nền & phân tích bệnh..."):
                    loaded = {}
                    if selected_mode == "Ensemble":
                        for name, p in available.items():
                            loaded[name] = get_model_cached(name, str(p), len(class_names))
                    else:
                        loaded[selected_mode] = get_model_cached(selected_mode, str(available[selected_mode]), len(class_names))
                    yolo_model = get_yolo_cached(str(YOLO_PATH)) if use_yolo else None

                    result = predict_code2(
                        pil_img=pil_img,
                        loaded_models=loaded,
                        selected_mode=selected_mode,
                        class_names=class_names,
                        yolo_model=yolo_model,
                        yolo_conf=yolo_conf,
                        use_bg_removal=use_bg_removal,
                        use_tta=use_tta,
                        use_gradcam=use_gradcam,
                        top_k=3,
                    )

                sig = (source_name, pil_img.size, selected_mode, use_yolo, yolo_conf, use_bg_removal, use_tta)
                if store["last_sig"] != sig:
                    store["last_sig"] = sig
                    store["history"].insert(0, {
                        "Thời gian": datetime.now().strftime("%H:%M:%S"),
                        "Mô hình": selected_mode,
                        "Nguồn": source_name,
                        "Kết quả": disease_info[result["top1_class"]]["vi_name"] if result["is_tomato_leaf"] else "None (Không thấy lá cà chua)",
                        "Độ tin cậy (%)": round(result["top1_confidence"] * 100, 1) if result["is_tomato_leaf"] else 0.0,
                        "Thời gian xử lý (ms)": round(result["latency_ms"], 0),
                    })

            if result is not None and pil_img is not None:
                view_options: dict[str, tuple[Image.Image, str, str]] = {}
                if result.get("yolo_boxed_image") is not None:
                    tag_txt = (
                        f"YOLOv8n · {result['yolo_count']} lá ({result['yolo_best_conf']*100:.0f}%)"
                        if result["is_tomato_leaf"]
                        else "YOLOv8n · Không thấy lá cà chua"
                    )
                    view_options["🎯 YOLO"] = (result["yolo_boxed_image"], tag_txt, "")
                if result["is_tomato_leaf"]:
                    crop_lbl = "✂️ Tách nền" if result.get("bg_removed") else "✂️ Đã cắt"
                    crop_tag = "Đã tách nền AI (rembg)" if result.get("bg_removed") else "Vùng lá đã cắt"
                    view_options[crop_lbl] = (result["cropped_image"], crop_tag, "tomai-preview-tag-green")
                    if use_gradcam and result.get("gradcam_image") is not None:
                        view_options["🔥 Grad-CAM++"] = (
                            result["gradcam_image"],
                            f"Bản đồ chú ý ({result['cam_model_name']})",
                            "",
                        )
                view_options["🖼️ Ảnh gốc"] = (pil_img, "Ảnh gốc đầu vào", "tomai-preview-tag-green")

                with view_slot.container():
                    chosen_view = st.radio(
                        "Chế độ xem ảnh",
                        list(view_options.keys()),
                        horizontal=True,
                        label_visibility="collapsed",
                        key="preview_view_mode",
                    )
                show_im, tag_text, tag_cls = view_options[chosen_view]
                im_b64 = pil_to_b64_jpeg(show_im, size=(860, 620), quality=88)
                preview_slot.html(
                    f'<div class="tomai-preview-wrap" translate="no">'
                    f'<img src="data:image/jpeg;base64,{im_b64}" alt="Ảnh phân tích"/>'
                    f'<span class="tomai-preview-tag {tag_cls}">{tag_text}</span></div>'
                )
            else:
                demo_imgs = get_sample_images("Tomato_Early_blight")
                if demo_imgs:
                    demo_b64 = file_to_b64(str(demo_imgs[0]))
                    preview_slot.html(
                        f'<div class="tomai-preview-wrap" translate="no">'
                        f'<img src="data:image/jpeg;base64,{demo_b64}" alt="Ảnh mẫu lá cà chua"/>'
                        f'<span class="tomai-preview-tag tomai-preview-tag-green">Ảnh minh họa · Tải ảnh lá bên dưới</span></div>'
                    )
                else:
                    preview_slot.info("Tải lên hoặc chụp một ảnh lá cà chua để bắt đầu phân tích.")

            with col_right:
                with st.container(border=True, key="card_right"):
                    if result is None:
                        st.html(
                            '<div class="rc-header" translate="no">'
                            '<div class="rc-header-title">📊 Kết quả phân tích</div>'
                            '<span class="rc-pill-done" style="background:#E8EFEA; color:#385B46;">⏳ Sẵn sàng</span></div>'
                            '<div class="rc-highlight" style="background:linear-gradient(135deg,#F3F8F2 0%,#ECF4EC 100%); border-color:#D2E5D3;" translate="no">'
                            '<div class="rc-vbar rc-vbar-green"></div>'
                            '<div class="rc-main-info">'
                            '<div class="rc-disease-name" style="font-size:1.1rem;">Chưa có ảnh nào được phân tích</div>'
                            '<p style="margin:0.25rem 0 0 0; font-size:0.84rem; color:#385644; line-height:1.48;">'
                            'Tải ảnh lá cà chua ở khung bên trái hoặc bấm nút dùng thử mẫu bên dưới. '
                            'Bạn có thể bật/tắt <b>YOLOv8n</b>, <b>rembg</b>, <b>TTA ×4</b> ngay ở bảng dọc bên trái.</p>'
                            '</div></div>'
                        )
                        demo_imgs = get_sample_images("Tomato_Early_blight")
                        if demo_imgs:
                            if st.button("🧪 Dùng thử nhanh ảnh mẫu Đốm lá sớm", type="primary", width="stretch"):
                                st.session_state["demo_sample_path"] = str(demo_imgs[0])
                                st.rerun()
                        st.html(
                            '<div class="rc-subhead" style="margin-top:0.85rem;" translate="no">Quy trình phân tích tự động</div>'
                            '<div class="rc-signs-wrap" translate="no">'
                            '<span class="rc-sign-chip">✓ Khoanh vùng YOLOv8n</span>'
                            '<span class="rc-sign-chip">✓ Tách nền sạch rembg</span>'
                            '<span class="rc-sign-chip">✓ Ensemble 3 mô hình CNN</span>'
                            '<span class="rc-sign-chip">✓ Bản đồ nhiệt Grad-CAM++</span>'
                            '</div>'
                            '<div class="rc-disclaimer" translate="no">ⓘ Kết quả mang tính hỗ trợ chẩn đoán sớm, nên kiểm tra trực tiếp trên cây.</div>'
                        )

                    elif not result["is_tomato_leaf"]:
                        st.html(
                            f'<div class="rc-header" translate="no">'
                            f'<div class="rc-header-title">📊 Kết quả phân tích</div>'
                            f'<span class="rc-pill-err">🚫 Không thấy lá cà chua</span></div>'
                            f'<div class="rc-highlight" translate="no">'
                            f'<div class="rc-vbar"></div><div class="rc-main-info">'
                            f'<div class="rc-disease-name" style="color:#A82A1D;">Kết quả: None</div>'
                            f'<p style="margin:0.25rem 0 0 0; font-size:0.85rem; color:#6D2920;">{result["leaf_check_reason"]}</p>'
                            f'<div class="rc-meta-line">'
                            f'<span class="rc-meta-tag">⏱️ {result["latency_ms"]:.0f} ms</span>'
                            f'<span class="rc-meta-tag">Ngưỡng YOLO: {int(yolo_conf*100)}%</span>'
                            f'</div></div></div>'
                        )
                        st.info("Đưa **1 chiếc lá cà chua** rõ nét vào trung tâm hoặc giảm **Ngưỡng YOLO** ở bảng điều khiển bên trái.")

                    else:
                        top1_key = result["top1_class"]
                        top1_conf = result["top1_confidence"] * 100.0
                        info = disease_info[top1_key]
                        store["selected_disease"] = top1_key
                        store["last_diagnosed"] = top1_key

                        is_healthy = top1_key == "Tomato_healthy"
                        is_low_conf = top1_conf < conf_threshold

                        if is_low_conf:
                            pill_html = f'<span class="rc-pill-warn">⚠️ Độ tin cậy thấp (&lt; {conf_threshold}%)</span>'
                            hl_cls, vbar_cls, pct_cls, fill_cls = "rc-highlight rc-highlight-warn", "rc-vbar rc-vbar-warn", "rc-conf-pct", "rc-conf-bar-fill"
                        elif is_healthy:
                            pill_html = '<span class="rc-pill-done">✓ Đã phân tích</span>'
                            hl_cls, vbar_cls, pct_cls, fill_cls = "rc-highlight rc-highlight-healthy", "rc-vbar rc-vbar-green", "rc-conf-pct rc-conf-pct-green", "rc-conf-bar-fill rc-conf-bar-fill-green"
                        else:
                            pill_html = '<span class="rc-pill-done">✓ Đã phân tích</span>'
                            hl_cls, vbar_cls, pct_cls, fill_cls = "rc-highlight", "rc-vbar", "rc-conf-pct", "rc-conf-bar-fill"

                        thumb_b64 = pil_to_b64_jpeg(result["cropped_image"], size=(170, 170), quality=84)
                        bg_chip = "Tách nền rembg" if result.get("bg_removed") else "Ảnh cắt YOLO" if result.get("yolo_boxed_image") else "Ảnh gốc"
                        conf_str = f"{top1_conf:.1f}".replace(".", ",")

                        st.html(
                            f'<div class="rc-header" translate="no">'
                            f'<div class="rc-header-title">📊 Kết quả phân tích</div>{pill_html}</div>'
                            f'<div class="{hl_cls}" translate="no">'
                            f'<img class="rc-thumb" src="data:image/jpeg;base64,{thumb_b64}" alt="Thumb"/>'
                            f'<div class="{vbar_cls}"></div>'
                            f'<div class="rc-main-info">'
                            f'<div class="rc-disease-name">{info["vi_name"]}</div>'
                            f'<div class="rc-sci-name">{info["scientific_name"]}</div>'
                            f'<div style="font-size:0.73rem; color:#526A5C; font-weight:600; margin-bottom:2px;">Độ tin cậy</div>'
                            f'<div class="rc-conf-row">'
                            f'<span class="{pct_cls}">{conf_str}%</span>'
                            f'<div class="rc-conf-bar-track"><div class="{fill_cls}" style="width:{min(max(top1_conf, 2.0), 100.0):.1f}%;"></div></div>'
                            f'</div>'
                            f'<div class="rc-meta-line">'
                            f'<span class="rc-meta-tag">{selected_mode}</span>'
                            f'<span class="rc-meta-tag">{bg_chip}</span>'
                            f'<span class="rc-meta-tag">⏱️ {result["latency_ms"]:.0f} ms</span>'
                            f'</div></div></div>'
                        )

                        prob_rows = []
                        for idx_p, item in enumerate(result["top_k"]):
                            k_p = item["class_key"]
                            pct_p = item["confidence"] * 100.0
                            pct_txt = f"{pct_p:.1f}".replace(".", ",")
                            row_cls = "rc-prob-row rc-prob-row-top" if idx_p == 0 else "rc-prob-row"
                            bar_cls = "rc-prob-fill-top" if idx_p == 0 else "rc-prob-fill-other"
                            dot_icon = "🎯" if idx_p == 0 else ("🌿" if k_p == "Tomato_healthy" else "🍃")
                            prob_rows.append(
                                f'<div class="{row_cls}">'
                                f'<div class="rc-prob-label" title="{disease_info[k_p]["vi_name"]}">{dot_icon} {disease_info[k_p]["vi_name"]}</div>'
                                f'<div class="rc-prob-track"><div class="{bar_cls}" style="width:{min(max(pct_p, 1.5), 100.0):.1f}%;"></div></div>'
                                f'<div class="rc-prob-val">{pct_txt}%</div></div>'
                            )

                        sign_chips = []
                        for s_item in info["signs"][:3]:
                            short_s = s_item.split(".")[0].strip()
                            if len(short_s) > 52:
                                short_s = short_s[:50].rstrip(" ,;") + "…"
                            sign_chips.append(f'<span class="rc-sign-chip">✓ {short_s}</span>')

                        st.html(
                            f'<div translate="no">'
                            f'<div class="rc-subhead">Xác suất dự đoán của các lớp</div>'
                            f'{"".join(prob_rows)}'
                            f'<div class="rc-subhead" style="margin-top:0.7rem;">🌿 Dấu hiệu quan sát</div>'
                            f'<div class="rc-signs-wrap">{"".join(sign_chips)}</div></div>'
                        )

                        if len(result["breakdown"]) > 1:
                            with st.expander("Chi tiết dự đoán từng mô hình (Ensemble)"):
                                for b in result["breakdown"]:
                                    st.write(
                                        f"- **{b['model']}** ({b['weight']*100:.0f}%): "
                                        f"**{disease_info[b['class_key']]['vi_name']}** ({b['confidence']*100:.1f}%)"
                                    )

                        fc1, fc2 = st.columns([1.2, 1.0], gap="small")
                        with fc1:
                            st.html('<div class="rc-disclaimer" translate="no">ⓘ Kết quả mang tính hỗ trợ, nên kiểm tra trực tiếp trên cây.</div>')
                        with fc2:
                            if st.button("📖 Xem hướng dẫn xử lý", key="btn_go_remedy", type="secondary", width="stretch"):
                                store["selected_disease"] = top1_key
                                navigate_to("Hướng dẫn")

            if result is not None and result["is_tomato_leaf"]:
                top1_key = result["top1_class"]
                info = disease_info[top1_key]
                ref_imgs = get_sample_images(top1_key)
                if ref_imgs:
                    with st.container(border=True, key="card_ref"):
                        st.html(
                            f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin-bottom:0.7rem;" translate="no">'
                            f'<div><div style="font-size:1.02rem; font-weight:800; color:#143D28;">🖼️ Ảnh đối chứng thực tế — {info["vi_name"]}</div>'
                            f'<div style="font-size:0.81rem; color:#4D6658;">So sánh trực tiếp ảnh lá của bạn với các mẫu thực tế cùng lớp bệnh.</div></div>'
                            f'<span class="badge-muted">{info["category"]} · Mức độ: {info["severity"]}</span></div>'
                        )
                        rcols = st.columns(len(ref_imgs), gap="medium")
                        for idx_r, (rc, rp) in enumerate(zip(rcols, ref_imgs), start=1):
                            rc.image(str(rp), width="stretch", caption=f"Mẫu #{idx_r} · {info['vi_name']}")

    elif active_page == "Tổng quan":
        render_page_hero(
            "TOMAI — Trí tuệ nhân tạo cho nông nghiệp",
            "Kết hợp YOLOv8n, tách nền thông minh và Ensemble 3 mạng CNN để phát hiện sớm 10 trạng thái lá cà chua.",
        )
        with st.container(border=True, key="card_full"):
            ov1, ov2 = st.columns([0.85, 2.5], gap="large")
            with ov1:
                if LOGO_PATH.exists():
                    st.image(str(LOGO_PATH), width="stretch")
            with ov2:
                st.markdown(f"### 🍅 Sứ mệnh của TOMAI\n\n{BRAND_MESSAGE}")
                st.markdown(
                    "- **Bước 1 — Phát hiện lá (YOLOv8n):** Tự động khoanh vùng lá cà chua, loại bỏ ảnh không phải lá.\n"
                    "- **Bước 2 — Tách nền sạch (rembg u2netp):** Xóa đất/cành nền phức tạp về phông xám đồng nhất.\n"
                    "- **Bước 3 — Phân loại bệnh (CODE_2 Ensemble):** Kết hợp **ResNet50 (45%) + EfficientNetB0 (30%) + MobileNetV2_B (25%)** cùng **TTA ×4** và **Grad-CAM++**."
                )
                if st.button("🍃 Bắt đầu nhận diện ngay", type="primary"):
                    navigate_to("Nhận diện")

    elif active_page == "Thư viện bệnh":
        render_page_hero(
            "Thư viện 10 trạng thái lá cà chua",
            "Tra cứu hình ảnh mẫu thực tế, tên khoa học và dấu hiệu nhận biết đặc trưng của từng bệnh.",
        )
        with st.container(border=True, key="card_full"):
            f_col1, f_col2 = st.columns([2, 1.2])
            with f_col1:
                search_q = st.text_input("🔎 Tìm nhanh theo tên bệnh hoặc tên khoa học:", placeholder="Ví dụ: Đốm vòng, Phytophthora, Virus...")
            with f_col2:
                cat_filter = st.selectbox("Lọc theo nhóm tác nhân:", ["Tất cả", "Nấm", "Vi khuẩn", "Virus", "Nhện hại", "Khỏe mạnh"])

            filtered_keys = []
            for k in class_names:
                info = disease_info[k]
                if cat_filter != "Tất cả" and info["category"] != cat_filter:
                    continue
                if search_q.strip():
                    q = search_q.strip().lower()
                    if q not in f"{info['vi_name']} {info['common_name']} {info['scientific_name']} {info['short_desc']}".lower():
                        continue
                filtered_keys.append(k)

            for row_start in range(0, len(filtered_keys), 2):
                row_keys = filtered_keys[row_start : row_start + 2]
                cols = st.columns(2, gap="medium")
                for col_card, k in zip(cols, row_keys):
                    info = disease_info[k]
                    samples = get_sample_images(k)
                    sev_badge = "badge-red" if info["severity"] in ("Cao", "Rất cao") else "badge-green"
                    with col_card:
                        with st.container(border=True):
                            c_img, c_txt = st.columns([1, 1.8], gap="medium")
                            with c_img:
                                if samples:
                                    st.image(str(samples[0]), width="stretch")
                            with c_txt:
                                st.html(
                                    f'<div translate="no">'
                                    f'<span class="badge-muted">{info["category"]}</span>'
                                    f'<span class="{sev_badge}">Mức độ: {info["severity"]}</span>'
                                    f'<h4 style="margin:0.3rem 0 0.1rem 0; color:#143D28;">{info["vi_name"]}</h4>'
                                    f'<p style="margin:0 0 0.25rem 0; font-size:0.82rem; color:#B42B1E;"><i>{info["scientific_name"]}</i></p>'
                                    f'<p style="margin:0; font-size:0.85rem; color:#2C4636;">{info["short_desc"]}</p></div>'
                                )
                            with st.expander("Xem thêm ảnh mẫu & dấu hiệu"):
                                if len(samples) > 1:
                                    gcols = st.columns(len(samples))
                                    for gc_i, sp in enumerate(samples):
                                        gcols[gc_i].image(str(sp), width="stretch", caption=f"Mẫu #{gc_i+1}")
                                for s_item in info["signs"]:
                                    st.markdown(f"- {s_item}")
                                if st.button(f"🛡️ Xem hướng dẫn xử lý {info['vi_name']}", key=f"lib_remedy_{k}"):
                                    store["selected_disease"] = k
                                    navigate_to("Hướng dẫn")

    elif active_page == "Hướng dẫn":
        render_page_hero(
            "Hướng dẫn khắc phục & Phòng ngừa",
            "Phác đồ xử lý cơ học, sinh học, hóa học an toàn và 5 nguyên tắc bảo vệ vườn cà chua.",
        )
        with st.container(border=True, key="card_full"):
            if store["last_diagnosed"] is not None:
                st.info(f"🔗 Tự động liên kết với kết quả vừa nhận diện: **{disease_info[store['last_diagnosed']]['vi_name']}**")

            label_options = {f"{disease_info[k]['vi_name']} — {disease_info[k]['scientific_name']}": k for k in class_names}
            option_labels = list(label_options.keys())
            default_key = store["selected_disease"]
            default_idx = class_names.index(default_key) if default_key in class_names else 0
            chosen_key = label_options[st.selectbox("Chọn trạng thái lá cần xem hướng dẫn:", option_labels, index=default_idx)]
            store["selected_disease"] = chosen_key
            cinfo = disease_info[chosen_key]
            csamples = get_sample_images(chosen_key)

            with st.container(border=True):
                hc1, hc2 = st.columns([0.85, 3.2], gap="medium")
                with hc1:
                    if csamples:
                        st.image(str(csamples[0]), width="stretch")
                with hc2:
                    sev_badge = "badge-green" if chosen_key == "Tomato_healthy" else "badge-red"
                    st.html(
                        f'<div translate="no">'
                        f'<span class="badge-muted">Nhóm: {cinfo["category"]}</span>'
                        f'<span class="{sev_badge}">Mức độ: {cinfo["severity"]}</span>'
                        f'<h3 style="margin:0.3rem 0 0.15rem 0; color:#143D28;">{cinfo["vi_name"]}</h3>'
                        f'<p style="margin:0.1rem 0;"><b>Tên thường gọi:</b> {cinfo["common_name"]}</p>'
                        f'<p style="margin:0.1rem 0; color:#B42B1E;"><b>Tên khoa học:</b> <i>{cinfo["scientific_name"]}</i></p></div>'
                    )

            st.markdown("#### 🩺 Phác đồ khắc phục chi tiết")
            rc1, rc2, rc3 = st.columns(3, gap="medium")
            with rc1:
                st.html(f'<div class="remedy-box" translate="no"><h4>✂️ 1. Xử lý cơ học &amp; Vệ sinh</h4><p style="margin:0; font-size:0.89rem;">{cinfo["treatment_mechanical"]}</p></div>')
            with rc2:
                st.html(f'<div class="remedy-box" translate="no"><h4>🌿 2. Biện pháp sinh học</h4><p style="margin:0; font-size:0.89rem;">{cinfo["treatment_biological"]}</p></div>')
            with rc3:
                st.html(f'<div class="remedy-box" translate="no"><h4>🧪 3. Thuốc đặc trị &amp; An toàn</h4><p style="margin:0; font-size:0.89rem;">{cinfo["treatment_chemical"]}</p></div>')

            st.html(
                f'<div class="prevent-card" style="margin-top:0.9rem; border-left-color:#DF5A3F;" translate="no">'
                f'<b>🎯 Lưu ý phòng ngừa đặc thù cho {cinfo["vi_name"]}:</b> {cinfo["prevention_specific"]}</div>'
            )
            st.divider()
            st.markdown("#### 🌾 5 nguyên tắc phòng ngừa tổng thể cho vườn cà chua")
            for title_p, body_p in GENERAL_PREVENTION:
                st.html(f'<div class="prevent-card" translate="no"><b style="color:#145A32;">{title_p}:</b> <span>{body_p}</span></div>')

    elif active_page == "Lịch sử":
        render_page_hero(
            "Lịch sử phân tích phiên làm việc",
            "Theo dõi toàn bộ các ảnh đã nhận diện và xuất nhanh báo cáo CSV.",
        )
        with st.container(border=True, key="card_full"):
            if not store["history"]:
                st.info("Chưa có ảnh nào được phân tích trong phiên này. Hãy sang mục **Nhận diện** để bắt đầu.")
            else:
                hist_df = pd.DataFrame(store["history"])
                st.dataframe(hist_df, width="stretch", hide_index=True)
                hc_a, hc_b = st.columns([1, 2.5])
                with hc_a:
                    st.download_button(
                        "⬇️ Tải lịch sử (CSV)",
                        data=hist_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name="tomai_code2_history.csv",
                        mime="text/csv",
                        type="primary",
                        width="stretch",
                    )
                with hc_b:
                    if st.button("🗑️ Xóa lịch sử phiên này"):
                        store["history"] = []
                        store["last_sig"] = None
                        st.rerun()

    elif active_page == "So sánh mô hình":
        render_page_hero(
            "So sánh 3 mô hình CODE_2",
            "Đánh giá độ chính xác Validation, độ gọn nhẹ và trọng số phối hợp trong chế độ Ensemble.",
        )
        with st.container(border=True, key="card_full"):
            st.dataframe(pd.DataFrame(BENCHMARK_CODE2), width="stretch", hide_index=True)
            st.markdown(
                "- **ResNet50 (90,47% Val Acc):** Giữ vai trò trụ cột (`45%` trọng số Ensemble) và vẽ bản đồ nhiệt **Grad-CAM++**.\n"
                "- **EfficientNetB0 (87,80% Val Acc):** Cân bằng tốt giữa tốc độ và độ chính xác (`30%` trọng số).\n"
                "- **MobileNetV2_B (86,04% Val Acc):** Nhẹ nhất (`8,7 MB`), dùng tiền xử lý cân bằng sáng + Letterbox (`25%` trọng số)."
            )
