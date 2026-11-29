from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps, ImageStat
from torchvision import models, transforms

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

STD_RESIZE = transforms.Resize((IMG_SIZE, IMG_SIZE))
TENSOR_NORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])



_REMBG_OK = False
_REMBG_SESS = None
try:
    from rembg import new_session, remove as rembg_remove
    _REMBG_OK = True
except Exception:
    rembg_remove = None  # type: ignore[assignment]
    new_session = None  # type: ignore[assignment]


def remove_bg_u2netp(
    pil_img: Image.Image,
    bg_color: tuple[int, int, int] = (128, 128, 128),
    pad_ratio: float = 0.10,
) -> tuple[Image.Image, bool]:
    """Tách sạch nền thừa (đất/cành trong khung YOLO) về phông xám (128,128,128) khớp PlantVillage; tự bảo toàn nếu u2netp cắt hụt lá."""
    global _REMBG_SESS
    rgb = pil_img.convert("RGB")
    if not (_REMBG_OK and rembg_remove is not None and new_session is not None):
        return rgb, False
    try:
        if _REMBG_SESS is None:
            _REMBG_SESS = new_session("u2netp")
        rgba = rembg_remove(rgb, session=_REMBG_SESS).convert("RGBA")
        arr = np.asarray(rgba, dtype=np.uint8)
        fg_rgb, alpha = arr[:, :, :3], arr[:, :, 3]
        mask = alpha > 40
        cov = float(mask.mean())
        # Bảo vệ: nếu u2netp cắt hụt còn dưới 15% diện tích ảnh -> giữ nguyên ảnh đã cắt
        if cov < 0.15:
            return rgb, False
        alpha_f = (alpha.astype(np.float32) / 255.0)[..., None]
        bg = np.full_like(fg_rgb, bg_color, dtype=np.uint8)
        comp = np.uint8(fg_rgb * alpha_f + bg * (1.0 - alpha_f))

        ys, xs = np.where(mask)
        crop = comp[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        h, w = crop.shape[:2]
        side = max(int(max(h, w) * (1.0 + 2.0 * pad_ratio)), 16)
        sq = np.full((side, side, 3), bg_color, dtype=np.uint8)
        y0, x0 = (side - h) // 2, (side - w) // 2
        sq[y0:y0 + h, x0:x0 + w] = crop
        return Image.fromarray(sq), True
    except Exception:
        return rgb, False


def load_disease_info(info_path: Path | str) -> tuple[list[str], dict[str, dict[str, str]]]:
    data = json.loads(Path(info_path).read_text(encoding="utf-8"))
    return list(data.keys()), data


def load_image_safely(raw_bytes: bytes) -> Image.Image:
    if not raw_bytes:
        raise ValueError("File ảnh trống hoặc không đọc được dữ liệu.")
    img = Image.open(io.BytesIO(raw_bytes))
    img = ImageOps.exif_transpose(img)
    if max(img.size) > 1024:
        img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
        bg.alpha_composite(rgba)
        return bg.convert("RGB")
    return img.convert("RGB")


def letterbox_224(pil_img: Image.Image, fill_color: tuple[int, int, int] = (114, 114, 114)) -> Image.Image:
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    scale = IMG_SIZE / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (IMG_SIZE, IMG_SIZE), fill_color)
    canvas.paste(resized, ((IMG_SIZE - nw) // 2, (IMG_SIZE - nh) // 2))
    return canvas


def normalize_brightness_pil(pil_img: Image.Image) -> Image.Image:
    rgb = pil_img.convert("RGB")
    mean_l = float(ImageStat.Stat(rgb.convert("L")).mean[0])
    if mean_l < 1.0:
        return rgb
    gain = float(np.clip(120.0 / mean_l, 0.75, 1.35))
    arr = np.clip(np.asarray(rgb, dtype=np.float32) * gain, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def build_tta_views(pil_img: Image.Image) -> list[Image.Image]:
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    cw, ch = max(int(w * 0.88), 16), max(int(h * 0.88), 16)
    left, top = (w - cw) // 2, (h - ch) // 2
    return [
        rgb,
        rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        rgb.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
        rgb.crop((left, top, left + cw, top + ch)),
    ]


def preprocess_for_model(pil_img: Image.Image, model_name: str, use_tta: bool = False) -> tuple[torch.Tensor, Image.Image]:
    views = build_tta_views(pil_img) if use_tta else [pil_img.convert("RGB")]
    tensors = []
    base_vis = None
    for idx, v in enumerate(views):
        if model_name == "MobileNetV2_B":
            im = letterbox_224(normalize_brightness_pil(v))
        else:
            im = STD_RESIZE(v)
        if idx == 0:
            base_vis = im
        tensors.append(TENSOR_NORM(im))
    assert base_vis is not None
    return torch.stack(tensors, dim=0), base_vis


def _extract_state_dict(ckpt: Any) -> dict[str, Any]:
    if isinstance(ckpt, dict):
        for key in ("model_state", "state_dict", "model_state_dict"):
            if key in ckpt:
                return ckpt[key]
        return ckpt
    return ckpt


def build_code2_model(model_name: str, num_classes: int = 10) -> nn.Module:
    if model_name == "ResNet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if model_name == "EfficientNetB0":
        m = models.efficientnet_b0(weights=None)
        in_feats = m.classifier[1].in_features
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_feats, num_classes))
        return m
    if model_name == "MobileNetV2_B":
        m = models.mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(f"Không hỗ trợ mô hình: {model_name}")


def get_target_layer(model_name: str, model: nn.Module) -> nn.Module:
    if model_name == "ResNet50":
        return model.layer4[-1]
    return model.features[-1]


def load_code2_model(model_name: str, ckpt_path: Path | str, num_classes: int = 10) -> tuple[nn.Module, torch.device]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_code2_model(model_name, num_classes=num_classes)
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(_extract_state_dict(ckpt))
    model.to(dev).eval()
    return model, dev


def load_yolo_detector(ckpt_path: Path | str):
    from ultralytics import YOLO

    return YOLO(str(ckpt_path))


def detect_and_crop_with_yolo(
    pil_img: Image.Image, yolo_model: Any, conf: float = 0.30, margin_ratio: float = 0.06
) -> tuple[Image.Image | None, Image.Image, int, float]:
    rgb = pil_img.convert("RGB")
    res = yolo_model.predict(rgb, conf=conf, imgsz=640, verbose=False)[0]
    boxed_rgb = Image.fromarray(res.plot()[:, :, ::-1])

    boxes = res.boxes
    if boxes is None or len(boxes) == 0:
        return None, boxed_rgb, 0, 0.0

    confs = boxes.conf.cpu().numpy()
    best_i = int(np.argmax(confs))
    best_conf = float(confs[best_i])
    x1, y1, x2, y2 = boxes.xyxy[best_i].cpu().numpy().tolist()

    W, H = rgb.size
    bw, bh = x2 - x1, y2 - y1
    mx, my = bw * margin_ratio, bh * margin_ratio
    cx1 = max(0, int(x1 - mx))
    cy1 = max(0, int(y1 - my))
    cx2 = min(W, int(x2 + mx))
    cy2 = min(H, int(y2 + my))
    return rgb.crop((cx1, cy1, cx2, cy2)), boxed_rgb, int(len(boxes)), best_conf


def compute_gradcam_plusplus(
    model: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    base_img: Image.Image,
    class_idx: int,
    device: torch.device,
) -> Image.Image:
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_m, _i, out):
        activations.append(out.detach())

    def bwd_hook(_m, _gi, go):
        gradients.append(go[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.zero_grad(set_to_none=True)
    logits = model(input_tensor.unsqueeze(0).to(device))
    logits[0, class_idx].backward()

    h1.remove()
    h2.remove()

    act = activations[0][0]
    grad = gradients[0][0]
    grad_2 = grad.pow(2)
    grad_3 = grad.pow(3)
    sum_act = act.sum(dim=(1, 2), keepdim=True)
    denom = 2.0 * grad_2 + sum_act * grad_3
    alpha = torch.where(denom != 0.0, grad_2 / (denom + 1e-7), torch.zeros_like(grad))
    weights = (alpha * torch.relu(grad)).sum(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * act).sum(dim=0)).cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    cam_pil = Image.fromarray(np.uint8(cam * 255)).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    cam_norm = np.asarray(cam_pil, dtype=np.float32) / 255.0
    heatmap_rgb = np.uint8(matplotlib.colormaps["jet"](cam_norm)[:, :, :3] * 255)
    base_np = np.asarray(base_img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
    return Image.fromarray(np.uint8(0.62 * base_np + 0.38 * heatmap_rgb))


def predict_code2(
    pil_img: Image.Image,
    loaded_models: dict[str, tuple[nn.Module, torch.device]],
    selected_mode: str,
    class_names: list[str],
    yolo_model: Any = None,
    yolo_conf: float = 0.30,
    use_bg_removal: bool = True,
    use_tta: bool = True,
    use_gradcam: bool = True,
    top_k: int = 3,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    orig_rgb = pil_img.convert("RGB")
    target_img = orig_rgb
    yolo_boxed_img = None
    yolo_count = 0
    yolo_best_conf = 0.0

    # Stage 1 (nếu bật YOLOv8n): phát hiện & cắt lá cà chua, không thấy lá -> báo None
    if yolo_model is not None:
        cropped, yolo_boxed_img, yolo_count, yolo_best_conf = detect_and_crop_with_yolo(
            orig_rgb, yolo_model, conf=yolo_conf
        )
        if cropped is None:
            return {
                "is_tomato_leaf": False,
                "leaf_check_reason": f"YOLOv8n không phát hiện lá cà chua nào trong khung hình (ngưỡng {int(yolo_conf*100)}%).",
                "top1_class": None,
                "top1_confidence": 0.0,
                "top_k": [],
                "cropped_image": orig_rgb,
                "yolo_boxed_image": yolo_boxed_img,
                "yolo_count": 0,
                "yolo_best_conf": 0.0,
                "gradcam_image": None,
                "cam_model_name": None,
                "breakdown": [],
                "bg_removed": False,
                "models_disagree": False,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }
        target_img = cropped

    bg_removed_applied = False
    if use_bg_removal:
        target_img, bg_removed_applied = remove_bg_u2netp(target_img)

    weights_map = {"ResNet50": 0.45, "EfficientNetB0": 0.30, "MobileNetV2_B": 0.25}

    if selected_mode == "Ensemble":
        active_names = list(loaded_models.keys())
        total_w = sum(weights_map.get(n, 1.0) for n in active_names)
        probs_acc = np.zeros(len(class_names), dtype=np.float64)
        breakdown = []
        cam_model_name = "ResNet50" if "ResNet50" in loaded_models else active_names[0]
        cam_tensor = None
        cam_base_img = None
        top_set = set()

        for m_name in active_names:
            model, dev = loaded_models[m_name]
            batch_tensor, vis_img = preprocess_for_model(target_img, m_name, use_tta=use_tta)
            with torch.inference_mode():
                probs_m = torch.softmax(model(batch_tensor.to(dev)), dim=1).mean(dim=0).cpu().numpy()
            w = weights_map.get(m_name, 1.0) / total_w
            probs_acc += w * probs_m
            cls_m = class_names[int(probs_m.argmax())]
            top_set.add(cls_m)
            breakdown.append({
                "model": m_name,
                "weight": w,
                "class_key": cls_m,
                "confidence": float(probs_m.max()),
            })
            if m_name == cam_model_name:
                cam_tensor = batch_tensor[0]
                cam_base_img = vis_img
        probs = probs_acc
        models_disagree = len(top_set) > 1
    else:
        model, dev = loaded_models[selected_mode]
        batch_tensor, vis_img = preprocess_for_model(target_img, selected_mode, use_tta=use_tta)
        with torch.inference_mode():
            probs = torch.softmax(model(batch_tensor.to(dev)), dim=1).mean(dim=0).cpu().numpy()
        cam_model_name = selected_mode
        cam_tensor = batch_tensor[0]
        cam_base_img = vis_img
        models_disagree = False
        breakdown = [{
            "model": selected_mode,
            "weight": 1.0,
            "class_key": class_names[int(probs.argmax())],
            "confidence": float(probs.max()),
        }]

    top_indices = np.argsort(-probs)[:top_k].tolist()
    top_predictions = [{"class_key": class_names[i], "confidence": float(probs[i])} for i in top_indices]

    gradcam_img = None
    if use_gradcam and cam_tensor is not None and cam_base_img is not None:
        cm_model, cm_dev = loaded_models[cam_model_name]
        gradcam_img = compute_gradcam_plusplus(
            model=cm_model,
            target_layer=get_target_layer(cam_model_name, cm_model),
            input_tensor=cam_tensor,
            base_img=cam_base_img,
            class_idx=top_indices[0],
            device=cm_dev,
        )

    return {
        "is_tomato_leaf": True,
        "leaf_check_reason": "Hợp lệ",
        "top1_class": top_predictions[0]["class_key"],
        "top1_confidence": top_predictions[0]["confidence"],
        "top_k": top_predictions,
        "cropped_image": target_img,
        "yolo_boxed_image": yolo_boxed_img,
        "yolo_count": yolo_count,
        "yolo_best_conf": yolo_best_conf,
        "gradcam_image": gradcam_img,
        "cam_model_name": cam_model_name,
        "breakdown": breakdown,
        "bg_removed": bg_removed_applied,
        "models_disagree": models_disagree,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
    }
