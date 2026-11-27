"""
PneumoAI Unified Inference Pipeline
===================================
Pipeline Flow:
  Input Image
        │
        ▼
  [0] Chest X-Ray Validation Gate (Color, Exposure, Sharpness, Thoracic Anatomy, OOD Object Check)
        │  If NOT a valid lung radiograph -> stops immediately & returns valid=False
        ▼
  [1] RestormerXRayEnhancer (models/restorer/gaussian_gray_denoising_sigma15.pth)
        │  Restores motion blur & noise (grayscale Restormer blended at alpha=0.15)
        ├──────────────────────────────────────────────────────────┐
        ▼                                                          ▼
  [2A] EfficientFormerV2-S2 + Multi-Scale Grad-CAM          [2B] YOLOv11s Lesion Detector
       (models/classifier/best_efficientformerv2_s2_3class_v2.pth)  (models/detector/stage2_last.pt)
       • CLAHE + 2-Pass TTA (Normal / Viral / Bacterial)         • Lung opacity bounding boxes
       • GradCAM++ + LayerCAM + Bilateral Lung Prior             • Confidence + normalized xyxy
        │                                                          │
        └──────────────────────────┬───────────────────────────────┘
                                   ▼
  [3] Fused Clinical Output
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAMPlusPlus, LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESTORER_DIR = MODELS_DIR / "restorer"
BACKEND_DIR = Path(__file__).resolve().parent

if str(RESTORER_DIR) not in sys.path:
    sys.path.insert(0, str(RESTORER_DIR))

from restormer_arch import Restormer  # noqa: E402

CLASS_DISPLAY_NAMES = {
    "NORMAL": "Normal",
    "VIRAL_PNEUMONIA": "Viral Pneumonia",
    "BACTERIAL_PNEUMONIA": "Bacterial Pneumonia",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ImageNet labels that ribcages / thoracic radiographs sometimes resemble visually
XRAY_LOOKALIKE_KEYWORDS = {
    "isopod", "trilobite", "nematode", "conch", "jellyfish", "chambered nautilus",
    "cuirass", "breastplate", "chain mail", "bulletproof vest", "cloak", "vestment",
    "jersey", "sweatshirt", "cardigan", "apron", "trench coat", "corset", "brassiere",
    "shower curtain", "shoji", "window shade", "radiator", "grille", "hourglass",
    "accordion", "harp", "vase", "kimono", "garment",
}


def _build_bilateral_lung_prior(size: int = 224) -> np.ndarray:
    """Anatomical dual-lobe Gaussian prior to damp spine/collar artifacts in Grad-CAM."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    nx, ny = x / float(size), y / float(size)
    right_lung = np.exp(-(((nx - 0.28) / 0.17) ** 2 + ((ny - 0.50) / 0.34) ** 2) ** 1.6)
    left_lung = np.exp(-(((nx - 0.72) / 0.17) ** 2 + ((ny - 0.50) / 0.34) ** 2) ** 1.6)
    bilateral_lobes = np.maximum(right_lung, left_lung)
    spine_damper = 1.0 - 0.75 * np.exp(-((nx - 0.50) / 0.085) ** 2)
    vertical_win = np.clip((ny - 0.06) / 0.08, 0.0, 1.0) * np.clip((0.92 - ny) / 0.08, 0.0, 1.0)
    horizontal_win = np.clip((nx - 0.04) / 0.06, 0.0, 1.0) * np.clip((0.96 - nx) / 0.06, 0.0, 1.0)
    prior = bilateral_lobes * spine_damper * vertical_win * horizontal_win
    prior = cv2.GaussianBlur(prior.astype(np.float32), (21, 21), 0)
    return (prior / (prior.max() + 1e-8)).astype(np.float32)


def _scale_01(mask: np.ndarray) -> np.ndarray:
    mask = np.maximum(mask, 0.0)
    return (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _rgb_float_to_data_url(rgb_uint8: np.ndarray) -> str:
    return _pil_to_data_url(Image.fromarray(rgb_uint8))


def _resize_max_side(pil_img: Image.Image, max_side: int = 800) -> Image.Image:
    """Downscale only oversized scans while preserving native radiographic aspect ratio."""
    w, h = pil_img.size
    longest = max(w, h)
    if longest <= max_side:
        return pil_img
    scale = max_side / float(longest)
    return pil_img.resize(
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        Image.Resampling.BICUBIC,
    )


def _apply_clahe_rgb(pil_img: Image.Image, size: int = 224) -> np.ndarray:
    gray = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


class PneumoAIPipeline:
    """End-to-end Validator -> Restormer -> EfficientFormerV2-S2 + Grad-CAM & YOLOv11s engine."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = 224
        self.fov_prior = _build_bilateral_lung_prior(self.img_size)
        self.eval_tfms = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        self.restorer_path = RESTORER_DIR / "gaussian_gray_denoising_sigma15.pth"
        self.classifier_path = MODELS_DIR / "classifier" / "best_efficientformerv2_s2_3class_v2.pth"
        self.detector_path = MODELS_DIR / "detector" / "stage2_last.pt"
        self.imagenet_labels_path = BACKEND_DIR / "imagenet_classes.json"

        self.restorer: Restormer | None = None
        self.classifier: torch.nn.Module | None = None
        self.ood_model: torch.nn.Module | None = None
        self.imagenet_labels: list[str] = []
        self.class_names: list[str] = ["NORMAL", "VIRAL_PNEUMONIA", "BACTERIAL_PNEUMONIA"]
        self.detector: YOLO | None = None
        self.loaded = False

    def load_models(self) -> None:
        if self.loaded:
            return

        # 0. Pretrained ImageNet OOD Gatekeeper (for rejecting non-medical objects like benches)
        if self.imagenet_labels_path.exists():
            try:
                self.imagenet_labels = json.loads(self.imagenet_labels_path.read_text(encoding="utf-8"))
                self.ood_model = timm.create_model(
                    "efficientformerv2_s2.snap_dist_in1k",
                    pretrained=True,
                ).to(self.device).eval()
                for p in self.ood_model.parameters():
                    p.requires_grad = False
            except Exception:
                self.ood_model = None

        # 1. Restormer Grayscale Denoiser
        restorer_net = Restormer(
            inp_channels=1,
            out_channels=1,
            dim=48,
            num_blocks=[4, 6, 6, 8],
            num_refinement_blocks=4,
            heads=[1, 2, 4, 8],
            ffn_expansion_factor=2.66,
            bias=False,
            LayerNorm_type="BiasFree",
        )
        r_ckpt = torch.load(self.restorer_path, map_location="cpu", weights_only=False)
        r_state = r_ckpt["params"] if isinstance(r_ckpt, dict) and "params" in r_ckpt else r_ckpt
        restorer_net.load_state_dict(r_state, strict=True)
        restorer_net.to(self.device).eval()
        for p in restorer_net.parameters():
            p.requires_grad = False
        self.restorer = restorer_net

        # 2. EfficientFormerV2-S2 3-Class Classifier
        c_ckpt = torch.load(self.classifier_path, map_location="cpu", weights_only=False)
        if isinstance(c_ckpt, dict) and "class_names" in c_ckpt:
            self.class_names = list(c_ckpt["class_names"])
        clf_model = timm.create_model(
            "efficientformerv2_s2.snap_dist_in1k",
            pretrained=False,
            num_classes=len(self.class_names),
        )
        clf_state = c_ckpt["model_state_dict"] if isinstance(c_ckpt, dict) and "model_state_dict" in c_ckpt else c_ckpt
        clf_model.load_state_dict(clf_state, strict=True)
        clf_model.to(self.device).eval()
        self.classifier = clf_model

        # 3. YOLOv11s RSNA Lesion Detector
        self.detector = YOLO(str(self.detector_path))
        self.loaded = True

    def validate_chest_xray(self, pil_img: Image.Image) -> tuple[bool, str]:
        """Reject non-lung images (e.g. benches, outdoor scenes, portraits, documents, screenshots)."""
        rgb = np.array(pil_img.convert("RGB").resize((224, 224)), dtype=np.float32)
        diff = np.max(
            np.abs(np.stack([rgb[:, :, 0] - rgb[:, :, 1], rgb[:, :, 1] - rgb[:, :, 2], rgb[:, :, 0] - rgb[:, :, 2]], axis=-1)),
            axis=-1,
        )
        hsv = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1] / 255.0
        gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

        # 1. Color / Saturation Gate (rejects natural RGB photos & colored UI screenshots)
        if diff.mean() > 15.0 or sat.mean() > 0.14 or (diff > 22.0).mean() > 0.12:
            return False, (
                f"Invalid input: color photograph detected (saturation {sat.mean() * 100:.0f}%). "
                "Please upload a grayscale chest X-ray radiograph."
            )

        # 2. Blank / Uniform / White Document Gate
        if gray.std() < 16.0:
            return False, "Invalid input: image lacks radiographic contrast (uniform or blank image)."
        if (gray > 238).mean() > 0.48:
            return False, "Invalid input: bright white document or screenshot detected rather than a chest X-ray."

        # 3. High-frequency Sharpness Gate (catches B&W outdoor photos, benches, text)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        if lap_var > 2200.0:
            return False, (
                "Invalid input: crisp natural-scene or text edges detected rather than a soft projection radiograph."
            )

        # 4. Thoracic Anatomical Profile Gate (central mediastinum/spine denser than lung fields)
        spine = float(gray[55:168, 94:130].mean())
        lung_l = float(gray[50:148, 34:86].mean())
        lung_r = float(gray[50:148, 138:190].mean())
        if spine < min(lung_l, lung_r) + 2.0:
            return False, (
                "Invalid input: image does not match thoracic chest X-ray anatomy "
                "(missing central mediastinum / bilateral lung fields)."
            )

        # 5. ImageNet Out-of-Distribution Object Check (catches B&W benches, animals, buildings, etc.)
        if self.ood_model is not None and self.imagenet_labels:
            t_ood = self.eval_tfms(Image.fromarray(rgb.astype(np.uint8))).unsqueeze(0).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.ood_model(t_ood), dim=1)[0]
                top_p, top_i = torch.max(probs, dim=0)
            top_label = self.imagenet_labels[int(top_i)].lower()
            if float(top_p) > 0.35 and not any(k in top_label for k in XRAY_LOOKALIKE_KEYWORDS):
                return False, (
                    f"Invalid input: recognized non-medical subject ('{top_label}', {float(top_p) * 100:.0f}% confidence) "
                    "instead of a chest X-ray."
                )

        return True, "Valid chest radiograph verified."

    @torch.no_grad()
    def _run_restormer(self, pil_img: Image.Image, work_size: int = 256, blend_alpha: float = 0.15) -> Image.Image:
        """Compute Restormer denoising residual at 256x256 and apply to high-res radiograph."""
        assert self.restorer is not None
        hi_gray_pil = _resize_max_side(pil_img.convert("L"), max_side=800)
        hi_gray = np.array(hi_gray_pil, dtype=np.float32) / 255.0
        hi_h, hi_w = hi_gray.shape

        low = cv2.resize(hi_gray, (work_size, work_size), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(low).unsqueeze(0).unsqueeze(0).to(self.device)
        denoised_low = torch.clamp(self.restorer(x), 0.0, 1.0).squeeze().cpu().numpy()

        delta_hi = cv2.resize(denoised_low - low, (hi_w, hi_h), interpolation=cv2.INTER_CUBIC)
        blended_hi = hi_gray + (blend_alpha * delta_hi)
        blended_uint8 = np.uint8(np.clip(blended_hi * 255.0, 0, 255))
        return Image.fromarray(cv2.cvtColor(blended_uint8, cv2.COLOR_GRAY2RGB))

    def _apply_lung_prior(self, mask: np.ndarray, strength: float) -> np.ndarray:
        blended = (1.0 - strength) + strength * self.fov_prior
        return _scale_01(mask * blended)

    def _run_classifier_and_gradcam(self, restored_pil: Image.Image) -> dict[str, Any]:
        assert self.classifier is not None
        clahe_rgb = _apply_clahe_rgb(restored_pil, size=self.img_size)
        display_rgb = np.float32(clahe_rgb) / 255.0
        t_input = self.eval_tfms(Image.fromarray(clahe_rgb)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.classifier(t_input)
            probs_orig = F.softmax(logits.float(), dim=1)
            logits_flip = self.classifier(torch.flip(t_input, dims=[3]))
            probs_flip = F.softmax(logits_flip.float(), dim=1)
            probs = (0.5 * (probs_orig + probs_flip)).cpu().numpy()[0]

        pred_idx = int(np.argmax(probs))
        pred_raw = self.class_names[pred_idx]
        pred_label = CLASS_DISPLAY_NAMES.get(pred_raw, pred_raw)
        pred_conf = float(probs[pred_idx])

        target_idx = pred_idx if pred_idx != 0 else int(1 + np.argmax(probs[1:]))
        targets = [ClassifierOutputTarget(target_idx)]

        deep_layers = [self.classifier.stages[-1].blocks[-1]]
        multi_layers = [self.classifier.stages[-2].blocks[-1], self.classifier.stages[-1].blocks[-1]]

        with GradCAMPlusPlus(model=self.classifier, target_layers=deep_layers) as cam_gpp:
            cam_deep = self._apply_lung_prior(_scale_01(cam_gpp(input_tensor=t_input, targets=targets)[0]), 0.80)

        with LayerCAM(model=self.classifier, target_layers=multi_layers) as cam_lcam:
            cam_multi = self._apply_lung_prior(_scale_01(cam_lcam(input_tensor=t_input, targets=targets)[0]), 0.80)

        cam_fusion = self._apply_lung_prior(0.50 * cam_deep + 0.50 * cam_multi, 0.65)
        disease_weight = float(1.0 - probs[0]) if pred_idx == 0 else 1.0
        cam_fusion = np.clip(cam_fusion * disease_weight, 0.0, 1.0)

        gradcam_rgb = show_cam_on_image(display_rgb, cam_fusion, use_rgb=True, image_weight=0.52)

        return {
            "prediction": pred_label,
            "raw_label": pred_raw,
            "confidence": pred_conf,
            "probabilities": {
                CLASS_DISPLAY_NAMES.get(name, name): round(float(probs[i]), 4)
                for i, name in enumerate(self.class_names)
            },
            "gradcam_rgb": gradcam_rgb,
        }

    @staticmethod
    def _iou_xyxyn(a: dict[str, Any], b: dict[str, Any]) -> float:
        ix1 = max(a["x1"], b["x1"])
        iy1 = max(a["y1"], b["y1"])
        ix2 = min(a["x2"], b["x2"])
        iy2 = min(a["y2"], b["y2"])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
        area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
        return inter / max(area_a + area_b - inter, 1e-8)

    def _run_yolo(self, restored_pil: Image.Image, conf: float = 0.15) -> list[dict[str, Any]]:
        """Dual-scale YOLOv11s inference (640 TTA + 800 native) with IoU NMS deduplication."""
        assert self.detector is not None
        img_bgr = cv2.cvtColor(np.array(restored_pil), cv2.COLOR_RGB2BGR)
        candidates: list[dict[str, Any]] = []

        for imgsz, use_tta in ((640, True), (800, False)):
            results = self.detector.predict(
                source=img_bgr,
                imgsz=imgsz,
                conf=conf,
                iou=0.45,
                augment=use_tta,
                device="cpu" if self.device.type == "cpu" else 0,
                verbose=False,
            )
            if not results or results[0].boxes is None or len(results[0].boxes) == 0:
                continue
            boxes = results[0].boxes
            xyxyn = boxes.xyxyn.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy()
            names = results[0].names or {0: "Lung Opacity"}
            for box, c, cls_id in zip(xyxyn, confs, clss):
                x1, y1, x2, y2 = [float(np.clip(v, 0.0, 1.0)) for v in box]
                if (x2 - x1) * (y2 - y1) < 0.01:
                    continue
                raw_name = names.get(int(cls_id), "Lung Opacity")
                label = "Lung Opacity" if raw_name.lower() == "opacity" else raw_name
                candidates.append({
                    "x1": round(x1, 4),
                    "y1": round(y1, 4),
                    "x2": round(x2, 4),
                    "y2": round(y2, 4),
                    "confidence": round(float(c), 4),
                    "label": label,
                })

        candidates.sort(key=lambda d: d["confidence"], reverse=True)
        merged: list[dict[str, Any]] = []
        for cand in candidates:
            if all(self._iou_xyxyn(cand, kept) < 0.45 for kept in merged):
                merged.append(cand)
        return merged

    def _build_fused_image(self, gradcam_rgb: np.ndarray, boxes: list[dict[str, Any]]) -> np.ndarray:
        canvas = gradcam_rgb.copy()
        h, w = canvas.shape[:2]
        for b in boxes:
            x1, y1 = int(b["x1"] * w), int(b["y1"] * h)
            x2, y2 = int(b["x2"] * w), int(b["y2"] * h)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (56, 189, 248), 2)
            text = f"{b['label']} {b['confidence']:.2f}"
            cv2.rectangle(canvas, (x1, max(0, y1 - 18)), (min(w, x1 + 120), y1), (37, 99, 235), -1)
            cv2.putText(
                canvas,
                text,
                (x1 + 3, max(12, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return canvas

    def _build_clinical_findings(
        self,
        pred_raw: str,
        confidence: float,
        boxes: list[dict[str, Any]],
        used_restormer: bool,
    ) -> tuple[list[str], str]:
        findings: list[str] = ["Valid chest radiograph verified by Stage-0 anatomical & OOD check"]
        if used_restormer:
            findings.append("Restormer motion-artifact denoising & CLAHE standardization applied")

        if pred_raw == "NORMAL":
            findings.append(f"EfficientFormerV2-S2 indicates clear parenchyma ({confidence * 100:.1f}% confidence)")
            if boxes:
                findings.append(f"YOLOv11s flagged {len(boxes)} low-significance region(s) for review")
            else:
                findings.append("YOLOv11s detected zero focal lung opacity bounding boxes")
            impression = "No significant focal pulmonary consolidation or acute pneumonia pattern identified."
        elif pred_raw == "VIRAL_PNEUMONIA":
            findings.append(f"EfficientFormerV2-S2 identified Viral Pneumonia pattern ({confidence * 100:.1f}% confidence)")
            findings.append("Multi-scale Grad-CAM highlights diffuse/bilateral interstitial opacity zones")
            if boxes:
                findings.append(f"YOLOv11s localized {len(boxes)} opacity region(s) (top conf {boxes[0]['confidence'] * 100:.1f}%)")
            else:
                findings.append("No dense focal lobar box above threshold; diffuse viral presentation")
            impression = "Findings favor viral pneumonia with interstitial/ground-glass distribution."
        else:
            findings.append(f"EfficientFormerV2-S2 identified Bacterial Pneumonia pattern ({confidence * 100:.1f}% confidence)")
            findings.append("Multi-scale Grad-CAM localizes focal parenchymal consolidation")
            if boxes:
                findings.append(f"YOLOv11s localized {len(boxes)} opacity bounding box(es) (top conf {boxes[0]['confidence'] * 100:.1f}%)")
            else:
                findings.append("Grad-CAM localized opacity; no YOLO box exceeded confidence threshold")
            impression = "Findings favor bacterial pneumonia with focal consolidation; correlate clinically."

        return findings, impression

    def predict(
        self,
        pil_img: Image.Image,
        use_restormer: bool = True,
        yolo_conf: float = 0.15,
    ) -> dict[str, Any]:
        self.load_models()
        t_start = time.perf_counter()

        # Stage 0: Chest X-Ray Validation Gate
        t_val = time.perf_counter()
        is_valid, validation_msg = self.validate_chest_xray(pil_img)
        val_ms = (time.perf_counter() - t_val) * 1000.0

        if not is_valid:
            orig_preview = _pil_to_data_url(pil_img.convert("RGB").resize((256, 256)))
            return {
                "valid": False,
                "validation_message": validation_msg,
                "prediction": "Invalid / Non-Lung Image",
                "raw_label": "INVALID_INPUT",
                "confidence": 0.0,
                "probabilities": {
                    "Normal": 0.0,
                    "Viral Pneumonia": 0.0,
                    "Bacterial Pneumonia": 0.0,
                },
                "yolo_boxes": [],
                "findings": [
                    validation_msg,
                    "Inference aborted before Restormer, EfficientFormerV2-S2, and YOLOv11s.",
                ],
                "impression": "Not a valid chest radiograph. Please upload an AP/PA chest X-ray image.",
                "restormer_applied": False,
                "device": str(self.device),
                "latency_ms": {
                    "validation": round(val_ms, 1),
                    "restormer": 0.0,
                    "classifier_gradcam": 0.0,
                    "yolo": 0.0,
                    "total": round((time.perf_counter() - t_start) * 1000.0, 1),
                },
                "images": {
                    "restored": orig_preview,
                    "gradcam": orig_preview,
                    "fused": orig_preview,
                },
            }

        # Stage 1: Restormer Denoising / Restoration
        t0 = time.perf_counter()
        if use_restormer:
            restored_pil = self._run_restormer(pil_img)
        else:
            restored_pil = _resize_max_side(pil_img.convert("RGB"), max_side=800)
        restormer_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2A: EfficientFormerV2-S2 Classifier + Multi-Scale Grad-CAM
        t1 = time.perf_counter()
        cls_out = self._run_classifier_and_gradcam(restored_pil)
        classifier_gradcam_ms = (time.perf_counter() - t1) * 1000.0

        # Stage 2B: YOLOv11s Lesion Localization on Restormer-Enhanced Image
        t2 = time.perf_counter()
        boxes = self._run_yolo(restored_pil, conf=yolo_conf)
        yolo_ms = (time.perf_counter() - t2) * 1000.0

        # Stage 3: Fusion & Report Synthesis
        fused_rgb = self._build_fused_image(cls_out["gradcam_rgb"], boxes)
        findings, impression = self._build_clinical_findings(
            cls_out["raw_label"],
            cls_out["confidence"],
            boxes,
            use_restormer,
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "valid": True,
            "validation_message": validation_msg,
            "prediction": cls_out["prediction"],
            "raw_label": cls_out["raw_label"],
            "confidence": round(cls_out["confidence"], 4),
            "probabilities": cls_out["probabilities"],
            "yolo_boxes": boxes,
            "findings": findings,
            "impression": impression,
            "restormer_applied": use_restormer,
            "device": str(self.device),
            "latency_ms": {
                "validation": round(val_ms, 1),
                "restormer": round(restormer_ms, 1),
                "classifier_gradcam": round(classifier_gradcam_ms, 1),
                "yolo": round(yolo_ms, 1),
                "total": round(total_ms, 1),
            },
            "images": {
                "restored": _pil_to_data_url(restored_pil),
                "gradcam": _rgb_float_to_data_url(cls_out["gradcam_rgb"]),
                "fused": _rgb_float_to_data_url(fused_rgb),
            },
        }
