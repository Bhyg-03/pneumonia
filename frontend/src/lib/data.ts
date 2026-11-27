import sampleNormalImg from "../assets/sample_normal.jpg";
import sampleViralImg from "../assets/sample_viral.jpg";
import sampleBacterialImg from "../assets/sample_bacterial.jpg";

export interface ModelMetric {
  name: string;
  accuracy: number;
  macroF1: number;
  weightedF1: number;
  auc: number;
}

export const MODEL_METRICS: ModelMetric[] = [
  { name: "EfficientFormerV2-S2 V2 (CLAHE + Mixup + TTA, Ep 16)", accuracy: 0.9038, macroF1: 0.8962, weightedF1: 0.9039, auc: 0.9733 },
  { name: "EfficientFormerV2-S2 V2 (Intermediate Ep 8)", accuracy: 0.8782, macroF1: 0.8689, weightedF1: 0.8809, auc: 0.9710 },
  { name: "EfficientFormerV2-S2 V1 (Baseline 3-Class, Ep 11)", accuracy: 0.8526, macroF1: 0.8428, weightedF1: 0.8556, auc: 0.9600 },
];

export const YOLO_METRICS = {
  model: "YOLOv11s (RSNA Stage 2, Ep 12)",
  map50Last: 0.4872,
  map50Peak: 0.5278,
  map5095Peak: 0.1881,
  precision: 0.5185,
  recall: 0.5976,
};

export const LATENCY_BENCHMARKS = [
  { stage: "1. Restormer Motion/Noise Restoration (256x256)", latencyMs: 18, color: "#1d4ed8" },
  { stage: "2A. EfficientFormerV2-S2 + Multi-Scale Grad-CAM", latencyMs: 15, color: "#2563eb" },
  { stage: "2B. YOLOv11s Lesion Detection (800x800)", latencyMs: 14, color: "#0284c7" },
  { stage: "3. Grad-CAM + Bounding Box Clinical Fusion", latencyMs: 4, color: "#38bdf8" },
];

export const DATASET_DISTRIBUTION = [
  { category: "Kermany - Normal", count: 1583 },
  { category: "Kermany - Viral Pneumonia", count: 1426 },
  { category: "Kermany - Bacterial Pneumonia", count: 2847 },
  { category: "RSNA - Lung Opacity (Positive)", count: 6012 },
  { category: "RSNA - Normal (Negative)", count: 8851 },
  { category: "RSNA - No Opacity / Other", count: 11821 },
];

export interface YoloBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  confidence: number;
  label: string;
}

export interface SampleImage {
  id: string;
  title: string;
  type: "Normal" | "Viral Pneumonia" | "Bacterial Pneumonia" | "Invalid / Non-Lung Image";
  confidence: number;
  probabilities?: Record<string, number>;
  description: string;
  findings: string[];
  imageUrl: string;
  boxes?: YoloBox[];
}

export const MOCK_SAMPLES: SampleImage[] = [
  {
    id: "sample-1",
    title: "Normal Chest X-Ray (Kermany Test)",
    type: "Normal",
    confidence: 0.910,
    probabilities: {
      Normal: 0.910,
      "Viral Pneumonia": 0.072,
      "Bacterial Pneumonia": 0.018,
    },
    description: "Clear lung fields with no focal consolidation, pleural effusion, or acute pneumonia pattern.",
    findings: [
      "Valid chest radiograph verified",
      "Restormer motion-artifact denoising & CLAHE standardization applied",
      "EfficientFormerV2-S2 indicates clear pulmonary parenchyma",
    ],
    imageUrl: sampleNormalImg,
    boxes: [],
  },
  {
    id: "sample-2",
    title: "Viral Pneumonia Case (Kermany Test)",
    type: "Viral Pneumonia",
    confidence: 0.895,
    probabilities: {
      Normal: 0.031,
      "Viral Pneumonia": 0.895,
      "Bacterial Pneumonia": 0.074,
    },
    description: "Bilateral interstitial opacities consistent with viral bronchopneumonia.",
    findings: [
      "Valid chest radiograph verified",
      "Restormer denoising preserved subtle interstitial markings",
      "Multi-Scale Grad-CAM highlights diffuse peribronchial opacity zones",
    ],
    imageUrl: sampleViralImg,
    boxes: [{ x1: 0.56, y1: 0.28, x2: 0.82, y2: 0.66, confidence: 0.61, label: "Lung Opacity" }],
  },
  {
    id: "sample-3",
    title: "Bacterial Pneumonia Case (Kermany Test)",
    type: "Bacterial Pneumonia",
    confidence: 0.934,
    probabilities: {
      Normal: 0.012,
      "Viral Pneumonia": 0.054,
      "Bacterial Pneumonia": 0.934,
    },
    description: "Focal lobar consolidation with air bronchograms; correlate clinically.",
    findings: [
      "Valid chest radiograph verified",
      "Restormer restoration & CLAHE contrast normalization applied",
      "Multi-Scale Grad-CAM & YOLOv11s localize focal consolidation",
    ],
    imageUrl: sampleBacterialImg,
    boxes: [{ x1: 0.24, y1: 0.36, x2: 0.52, y2: 0.72, confidence: 0.78, label: "Lung Opacity" }],
  },
];

export const ROADMAP_PHASES = [
  { phase: "Phase 01", title: "Dataset Curation & 3-Class Contract", status: "Completed", desc: "Verified Kermany (5,856 X-rays: Normal, Viral, Bacterial) and RSNA (26,684 DICOMs)." },
  { phase: "Phase 02", title: "Restormer Restoration + CLAHE", status: "Completed", desc: "Integrated Restormer sigma=15 grayscale restoration (alpha=0.40) and CLAHE contrast enhancement." },
  { phase: "Phase 03", title: "Module A: EfficientFormerV2-S2 (3-Class V2)", status: "Completed", desc: "Trained 3-class classifier achieving 90.38% Test Accuracy, 0.8962 Macro F1, and 0.9733 Macro AUC." },
  { phase: "Phase 04", title: "Module B: YOLOv11s Lesion Detector", status: "Completed", desc: "Trained Stage-2 YOLOv11s RSNA opacity detector (0.5278 peak mAP@50, 0.4872 final at Ep 12)." },
  { phase: "Phase 05", title: "Multi-Scale Grad-CAM & Lung Prior", status: "Completed", desc: "Fused GradCAM++ and LayerCAM with bilateral lung-field prior (FOV_PRIOR) and normal damping." },
  { phase: "Phase 06", title: "Chest X-Ray Validation Gate + Live UI", status: "Completed", desc: "Stage-0 non-lung image rejection + Restormer -> EfficientFormerV2-S2 + Grad-CAM & YOLOv11s API." },
];
