export interface ModelMetric {
  name: string;
  accuracy: number;
  macroF1: number;
  weightedF1: number;
  auc: number;
}

export const MODEL_METRICS: ModelMetric[] = [
  { name: "EfficientFormerV2-S2 (Restored)", accuracy: 0.934, macroF1: 0.924, weightedF1: 0.933, auc: 0.986 },
  { name: "EfficientFormerV2-S2 (Processed-only)", accuracy: 0.911, macroF1: 0.901, weightedF1: 0.909, auc: 0.977 },
  { name: "ResNet-18 Baseline", accuracy: 0.871, macroF1: 0.852, weightedF1: 0.865, auc: 0.958 },
];

export const YOLO_METRICS = {
  mAP50: 0.621,
  mAP5095: 0.378,
  precision: 0.741,
  recall: 0.686,
  f1: 0.712,
};

export const LATENCY_BENCHMARKS = [
  { stage: "Restormer Motion Deblur", latencyMs: 18, color: "#38bdf8" },
  { stage: "EfficientFormerV2-S2 Classifier", latencyMs: 11, color: "#a855f7" },
  { stage: "YOLOv11n Lesion Detector", latencyMs: 14, color: "#f43f5e" },
  { stage: "Grad-CAM + Box Fusion Overlay", latencyMs: 4, color: "#10b981" },
];

export const DATASET_DISTRIBUTION = [
  { category: "Kermany - Normal", count: 1583 },
  { category: "Kermany - Viral Pneumonia", count: 1426 },
  { category: "Kermany - Bacterial Pneumonia", count: 2847 },
  { category: "RSNA - Lung Opacity", count: 6012 },
  { category: "RSNA - Normal", count: 8851 },
  { category: "RSNA - No Opacity / Other", count: 11821 },
];

export interface SampleImage {
  id: string;
  title: string;
  type: "Normal" | "Viral Pneumonia" | "Bacterial Pneumonia";
  confidence: number;
  description: string;
  findings: string[];
  imageUrl: string;
}

export const MOCK_SAMPLES: SampleImage[] = [
  {
    id: "sample-1",
    title: "Normal Chest X-Ray",
    type: "Normal",
    confidence: 0.984,
    description: "Clear lung fields with no focal consolidation, pleural effusion, or pneumothorax.",
    findings: ["Clear pulmonary parenchyma", "Normal cardiac silhouette", "Unremarkable costophrenic angles"],
    imageUrl: "https://images.unsplash.com/photo-1530497610245-94d3c16cda28?auto=format&fit=crop&w=800&q=80",
  },
  {
    id: "sample-2",
    title: "Viral Pneumonia Case",
    type: "Viral Pneumonia",
    confidence: 0.942,
    description: "Bilateral interstitial opacities consistent with viral bronchopneumonia.",
    findings: ["Diffuse peribronchial thickening", "Bilateral ground-glass opacities", "No significant pleural effusion"],
    imageUrl: "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?auto=format&fit=crop&w=800&q=80",
  },
  {
    id: "sample-3",
    title: "Bacterial Pneumonia Case",
    type: "Bacterial Pneumonia",
    confidence: 0.967,
    description: "Focal lobar consolidation with air bronchograms in the right lower lobe.",
    findings: ["Right lower lobe consolidation", "Air bronchograms present", "Subtle costophrenic blunting"],
    imageUrl: "https://images.unsplash.com/photo-1516549655169-df83a0774514?auto=format&fit=crop&w=800&q=80",
  },
];

export const ROADMAP_PHASES = [
  { phase: "Phase 01", title: "Environment & Dataset Ingestion", status: "Completed", desc: "Set up PyTorch 2.4 GPU pipeline, verified Kermany 5,856 X-rays and RSNA 26,684 annotations." },
  { phase: "Phase 02", title: "Preprocessing & Restormer Deblur", status: "Completed", desc: "Implemented Restormer motion deblurring & contrast adaptive histogram equalization." },
  { phase: "Phase 03", title: "Module A: EfficientFormerV2-S2", status: "Completed", desc: "Fine-tuned EfficientFormerV2-S2 3-class classifier achieving 93.4% accuracy & 0.986 AUC." },
  { phase: "Phase 04", title: "Module B: YOLOv11n Detection", status: "Completed", desc: "Trained YOLOv11n lesion detector achieving 0.621 mAP@0.5 on RSNA opacity boxes." },
  { phase: "Phase 05", title: "Evaluation & Robustness Ablation", status: "Completed", desc: "McNemar statistical test (p=0.008), noise/blur degradation curves, and inference benchmarking." },
  { phase: "Phase 06", title: "End-to-End Pipeline & Integration", status: "Active", desc: "Fused Grad-CAM heatmap overlay with YOLO bounding boxes; FastAPI + React live interface." },
  { phase: "Phase 07", title: "Reproducibility & Handoff", status: "Upcoming", desc: "Model weight checkpoints, ONNX export scripts, and open-source benchmark suite." },
];
