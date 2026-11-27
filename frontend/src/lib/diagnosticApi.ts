import { YoloBox } from "./data";

export interface DiagnosticResponse {
  valid: boolean;
  validation_message: string;
  prediction: "Normal" | "Viral Pneumonia" | "Bacterial Pneumonia" | "Invalid / Non-Lung Image";
  raw_label: string;
  confidence: number;
  probabilities: Record<string, number>;
  yolo_boxes: YoloBox[];
  findings: string[];
  impression: string;
  restormer_applied: boolean;
  device: string;
  latency_ms: {
    validation?: number;
    restormer: number;
    classifier_gradcam: number;
    yolo: number;
    total: number;
  };
  images: {
    restored: string;
    gradcam: string;
    fused: string;
  };
}

export interface DiagnosticResult extends DiagnosticResponse {
  fileName: string;
  originalUrl: string;
  sourceBlob: Blob;
  scannedAt: string;
  yoloThresholdUsed: number;
}

export function getApiBase(): string {
  const configured = import.meta.env.VITE_API_URL;
  if (configured && configured.trim().length > 0) {
    return configured.trim().replace(/\/+$/, "");
  }
  if (typeof window !== "undefined" && (window.location.port === "8000" || window.location.port === "")) {
    return "";
  }
  return "http://localhost:8000";
}

export async function checkBackendHealth(): Promise<{ online: boolean; label: string }> {
  try {
    const res = await fetch(`${getApiBase()}/api/health`);
    if (!res.ok) {
      return { online: false, label: `Backend returned ${res.status}` };
    }
    const data = await res.json();
    if (data?.status === "healthy") {
      return {
        online: true,
        label: `Live PyTorch Backend (${String(data.device || "CPU").toUpperCase()})`,
      };
    }
    return { online: false, label: `Backend: ${data?.status ?? "Unknown"}` };
  } catch {
    return { online: false, label: "Backend Offline (Start backend/main.py)" };
  }
}

export async function runDiagnosticPrediction(params: {
  blob: Blob;
  fileName: string;
  originalUrl: string;
  useRestormer: boolean;
  yoloConf: number;
}): Promise<DiagnosticResult> {
  const { blob, fileName, originalUrl, useRestormer, yoloConf } = params;
  const formData = new FormData();
  formData.append("file", blob, fileName);
  formData.append("use_restormer", String(useRestormer));
  formData.append("yolo_conf", String(yoloConf));

  const res = await fetch(`${getApiBase()}/api/predict`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`API ${res.status}: ${detail}`);
  }

  const data: DiagnosticResponse = await res.json();
  return {
    ...data,
    fileName,
    originalUrl,
    sourceBlob: blob,
    scannedAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
    yoloThresholdUsed: yoloConf,
  };
}
