import { useState } from "react";
import {
  Activity,
  ArrowLeft,
  CheckCircle2,
  FileText,
  Layers,
  Loader2,
  Maximize2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import { DiagnosticResult } from "../lib/diagnosticApi";

interface DiagnosisResultsProps {
  result: DiagnosticResult;
  useRestormer: boolean;
  setUseRestormer: (val: boolean) => void;
  yoloConf: number;
  setYoloConf: (val: number) => void;
  isRerunning: boolean;
  onUploadNew: () => void;
  onRerunCurrent: () => void;
}

type ModalLayer = "restored" | "gradcam" | "yolo" | "fused" | "original";

const CLASS_META: Array<{ key: string; title: string; subtitle: string }> = [
  {
    key: "Normal",
    title: "Normal",
    subtitle: "Clear bilateral lung fields without active infiltrate",
  },
  {
    key: "Viral Pneumonia",
    title: "Viral Pneumonia",
    subtitle: "Diffuse interstitial or peribronchial ground-glass pattern",
  },
  {
    key: "Bacterial Pneumonia",
    title: "Bacterial Pneumonia",
    subtitle: "Focal alveolar / lobar parenchymal consolidation",
  },
];

export default function DiagnosisResults({
  result,
  useRestormer,
  setUseRestormer,
  yoloConf,
  setYoloConf,
  isRerunning,
  onUploadNew,
  onRerunCurrent,
}: DiagnosisResultsProps) {
  const [zoomLayer, setZoomLayer] = useState<ModalLayer | null>(null);

  const probs = result.probabilities ?? {};
  const boxes = result.yolo_boxes ?? [];

  const getModalImageSrc = (layer: ModalLayer) => {
    if (layer === "gradcam") return result.images.gradcam;
    if (layer === "fused") return result.images.fused;
    if (layer === "original") return result.originalUrl;
    return result.images.restored;
  };

  const modalTitleMap: Record<ModalLayer, string> = {
    restored: result.restormer_applied ? "Stage 1 · Restormer Denoised Output" : "Stage 1 · Standardized Input",
    gradcam: "Stage 2A · Multi-Scale Grad-CAM Heatmap",
    yolo: `Stage 2B · YOLOv11s Lesion Localization (${boxes.length} ${boxes.length === 1 ? "Box" : "Boxes"})`,
    fused: "Stage 3 · Fused Grad-CAM + YOLOv11s Composite",
    original: `Uploaded Radiograph (${result.fileName})`,
  };

  return (
    <section className="py-8 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-6">
      {/* Top Results Action & Verdict Strip */}
      <div className="clinical-card-blue rounded-3xl p-5 sm:p-6 flex flex-col lg:flex-row items-start lg:items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3.5">
          <button
            type="button"
            onClick={onUploadNew}
            className="px-4 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-sm font-semibold shadow-sm shadow-blue-600/20 flex items-center space-x-2 cursor-pointer transition-all"
          >
            <ArrowLeft className="w-4 h-4" />
            <Upload className="w-4 h-4" />
            <span>Upload Another Radiography</span>
          </button>

          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center space-x-1.5 px-2.5 py-0.5 rounded-full bg-blue-100 text-blue-800 text-[11px] font-mono font-semibold border border-blue-200">
                <ShieldCheck className="w-3.5 h-3.5 text-blue-600" />
                <span>VALID CHEST X-RAY</span>
              </span>
              <span className="text-xs font-mono text-slate-500">
                {result.fileName} · {result.scannedAt}
              </span>
            </div>
            <h1 className="text-xl sm:text-2xl font-extrabold text-slate-900 font-display mt-1">
              Diagnostic Results Report
            </h1>
          </div>
        </div>

        {/* Verdict & Quick Re-run Controls */}
        <div className="flex flex-wrap items-center gap-3 w-full lg:w-auto justify-between lg:justify-end">
          <div className="flex flex-wrap items-center gap-3 bg-white px-3.5 py-2 rounded-2xl border border-blue-200/80 text-xs">
            <label className="flex items-center space-x-1.5 cursor-pointer font-medium text-slate-700">
              <input
                type="checkbox"
                checked={useRestormer}
                onChange={(e) => setUseRestormer(e.target.checked)}
                className="accent-blue-600"
              />
              <span>Restormer</span>
            </label>
            <span className="text-slate-300">|</span>
            <div className="flex items-center space-x-2">
              <span className="text-slate-600">YOLO Thr:</span>
              <input
                type="range"
                min={0.05}
                max={0.60}
                step={0.05}
                value={yoloConf}
                onChange={(e) => setYoloConf(parseFloat(e.target.value))}
                className="w-20 accent-blue-600"
              />
              <span className="font-mono font-bold text-blue-700">{yoloConf.toFixed(2)}</span>
            </div>
            <button
              type="button"
              disabled={isRerunning}
              onClick={onRerunCurrent}
              className="px-3 py-1.5 rounded-lg bg-blue-50 hover:bg-blue-100 text-blue-700 font-semibold border border-blue-200 flex items-center space-x-1 cursor-pointer disabled:opacity-50"
            >
              {isRerunning ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <RefreshCw className="w-3.5 h-3.5" />
              )}
              <span>Re-run</span>
            </button>
          </div>

          <div className="px-4 py-2 rounded-2xl bg-blue-600 text-white shadow-md shadow-blue-600/20 text-right">
            <div className="text-[10px] font-mono uppercase tracking-wider text-blue-100">
              Primary Assessment
            </div>
            <div className="text-sm sm:text-base font-bold leading-tight">
              {result.prediction} · {(result.confidence * 100).toFixed(1)}%
            </div>
          </div>
        </div>
      </div>

      {/* SECTION 1 (TOP): 3 Model Image Outputs — Restormer, Grad-CAM, YOLOv11s */}
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h2 className="text-sm font-bold font-mono uppercase tracking-wider text-slate-600 flex items-center space-x-2">
            <Layers className="w-4 h-4 text-blue-600" />
            <span>Model Visual Outputs (Restormer · Grad-CAM · YOLOv11s)</span>
          </h2>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setZoomLayer("fused")}
              className="text-xs font-semibold text-blue-700 bg-blue-50 hover:bg-blue-100 border border-blue-200 px-3 py-1.5 rounded-lg cursor-pointer transition-colors"
            >
              Inspect Fused Grad-CAM + YOLO
            </button>
            <span className="text-xs font-mono text-slate-500">
              Total runtime: <strong className="text-blue-700">{result.latency_ms.total} ms</strong>
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Output Card 1: Restormer */}
          <div className="clinical-card rounded-2xl p-4 flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between mb-3">
                <div>
                  <span className="text-[11px] font-mono font-bold uppercase text-blue-700 bg-blue-50 px-2 py-0.5 rounded border border-blue-100">
                    Stage 1 · Restormer
                  </span>
                  <h3 className="text-base font-bold text-slate-900 mt-1">
                    {result.restormer_applied ? "Restormer Denoised X-Ray" : "Standardized Input X-Ray"}
                  </h3>
                </div>
                <span className="text-[11px] font-mono text-slate-500 bg-slate-100 px-2 py-1 rounded-lg">
                  {result.latency_ms.restormer} ms
                </span>
              </div>

              <div
                onClick={() => setZoomLayer("restored")}
                className="group relative aspect-square rounded-xl overflow-hidden bg-slate-950 border border-slate-200 cursor-pointer flex items-center justify-center"
              >
                <img
                  src={result.images.restored}
                  alt="Restormer Denoised Output"
                  className="w-full h-full object-contain group-hover:scale-[1.02] transition-transform"
                />
                <span className="absolute bottom-2.5 right-2.5 px-2 py-1 rounded-lg bg-slate-900/80 text-white text-[10px] font-mono flex items-center space-x-1 opacity-85 group-hover:opacity-100">
                  <Maximize2 className="w-3 h-3" />
                  <span>Zoom</span>
                </span>
              </div>
            </div>

            <p className="mt-3 text-xs text-slate-600 leading-relaxed">
              {result.restormer_applied
                ? "Motion blur and quantum X-ray noise suppressed by Restormer (sigma=15, alpha=0.15) before feeding both downstream models."
                : "Restormer denoising disabled; raw grayscale scan routed cleanly to classifier and detector."}
            </p>
          </div>

          {/* Output Card 2: Grad-CAM */}
          <div className="clinical-card rounded-2xl p-4 flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between mb-3">
                <div>
                  <span className="text-[11px] font-mono font-bold uppercase text-blue-700 bg-blue-50 px-2 py-0.5 rounded border border-blue-100">
                    Stage 2A · Grad-CAM
                  </span>
                  <h3 className="text-base font-bold text-slate-900 mt-1">
                    Multi-Scale Grad-CAM Heatmap
                  </h3>
                </div>
                <span className="text-[11px] font-mono text-slate-500 bg-slate-100 px-2 py-1 rounded-lg">
                  {result.latency_ms.classifier_gradcam} ms
                </span>
              </div>

              <div
                onClick={() => setZoomLayer("gradcam")}
                className="group relative aspect-square rounded-xl overflow-hidden bg-slate-950 border border-slate-200 cursor-pointer flex items-center justify-center"
              >
                <img
                  src={result.images.gradcam}
                  alt="Grad-CAM Attention Map Output"
                  className="w-full h-full object-contain group-hover:scale-[1.02] transition-transform"
                />
                <span className="absolute bottom-2.5 right-2.5 px-2 py-1 rounded-lg bg-slate-900/80 text-white text-[10px] font-mono flex items-center space-x-1 opacity-85 group-hover:opacity-100">
                  <Maximize2 className="w-3 h-3" />
                  <span>Zoom</span>
                </span>
              </div>
            </div>

            <p className="mt-3 text-xs text-slate-600 leading-relaxed">
              Bilateral lung-prior GradCAM++ and LayerCAM saliency map generated from EfficientFormerV2-S2 showing regions driving diagnosis.
            </p>
          </div>

          {/* Output Card 3: YOLOv11s Bounding Boxes */}
          <div className="clinical-card rounded-2xl p-4 flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between mb-3">
                <div>
                  <span className="text-[11px] font-mono font-bold uppercase text-sky-700 bg-sky-50 px-2 py-0.5 rounded border border-sky-200">
                    Stage 2B · YOLOv11s
                  </span>
                  <h3 className="text-base font-bold text-slate-900 mt-1">
                    YOLOv11s Detection ({boxes.length} {boxes.length === 1 ? "Box" : "Boxes"})
                  </h3>
                </div>
                <span className="text-[11px] font-mono text-slate-500 bg-slate-100 px-2 py-1 rounded-lg">
                  {result.latency_ms.yolo} ms
                </span>
              </div>

              <div
                onClick={() => setZoomLayer("yolo")}
                className="group relative aspect-square rounded-xl overflow-hidden bg-slate-950 border border-slate-200 cursor-pointer flex items-center justify-center"
              >
                <div className="relative inline-flex max-w-full max-h-full items-center justify-center">
                  <img
                    src={result.images.restored}
                    alt="YOLOv11s Opacity Localization Output"
                    className="max-w-full max-h-full w-auto h-auto block group-hover:scale-[1.02] transition-transform"
                  />

                  {boxes.map((box, idx) => (
                    <div
                      key={idx}
                      style={{
                        left: `${box.x1 * 100}%`,
                        top: `${box.y1 * 100}%`,
                        width: `${(box.x2 - box.x1) * 100}%`,
                        height: `${(box.y2 - box.y1) * 100}%`,
                      }}
                      className="absolute border-2 border-sky-400 bg-sky-400/15 rounded-sm pointer-events-none flex items-start justify-start p-1"
                    >
                      <span className="bg-blue-600 text-white text-[10px] font-mono px-1.5 py-0.5 font-bold rounded shadow-xs whitespace-nowrap">
                        {box.label}: {(box.confidence * 100).toFixed(0)}%
                      </span>
                    </div>
                  ))}
                </div>

                {boxes.length === 0 && (
                  <div className="absolute bottom-2.5 left-2.5 px-2.5 py-1 rounded-lg bg-slate-900/80 text-sky-200 text-[10px] font-mono border border-sky-500/30">
                    0 focal boxes &ge; {result.yoloThresholdUsed.toFixed(2)}
                  </div>
                )}

                <span className="absolute bottom-2.5 right-2.5 px-2 py-1 rounded-lg bg-slate-900/80 text-white text-[10px] font-mono flex items-center space-x-1 opacity-85 group-hover:opacity-100">
                  <Maximize2 className="w-3 h-3" />
                  <span>Zoom</span>
                </span>
              </div>
            </div>

            <p className="mt-3 text-xs text-slate-600 leading-relaxed">
              {boxes.length > 0
                ? `Localized ${boxes.length} pulmonary opacity region(s); highest confidence ${(boxes[0].confidence * 100).toFixed(1)}%.`
                : `No focal opacity bounding box exceeded threshold (${result.yoloThresholdUsed.toFixed(2)}). Lower threshold to inspect softer findings.`}
            </p>
          </div>
        </div>
      </div>

      {/* SECTION 2 (DOWN): Pneumonia Classification Percentages & Clinical Report */}
      <div className="clinical-card-blue rounded-3xl p-6 sm:p-8 space-y-6">
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4 border-b border-blue-100 pb-5">
          <div>
            <div className="inline-flex items-center space-x-2 text-xs font-mono font-bold uppercase text-blue-700 mb-1">
              <Activity className="w-4 h-4 text-blue-600" />
              <span>EfficientFormerV2-S2 · Pneumonia Probability Breakdown</span>
            </div>
            <h2 className="text-2xl font-extrabold text-slate-900 font-display">
              Primary Diagnosis: <span className="text-blue-600">{result.prediction}</span>{" "}
              <span className="font-mono text-lg text-slate-700">
                ({(result.confidence * 100).toFixed(1)}%)
              </span>
            </h2>
            <p className="text-sm text-slate-600 mt-1">{result.impression}</p>
          </div>

          <div className="px-4 py-2.5 rounded-2xl bg-white border border-blue-200 text-xs font-mono text-slate-700 shrink-0">
            Device: <strong className="text-blue-700">{result.device.toUpperCase()}</strong> · TTA: <strong className="text-blue-700">2-Pass</strong>
          </div>
        </div>

        {/* Prominent 3-Class Percentage Cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {CLASS_META.map((cls) => {
            const prob = probs[cls.key] ?? 0;
            const pct = Math.min(100, Math.max(0, prob * 100));
            const isWinner = result.prediction === cls.key;

            return (
              <div
                key={cls.key}
                className={`rounded-2xl p-5 border transition-all ${
                  isWinner
                    ? "bg-white border-blue-500 ring-2 ring-blue-500/15 shadow-md shadow-blue-900/5"
                    : "bg-white/80 border-slate-200"
                }`}
              >
                <div className="flex items-center justify-between mb-2">
                  <span className="text-sm font-bold text-slate-900">{cls.title}</span>
                  {isWinner && (
                    <span className="px-2 py-0.5 rounded-md bg-blue-600 text-white text-[10px] font-mono font-bold uppercase inline-flex items-center space-x-1">
                      <Sparkles className="w-3 h-3" />
                      <span>Primary</span>
                    </span>
                  )}
                </div>

                <div
                  className={`text-3xl sm:text-4xl font-extrabold font-mono tabular my-2 ${
                    isWinner ? "text-blue-600" : "text-slate-700"
                  }`}
                >
                  {pct.toFixed(1)}%
                </div>

                <div className="w-full h-3 rounded-full bg-slate-100 overflow-hidden mb-3">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${
                      isWinner ? "bg-gradient-to-r from-blue-600 to-sky-500" : "bg-blue-300"
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>

                <p className="text-xs text-slate-500 leading-snug">{cls.subtitle}</p>
              </div>
            );
          })}
        </div>

        {/* Clinical Findings & Box Details */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 pt-2">
          <div className="bg-white rounded-2xl border border-slate-200 p-5">
            <div className="flex items-center space-x-2 text-xs font-mono font-bold uppercase text-slate-500 mb-3">
              <FileText className="w-4 h-4 text-blue-600" />
              <span>Automated Key Findings</span>
            </div>
            <div className="space-y-2.5">
              {result.findings.map((finding, idx) => (
                <div
                  key={idx}
                  className="flex items-start space-x-2.5 text-xs sm:text-sm text-slate-700 bg-slate-50 px-3.5 py-2.5 rounded-xl border border-slate-200/70"
                >
                  <CheckCircle2 className="w-4 h-4 text-blue-600 shrink-0 mt-0.5" />
                  <span>{finding}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="bg-white rounded-2xl border border-slate-200 p-5">
            <div className="flex items-center space-x-2 text-xs font-mono font-bold uppercase text-slate-500 mb-3">
              <Layers className="w-4 h-4 text-sky-600" />
              <span>YOLOv11s Opacity Localization Table</span>
            </div>
            {boxes.length > 0 ? (
              <div className="space-y-2">
                {boxes.map((b, idx) => (
                  <div
                    key={idx}
                    className="flex items-center justify-between text-xs px-3.5 py-2.5 rounded-xl bg-sky-50/60 border border-sky-200"
                  >
                    <div className="font-semibold text-slate-800">
                      Region #{idx + 1} · {b.label}
                    </div>
                    <div className="font-mono text-slate-600">
                      [{b.x1.toFixed(2)}, {b.y1.toFixed(2)}, {b.x2.toFixed(2)}, {b.y2.toFixed(2)}]
                    </div>
                    <span className="font-mono font-bold text-blue-700 bg-white px-2 py-0.5 rounded border border-blue-200">
                      {(b.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="p-5 rounded-xl bg-slate-50 border border-slate-200 text-xs sm:text-sm text-slate-600 leading-relaxed">
                Zero focal lung opacity boxes exceeded the current confidence threshold (<strong>{result.yoloThresholdUsed.toFixed(2)}</strong>). You can lower the YOLO threshold above and click <strong>Re-run</strong> to inspect weaker candidates.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Zoom Modal for Detailed Radiograph Inspection */}
      {zoomLayer && (
        <div
          className="fixed inset-0 z-[70] bg-slate-950/80 backdrop-blur-xs flex items-center justify-center p-4"
          onClick={() => setZoomLayer(null)}
        >
          <div
            className="bg-white rounded-3xl max-w-3xl w-full p-5 sm:p-6 shadow-2xl space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base sm:text-lg font-bold text-slate-900">
                {modalTitleMap[zoomLayer]}
              </h3>
              <button
                type="button"
                onClick={() => setZoomLayer(null)}
                className="p-2 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex flex-wrap gap-2">
              {(["restored", "gradcam", "yolo", "fused", "original"] as ModalLayer[]).map((layer) => (
                <button
                  key={layer}
                  type="button"
                  onClick={() => setZoomLayer(layer)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold cursor-pointer transition-colors ${
                    zoomLayer === layer
                      ? "bg-blue-600 text-white"
                      : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                  }`}
                >
                  {layer === "restored"
                    ? "Restormer"
                    : layer === "gradcam"
                      ? "Grad-CAM"
                      : layer === "yolo"
                        ? "YOLOv11s"
                        : layer === "fused"
                          ? "Fused"
                          : "Raw Upload"}
                </button>
              ))}
            </div>

            <div className="relative aspect-square max-h-[65vh] mx-auto rounded-2xl overflow-hidden bg-slate-950 border border-slate-200 flex items-center justify-center">
              <div className="relative inline-flex max-w-full max-h-full items-center justify-center">
                <img
                  src={getModalImageSrc(zoomLayer)}
                  alt={modalTitleMap[zoomLayer]}
                  className="max-w-full max-h-[65vh] w-auto h-auto block"
                />
                {zoomLayer === "yolo" &&
                  boxes.map((box, idx) => (
                    <div
                      key={idx}
                      style={{
                        left: `${box.x1 * 100}%`,
                        top: `${box.y1 * 100}%`,
                        width: `${(box.x2 - box.x1) * 100}%`,
                        height: `${(box.y2 - box.y1) * 100}%`,
                      }}
                      className="absolute border-2 border-sky-400 bg-sky-400/15 rounded-sm pointer-events-none flex items-start justify-start p-1"
                    >
                      <span className="bg-blue-600 text-white text-xs font-mono px-2 py-0.5 font-bold rounded shadow-xs whitespace-nowrap">
                        {box.label}: {(box.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
