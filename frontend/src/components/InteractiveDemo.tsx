import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  FileImage,
  Loader2,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Stethoscope,
  Upload,
} from "lucide-react";
import { MOCK_SAMPLES } from "../lib/data";
import {
  checkBackendHealth,
  DiagnosticResult,
  runDiagnosticPrediction,
} from "../lib/diagnosticApi";

interface InteractiveDemoProps {
  useRestormer: boolean;
  setUseRestormer: (val: boolean) => void;
  yoloConf: number;
  setYoloConf: (val: number) => void;
  lastResult: DiagnosticResult | null;
  onDiagnosisComplete: (result: DiagnosticResult) => void;
  onOpenLastResults: () => void;
}

const PIPELINE_STAGES = [
  "Stage 0 · Validating Thoracic Chest X-Ray Anatomy & OOD Check",
  "Stage 1 · Restormer Motion-Artifact & Low-Dose Denoising",
  "Stage 2A · EfficientFormerV2-S2 Classification & Multi-Scale Grad-CAM",
  "Stage 2B · YOLOv11s Pulmonary Opacity Bounding Box Localization",
];

export default function InteractiveDemo({
  useRestormer,
  setUseRestormer,
  yoloConf,
  setYoloConf,
  lastResult,
  onDiagnosisComplete,
  onOpenLastResults,
}: InteractiveDemoProps) {
  const [backendStatus, setBackendStatus] = useState<string>("Checking backend...");
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [activeStageIdx, setActiveStageIdx] = useState<number>(0);
  const [pendingPreview, setPendingPreview] = useState<{ url: string; name: string } | null>(null);
  const [rejectedResult, setRejectedResult] = useState<DiagnosticResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    checkBackendHealth().then((info) => {
      setBackendOnline(info.online);
      setBackendStatus(info.label);
    });
  }, []);

  useEffect(() => {
    if (!isAnalyzing) {
      setActiveStageIdx(0);
      return;
    }
    const timer = window.setInterval(() => {
      setActiveStageIdx((prev) => (prev < PIPELINE_STAGES.length - 1 ? prev + 1 : prev));
    }, 1400);
    return () => window.clearInterval(timer);
  }, [isAnalyzing]);

  const executeDiagnosis = async (blob: Blob, fileName: string, previewUrl: string) => {
    setRejectedResult(null);
    setErrorMsg(null);
    setPendingPreview({ url: previewUrl, name: fileName });
    setIsAnalyzing(true);
    setActiveStageIdx(0);

    try {
      const result = await runDiagnosticPrediction({
        blob,
        fileName,
        originalUrl: previewUrl,
        useRestormer,
        yoloConf,
      });

      setBackendOnline(true);
      setBackendStatus(`Live PyTorch Backend (${result.device.toUpperCase()})`);

      if (!result.valid) {
        setRejectedResult(result);
        setIsAnalyzing(false);
        return;
      }

      setIsAnalyzing(false);
      onDiagnosisComplete(result);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Backend server unreachable";
      setBackendOnline(false);
      setIsAnalyzing(false);
      setErrorMsg(
        `Could not reach the live diagnostic backend (${message}). Verify backend/main.py is running on port 8000.`
      );
    }
  };

  const handleSelectedFile = (file: File) => {
    const objectUrl = URL.createObjectURL(file);
    void executeDiagnosis(file, file.name, objectUrl);
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      handleSelectedFile(file);
    }
    e.target.value = "";
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (isAnalyzing) return;
    const file = e.dataTransfer.files?.[0];
    if (file && file.type.startsWith("image/")) {
      handleSelectedFile(file);
    } else if (file) {
      setErrorMsg("Please drop an image file (PNG, JPG, or JPEG chest X-ray radiograph).");
    }
  };

  const handleSampleRun = async (sampleId: string) => {
    const sample = MOCK_SAMPLES.find((s) => s.id === sampleId);
    if (!sample || isAnalyzing) return;
    try {
      const res = await fetch(sample.imageUrl);
      if (!res.ok) throw new Error("Failed to load sample X-ray asset");
      const blob = await res.blob();
      await executeDiagnosis(blob, `${sample.id}.jpg`, sample.imageUrl);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Unable to load sample image.");
    }
  };

  return (
    <section className="py-8 max-w-5xl mx-auto px-4 sm:px-6 lg:px-8">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        onChange={handleFileInputChange}
        className="hidden"
      />

      {/* Top Prompt Card with Prominent Blue Upload Radiography Button */}
      <div className="clinical-card-blue rounded-3xl p-6 sm:p-8 mb-6 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
        <div className="max-w-2xl">
          <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-blue-100/80 border border-blue-200 text-blue-800 text-xs font-semibold uppercase tracking-wider mb-3">
            <Stethoscope className="w-3.5 h-3.5 text-blue-700" />
            <span>Step 1 · Chest Radiograph Upload</span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-slate-900 tracking-tight font-display">
            Upload Chest Radiography for AI Diagnosis
          </h1>
          <p className="text-slate-600 text-sm sm:text-base mt-2 leading-relaxed">
            Upload any frontal chest X-ray radiograph. Diagnosis starts automatically right here and opens the clinical results report with Restormer, Grad-CAM, YOLOv11s outputs, and pneumonia probabilities.
          </p>
          <div className="mt-3.5 inline-flex items-center space-x-2 px-3 py-1.5 rounded-xl bg-white border border-blue-200/80 text-xs font-mono text-slate-700 shadow-2xs">
            <span
              className={`w-2 h-2 rounded-full ${backendOnline ? "bg-emerald-500" : "bg-amber-500"}`}
            />
            <Activity className="w-3.5 h-3.5 text-blue-600" />
            <span>{backendStatus}</span>
          </div>
        </div>

        <div className="flex flex-col sm:flex-row md:flex-col items-stretch gap-3 w-full md:w-auto shrink-0">
          <button
            type="button"
            disabled={isAnalyzing}
            onClick={() => fileInputRef.current?.click()}
            className="px-7 py-4 rounded-2xl bg-blue-600 hover:bg-blue-700 active:scale-[0.99] text-white text-base font-bold shadow-lg shadow-blue-600/25 transition-all flex items-center justify-center space-x-2.5 cursor-pointer disabled:opacity-60"
          >
            <Upload className="w-5 h-5" />
            <span>Upload Radiography</span>
          </button>

          {lastResult && lastResult.valid && !isAnalyzing && (
            <button
              type="button"
              onClick={onOpenLastResults}
              className="px-5 py-2.5 rounded-xl bg-white border border-blue-200 text-blue-700 hover:bg-blue-50 text-xs font-semibold transition-all flex items-center justify-center space-x-1.5 cursor-pointer"
            >
              <span>View Last Results</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Stage-0 Rejection Alert (non-lung image uploaded) */}
      {rejectedResult && !isAnalyzing && (
        <div className="mb-6 rounded-2xl bg-red-50 border border-red-200 p-5 flex flex-col sm:flex-row items-start sm:items-center gap-4 shadow-xs">
          <div className="w-20 h-20 rounded-xl overflow-hidden bg-slate-900 border border-red-300 shrink-0 relative">
            <img
              src={rejectedResult.originalUrl}
              alt={rejectedResult.fileName}
              className="w-full h-full object-cover opacity-60 grayscale"
            />
          </div>
          <div className="flex-1 min-w-0">
            <div className="flex items-center space-x-2 text-red-800 font-bold text-sm">
              <AlertTriangle className="w-4 h-4 text-red-600 shrink-0" />
              <span>Not a Valid Chest X-Ray ({rejectedResult.fileName})</span>
            </div>
            <p className="text-xs sm:text-sm text-red-700 mt-1 leading-relaxed">
              {rejectedResult.validation_message}
            </p>
            <p className="text-xs text-slate-600 mt-1.5">
              Please upload an anterior-posterior or posterior-anterior lung radiograph to proceed to the diagnostic results page.
            </p>
          </div>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="px-4 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold shrink-0 cursor-pointer shadow-xs"
          >
            Try Another X-Ray
          </button>
        </div>
      )}

      {/* Backend Connectivity Error */}
      {errorMsg && !isAnalyzing && (
        <div className="mb-6 rounded-2xl bg-amber-50 border border-amber-200 px-5 py-4 text-xs sm:text-sm text-amber-900 flex items-center space-x-3">
          <ShieldAlert className="w-5 h-5 text-amber-600 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Big Main Upload Option & Live Diagnostic Runner */}
      <div className="clinical-card rounded-3xl p-6 sm:p-8">
        {isAnalyzing && pendingPreview ? (
          /* Running Diagnosis Occurs Right Here Inside Upload Workspace */
          <div className="py-6 grid md:grid-cols-12 gap-8 items-center">
            <div className="md:col-span-5">
              <div className="relative aspect-square rounded-2xl overflow-hidden bg-slate-950 border-2 border-blue-300 shadow-lg shadow-blue-600/10 flex items-center justify-center">
                <img
                  src={pendingPreview.url}
                  alt={pendingPreview.name}
                  className="w-full h-full object-contain opacity-85"
                />
                <div className="absolute inset-0 bg-gradient-to-t from-slate-950/85 via-transparent to-slate-950/30 flex flex-col justify-between p-4">
                  <span className="inline-flex self-start items-center space-x-1.5 px-2.5 py-1 rounded-full bg-blue-600 text-white text-[11px] font-mono font-semibold">
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    <span>SCANNING</span>
                  </span>
                  <div className="text-xs font-mono text-white truncate bg-slate-900/80 px-3 py-1.5 rounded-lg border border-white/10">
                    {pendingPreview.name}
                  </div>
                </div>
              </div>
            </div>

            <div className="md:col-span-7 space-y-5">
              <div>
                <div className="inline-flex items-center space-x-2 text-blue-700 font-semibold text-xs uppercase tracking-wider font-mono mb-1.5">
                  <Loader2 className="w-4 h-4 animate-spin text-blue-600" />
                  <span>Running Clinical Diagnosis Pipeline</span>
                </div>
                <h2 className="text-xl sm:text-2xl font-bold text-slate-900 font-display">
                  Analyzing Uploaded Radiograph...
                </h2>
                <p className="text-sm text-slate-600 mt-1">
                  Running Restormer restoration, 3-class classification with Grad-CAM, and YOLOv11s opacity localization. Results will open automatically.
                </p>
              </div>

              <div className="space-y-2.5">
                {PIPELINE_STAGES.map((stageLabel, idx) => {
                  const isDone = idx < activeStageIdx;
                  const isCurrent = idx === activeStageIdx;
                  const skippedRestormer = idx === 1 && !useRestormer;
                  return (
                    <div
                      key={stageLabel}
                      className={`px-4 py-3 rounded-xl border text-xs sm:text-sm flex items-center space-x-3 transition-all ${
                        isCurrent
                          ? "bg-blue-50 border-blue-400 text-blue-900 font-semibold shadow-2xs"
                          : isDone
                            ? "bg-white border-blue-200 text-slate-700"
                            : "bg-slate-50/80 border-slate-200/70 text-slate-400"
                      }`}
                    >
                      {isDone ? (
                        <CheckCircle2 className="w-4 h-4 text-blue-600 shrink-0" />
                      ) : isCurrent ? (
                        <Loader2 className="w-4 h-4 text-blue-600 animate-spin shrink-0" />
                      ) : (
                        <span className="w-4 h-4 rounded-full border-2 border-slate-300 shrink-0" />
                      )}
                      <span className="flex-1">
                        {skippedRestormer ? "Stage 1 · Restormer Denoising (Skipped by toggle)" : stageLabel}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        ) : (
          /* Big Dropzone Upload Option */
          <>
            <div
              role="button"
              tabIndex={0}
              onClick={() => fileInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              className={`rounded-2xl border-2 border-dashed p-10 sm:p-14 text-center transition-all cursor-pointer flex flex-col items-center justify-center min-h-[320px] ${
                isDragging
                  ? "border-blue-600 bg-blue-50/80 ring-4 ring-blue-500/15"
                  : "border-blue-300 bg-gradient-to-b from-blue-50/35 to-white hover:border-blue-500 hover:bg-blue-50/50"
              }`}
            >
              <div className="w-20 h-20 rounded-3xl bg-blue-100 border border-blue-200 flex items-center justify-center text-blue-600 mb-5 shadow-sm">
                <FileImage className="w-10 h-10" />
              </div>

              <h2 className="text-xl sm:text-2xl font-bold text-slate-900 font-display">
                Drag &amp; Drop Chest X-Ray Radiograph Here
              </h2>
              <p className="text-sm text-slate-600 mt-2 max-w-lg">
                Or click anywhere in this upload box to select a radiographic scan from your device. Diagnosis starts immediately after upload.
              </p>

              <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
                <span className="px-6 py-3 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-sm font-semibold shadow-md shadow-blue-600/20 inline-flex items-center space-x-2">
                  <Upload className="w-4 h-4" />
                  <span>Select X-Ray Image File</span>
                </span>
                <span className="px-3.5 py-2.5 rounded-xl bg-white border border-slate-200 text-xs font-mono text-slate-500">
                  PNG · JPG · JPEG
                </span>
              </div>

              <div className="mt-6 flex items-center space-x-2 text-xs text-blue-700 font-medium">
                <ShieldCheck className="w-4 h-4 text-blue-600" />
                <span>Protected by Stage-0 Non-Lung Radiograph Rejection Gate</span>
              </div>
            </div>

            {/* Clean Inline Diagnostic Parameters */}
            <div className="mt-6 pt-6 border-t border-slate-100 grid md:grid-cols-2 gap-5 items-center">
              <label className="flex items-center justify-between p-4 rounded-2xl bg-slate-50 border border-slate-200/80 cursor-pointer hover:border-blue-200 transition-colors">
                <div className="pr-4">
                  <div className="text-sm font-semibold text-slate-800">
                    Stage 1 Restormer Denoising
                  </div>
                  <div className="text-xs text-slate-500 mt-0.5">
                    Restores motion blur &amp; low-dose noise before inference
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={useRestormer}
                  onChange={(e) => setUseRestormer(e.target.checked)}
                  className="accent-blue-600 w-5 h-5 shrink-0"
                />
              </label>

              <div className="p-4 rounded-2xl bg-slate-50 border border-slate-200/80">
                <div className="flex items-center justify-between text-sm mb-2">
                  <span className="font-semibold text-slate-800 flex items-center space-x-1.5">
                    <SlidersHorizontal className="w-4 h-4 text-blue-600" />
                    <span>YOLOv11s Box Threshold</span>
                  </span>
                  <span className="font-mono font-bold text-blue-700 bg-blue-50 px-2.5 py-0.5 rounded-lg border border-blue-200 text-xs">
                    {yoloConf.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.05}
                  max={0.60}
                  step={0.05}
                  value={yoloConf}
                  onChange={(e) => setYoloConf(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </div>
            </div>

            {/* Subtle Quick-Test Sample Links (no clutter) */}
            <div className="mt-5 pt-4 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-500">
              <span>No X-ray image handy? Test live diagnosis with a clinical sample:</span>
              <div className="flex flex-wrap items-center gap-2">
                {MOCK_SAMPLES.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => void handleSampleRun(s.id)}
                    className="px-3 py-1.5 rounded-lg bg-blue-50/70 hover:bg-blue-100 text-blue-700 border border-blue-200 font-medium transition-colors cursor-pointer"
                  >
                    {s.type} Sample
                  </button>
                ))}
              </div>
            </div>
          </>
        )}
      </div>
    </section>
  );
}
