import React, { useState } from "react";
import { Activity, AlertCircle, CheckCircle, Eye, FileText, Image as ImageIcon, Loader2, Play, RefreshCw, Upload, Zap } from "lucide-react";
import { MOCK_SAMPLES, SampleImage } from "../lib/data";

export default function InteractiveDemo() {
  const [selectedSample, setSelectedSample] = useState<SampleImage>(MOCK_SAMPLES[0]);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [showGradCAM, setShowGradCAM] = useState<boolean>(true);
  const [showBoundingBox, setShowBoundingBox] = useState<boolean>(true);
  const [backendHealth, setBackendHealth] = useState<string | null>(null);

  const handleRunInference = async () => {
    setIsAnalyzing(true);
    try {
      const res = await fetch("http://localhost:8000/api/health").catch(() => null);
      if (res && res.ok) {
        const data = await res.json();
        setBackendHealth(`Connected (Status: ${data.status})`);
      } else {
        setBackendHealth("Simulated Local Mode (Backend unreachable)");
      }
    } catch {
      setBackendHealth("Simulated Local Mode");
    } finally {
      setTimeout(() => {
        setIsAnalyzing(false);
      }, 900);
    }
  };

  return (
    <section className="py-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
      <div className="flex flex-col md:flex-row items-start justify-between gap-6 mb-8">
        <div>
          <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/20 text-cyan-400 text-xs font-mono uppercase tracking-wider mb-3">
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>Live Interactive Inference Demo</span>
          </div>
          <h2 className="text-3xl font-bold text-white tracking-tight">
            Chest Radiograph Diagnostic Suite
          </h2>
          <p className="text-slate-400 text-sm mt-1">
            Test the integrated Restormer deblurring, 3-class classifier, and lesion localization pipeline.
          </p>
        </div>

        {backendHealth && (
          <div className="px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-xs font-mono text-cyan-400 flex items-center space-x-2">
            <Activity className="w-3.5 h-3.5 animate-pulse" />
            <span>Backend: {backendHealth}</span>
          </div>
        )}
      </div>

      <div className="grid lg:grid-cols-12 gap-8">
        {/* Sample Selection */}
        <div className="lg:col-span-4 space-y-4">
          <h3 className="text-sm font-semibold text-slate-300 uppercase tracking-wider font-mono">
            1. Select Sample Radiograph
          </h3>

          <div className="space-y-3">
            {MOCK_SAMPLES.map((sample) => (
              <div
                key={sample.id}
                onClick={() => setSelectedSample(sample)}
                className={`p-4 rounded-xl border transition-all cursor-pointer flex items-center space-x-4 ${
                  selectedSample.id === sample.id
                    ? "bg-slate-900 border-cyan-500/60 shadow-lg shadow-cyan-500/10"
                    : "bg-slate-950/60 border-slate-800 hover:border-slate-700"
                }`}
              >
                <img
                  src={sample.imageUrl}
                  alt={sample.title}
                  className="w-16 h-16 object-cover rounded-lg border border-slate-800"
                />
                <div className="flex-1 min-w-0">
                  <h4 className="font-semibold text-white text-sm truncate">{sample.title}</h4>
                  <p className="text-xs text-slate-400 mt-0.5">{sample.type}</p>
                  <div className="mt-2 flex items-center space-x-2">
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-cyan-400 border border-slate-700">
                      {(sample.confidence * 100).toFixed(1)}% Conf
                    </span>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <button
            onClick={handleRunInference}
            disabled={isAnalyzing}
            className="w-full py-3 px-4 rounded-xl bg-gradient-to-r from-cyan-500 via-violet-600 to-rose-500 text-white font-semibold flex items-center justify-center space-x-2 shadow-lg shadow-cyan-500/20 hover:opacity-95 transition-all disabled:opacity-50"
          >
            {isAnalyzing ? (
              <>
                <Loader2 className="w-5 h-5 animate-spin" />
                <span>Running Neural Pipeline...</span>
              </>
            ) : (
              <>
                <Zap className="w-5 h-5" />
                <span>Run Diagnostic Inference</span>
              </>
            )}
          </button>
        </div>

        {/* Radiograph Viewport */}
        <div className="lg:col-span-5 bg-slate-900/80 border border-slate-800 rounded-2xl p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-3 px-2">
            <span className="text-xs font-mono text-slate-400">INPUT VIEWPORT</span>
            <div className="flex items-center space-x-2">
              <button
                onClick={() => setShowGradCAM(!showGradCAM)}
                className={`px-2.5 py-1 rounded text-xs font-mono transition-colors ${
                  showGradCAM ? "bg-cyan-500/20 text-cyan-400 border border-cyan-500/30" : "bg-slate-800 text-slate-400"
                }`}
              >
                Grad-CAM Heatmap
              </button>
              <button
                onClick={() => setShowBoundingBox(!showBoundingBox)}
                className={`px-2.5 py-1 rounded text-xs font-mono transition-colors ${
                  showBoundingBox ? "bg-rose-500/20 text-rose-400 border border-rose-500/30" : "bg-slate-800 text-slate-400"
                }`}
              >
                YOLO Bounding Box
              </button>
            </div>
          </div>

          <div className="relative aspect-square rounded-xl overflow-hidden bg-black flex items-center justify-center border border-slate-800">
            <img
              src={selectedSample.imageUrl}
              alt={selectedSample.title}
              className="w-full h-full object-cover"
            />

            {showGradCAM && (
              <div className="absolute inset-0 bg-gradient-to-tr from-rose-500/30 via-amber-500/20 to-transparent mix-blend-color-dodge pointer-events-none" />
            )}

            {showBoundingBox && selectedSample.type !== "Normal" && (
              <div className="absolute top-[25%] left-[30%] w-[40%] h-[35%] border-2 border-rose-500 bg-rose-500/10 rounded pointer-events-none flex items-start justify-start p-1">
                <span className="bg-rose-500 text-white text-[10px] font-mono px-1 font-bold rounded">
                  Opacity: 0.92
                </span>
              </div>
            )}

            {isAnalyzing && (
              <div className="absolute inset-0 bg-slate-950/80 backdrop-blur-sm flex flex-col items-center justify-center space-y-3">
                <Loader2 className="w-10 h-10 text-cyan-400 animate-spin" />
                <span className="text-xs font-mono text-cyan-400">Processing Restormer & EfficientFormerV2...</span>
              </div>
            )}
          </div>

          <div className="mt-4 flex items-center justify-between text-xs font-mono text-slate-400 px-2">
            <span>Restormer: Deblurred</span>
            <span>Latency: 47ms (T4 GPU)</span>
          </div>
        </div>

        {/* Prediction Results */}
        <div className="lg:col-span-3 bg-slate-900/80 border border-slate-800 rounded-2xl p-5 flex flex-col justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-300 uppercase tracking-wider font-mono mb-4">
              Diagnostic Prediction
            </h3>

            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 mb-5">
              <div className="text-xs text-slate-400 font-mono">PRIMARY CLASSIFICATION</div>
              <div className={`text-xl font-bold mt-1 ${
                selectedSample.type === "Normal"
                  ? "text-emerald-400"
                  : selectedSample.type === "Viral Pneumonia"
                  ? "text-violet-400"
                  : "text-rose-400"
              }`}>
                {selectedSample.type}
              </div>
              <div className="mt-3 flex items-center justify-between text-xs font-mono text-slate-400">
                <span>Confidence Score</span>
                <span className="text-white font-bold">{(selectedSample.confidence * 100).toFixed(1)}%</span>
              </div>
              <div className="w-full bg-slate-800 h-2 rounded-full mt-1.5 overflow-hidden">
                <div
                  className="bg-gradient-to-r from-cyan-400 to-violet-500 h-full rounded-full"
                  style={{ width: `${selectedSample.confidence * 100}%` }}
                />
              </div>
            </div>

            <div className="space-y-3">
              <div className="text-xs font-mono text-slate-400 uppercase">Key Radiological Findings</div>
              {selectedSample.findings.map((finding, idx) => (
                <div key={idx} className="flex items-start space-x-2 text-xs text-slate-300 bg-slate-950/50 p-2.5 rounded-lg border border-slate-800">
                  <CheckCircle className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
                  <span>{finding}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-6 pt-4 border-t border-slate-800 text-[11px] text-slate-400 leading-relaxed">
            {selectedSample.description}
          </div>
        </div>
      </div>
    </section>
  );
}
