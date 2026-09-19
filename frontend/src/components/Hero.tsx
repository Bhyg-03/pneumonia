import React from "react";
import { ArrowRight, ShieldCheck, Zap, Activity, Cpu, Sparkles } from "lucide-react";

interface HeroProps {
  onRunDemo: () => void;
  onExploreArchitecture: () => void;
}

export default function Hero({ onRunDemo, onExploreArchitecture }: HeroProps) {
  return (
    <section className="relative overflow-hidden py-16 lg:py-24">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 text-center relative z-10">
        <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-cyan-500/10 border border-cyan-500/20 text-cyan-400 text-xs font-mono uppercase tracking-wider mb-8">
          <Sparkles className="w-3.5 h-3.5" />
          <span>Restormer + EfficientFormerV2-S2 + YOLOv11n Fused Diagnostic Suite</span>
        </div>

        <h1 className="text-4xl sm:text-6xl font-extrabold tracking-tight text-white max-w-4xl mx-auto leading-tight">
          Next-Generation Chest X-Ray <br />
          <span className="bg-gradient-to-r from-cyan-400 via-violet-400 to-rose-400 bg-clip-text text-transparent">
            Pneumonia Classification & Detection
          </span>
        </h1>

        <p className="mt-6 text-lg sm:text-xl text-slate-400 max-w-2xl mx-auto font-light">
          An end-to-end deep learning framework combining Restormer motion restoration, 3-class classification, and instant lesion localization with fused Grad-CAM explainability.
        </p>

        <div className="mt-10 flex flex-col sm:flex-row items-center justify-center gap-4">
          <button
            onClick={onRunDemo}
            className="w-full sm:w-auto px-8 py-3.5 rounded-xl bg-gradient-to-r from-cyan-500 via-violet-600 to-rose-500 text-white font-semibold shadow-lg shadow-cyan-500/25 hover:shadow-cyan-500/40 hover:scale-[1.02] transition-all flex items-center justify-center space-x-2"
          >
            <span>Try Interactive Demo</span>
            <ArrowRight className="w-5 h-5" />
          </button>

          <button
            onClick={onExploreArchitecture}
            className="w-full sm:w-auto px-8 py-3.5 rounded-xl bg-slate-900 border border-slate-700 text-slate-200 font-semibold hover:bg-slate-800 transition-all flex items-center justify-center space-x-2"
          >
            <Cpu className="w-5 h-5 text-violet-400" />
            <span>Explore Architecture</span>
          </button>
        </div>

        <div className="mt-16 grid grid-cols-2 md:grid-cols-4 gap-6 text-left max-w-4xl mx-auto">
          <div className="bg-slate-900/60 border border-slate-800 p-4 rounded-xl backdrop-blur-sm">
            <div className="text-2xl font-bold text-cyan-400 font-mono">93.4%</div>
            <div className="text-xs text-slate-400 uppercase tracking-wider mt-1">Classification Accuracy</div>
          </div>
          <div className="bg-slate-900/60 border border-slate-800 p-4 rounded-xl backdrop-blur-sm">
            <div className="text-2xl font-bold text-violet-400 font-mono">0.986</div>
            <div className="text-xs text-slate-400 uppercase tracking-wider mt-1">ROC-AUC Score</div>
          </div>
          <div className="bg-slate-900/60 border border-slate-800 p-4 rounded-xl backdrop-blur-sm">
            <div className="text-2xl font-bold text-rose-400 font-mono">47 ms</div>
            <div className="text-xs text-slate-400 uppercase tracking-wider mt-1">End-to-End Latency</div>
          </div>
          <div className="bg-slate-900/60 border border-slate-800 p-4 rounded-xl backdrop-blur-sm">
            <div className="text-2xl font-bold text-emerald-400 font-mono">32,540</div>
            <div className="text-xs text-slate-400 uppercase tracking-wider mt-1">Combined Dataset Size</div>
          </div>
        </div>
      </div>
    </section>
  );
}
