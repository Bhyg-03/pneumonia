import React from "react";
import { CheckCircle, Terminal, Download, GitBranch } from "lucide-react";

export default function Reproducibility() {
  return (
    <section className="py-12 bg-slate-950/60 border-t border-slate-900">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-12">
          <h2 className="text-3xl font-bold text-white tracking-tight">Reproducibility & Open Source</h2>
          <p className="mt-3 text-slate-400">
            Deterministic seed execution, transparent dataset splits, and model export suite.
          </p>
        </div>

        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-6 font-mono text-sm">
          <div className="flex items-center space-x-2 text-cyan-400 mb-4">
            <Terminal className="w-5 h-5" />
            <span className="font-bold">Execution Commands</span>
          </div>

          <div className="bg-slate-950 p-4 rounded-xl border border-slate-800 space-y-3 text-xs text-slate-300">
            <div><span className="text-slate-500"># 1. Download & Prepare Datasets</span></div>
            <div className="text-cyan-400">python scripts/download_data.py --dataset kermany --split 80-10-10</div>
            <div><span className="text-slate-500"># 2. Train Restormer + EfficientFormerV2-S2</span></div>
            <div className="text-cyan-400">python scripts/train_classifier.py --model efficientformerv2_s2 --deblur restormer --epochs 30</div>
            <div><span className="text-slate-500"># 3. Train YOLOv11n Detection Backbone</span></div>
            <div className="text-cyan-400">yolo detect train data=rsna.yaml model=yolov11n.pt epochs=50 imgsz=640</div>
          </div>
        </div>
      </div>
    </section>
  );
}
