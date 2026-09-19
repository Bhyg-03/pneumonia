import React from "react";
import { Cpu, Database, Eye, ShieldCheck } from "lucide-react";

export default function Architecture() {
  return (
    <section className="py-12 bg-slate-950">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-12">
          <h2 className="text-3xl font-bold text-white tracking-tight">System Architecture</h2>
          <p className="mt-3 text-slate-400">
            A modular 3-stage neural pipeline designed for precision medical computer vision.
          </p>
        </div>

        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-8 backdrop-blur-md">
          <div className="grid lg:grid-cols-3 gap-6 relative">
            <div className="bg-slate-950 border border-slate-800 p-6 rounded-xl">
              <div className="flex items-center space-x-3 mb-4">
                <div className="w-8 h-8 rounded-lg bg-cyan-500/10 text-cyan-400 flex items-center justify-center font-mono font-bold">A</div>
                <h3 className="font-semibold text-white">Restormer Restoration</h3>
              </div>
              <p className="text-sm text-slate-400">
                Transformer-based image restoration network trained to remove motion artifacts and restore high-frequency lung textures.
              </p>
              <div className="mt-4 pt-4 border-t border-slate-900 text-xs font-mono text-cyan-400">
                Latency: 18ms | Input: Raw DICOM/X-Ray
              </div>
            </div>

            <div className="bg-slate-950 border border-slate-800 p-6 rounded-xl">
              <div className="flex items-center space-x-3 mb-4">
                <div className="w-8 h-8 rounded-lg bg-violet-500/10 text-violet-400 flex items-center justify-center font-mono font-bold">B</div>
                <h3 className="font-semibold text-white">EfficientFormerV2-S2</h3>
              </div>
              <p className="text-sm text-slate-400">
                Hybrid ViT backbone for fine-grained 3-class classification (Normal vs Viral vs Bacterial Pneumonia) on Kermany dataset.
              </p>
              <div className="mt-4 pt-4 border-t border-slate-900 text-xs font-mono text-violet-400">
                Accuracy: 93.4% | AUC: 0.986
              </div>
            </div>

            <div className="bg-slate-950 border border-slate-800 p-6 rounded-xl">
              <div className="flex items-center space-x-3 mb-4">
                <div className="w-8 h-8 rounded-lg bg-rose-500/10 text-rose-400 flex items-center justify-center font-mono font-bold">C</div>
                <h3 className="font-semibold text-white">YOLOv11n + Grad-CAM</h3>
              </div>
              <p className="text-sm text-slate-400">
                Real-time object detector for RSNA lung opacity localization fused with Grad-CAM heatmaps for visual explainability.
              </p>
              <div className="mt-4 pt-4 border-t border-slate-900 text-xs font-mono text-rose-400">
                mAP@0.5: 0.621 | F1: 0.712
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
