import React from "react";
import { CheckCircle2, FileText, Layers, Stethoscope, Zap } from "lucide-react";

export default function Overview() {
  return (
    <section className="py-12 bg-slate-950/40 border-t border-slate-900">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-12">
          <h2 className="text-3xl font-bold text-white tracking-tight">
            Integrated Clinical AI Workflow
          </h2>
          <p className="mt-3 text-slate-400">
            PneumoAI addresses clinical challenges in chest radiograph analysis by uniting image restoration, multi-class diagnosis, and object detection.
          </p>
        </div>

        <div className="grid md:grid-cols-3 gap-8">
          <div className="bg-slate-900/50 border border-slate-800 rounded-2xl p-6 hover:border-cyan-500/40 transition-colors">
            <div className="w-12 h-12 rounded-xl bg-cyan-500/10 border border-cyan-500/20 flex items-center justify-center text-cyan-400 mb-5">
              <Zap className="w-6 h-6" />
            </div>
            <h3 className="text-xl font-semibold text-white mb-2">1. Motion Deblur & Preprocessing</h3>
            <p className="text-slate-400 text-sm leading-relaxed">
              Restormer neural network restores motion artifacts and patient movement blur, standardizing input image quality prior to diagnostic analysis.
            </p>
          </div>

          <div className="bg-slate-900/50 border border-slate-800 rounded-2xl p-6 hover:border-violet-500/40 transition-colors">
            <div className="w-12 h-12 rounded-xl bg-violet-500/10 border border-violet-500/20 flex items-center justify-center text-violet-400 mb-5">
              <Stethoscope className="w-6 h-6" />
            </div>
            <h3 className="text-xl font-semibold text-white mb-2">2. 3-Class Disease Classifier</h3>
            <p className="text-slate-400 text-sm leading-relaxed">
              EfficientFormerV2-S2 delivers lightweight vision transformer classification to distinguish Normal, Viral Pneumonia, and Bacterial Pneumonia.
            </p>
          </div>

          <div className="bg-slate-900/50 border border-slate-800 rounded-2xl p-6 hover:border-rose-500/40 transition-colors">
            <div className="w-12 h-12 rounded-xl bg-rose-500/10 border border-rose-500/20 flex items-center justify-center text-rose-400 mb-5">
              <Layers className="w-6 h-6" />
            </div>
            <h3 className="text-xl font-semibold text-white mb-2">3. Lesion Localization & Grad-CAM</h3>
            <p className="text-slate-400 text-sm leading-relaxed">
              YOLOv11n pinpoints specific lung opacity bounding boxes, fused with Grad-CAM heatmaps for interpretable diagnostic support.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
