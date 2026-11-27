import { ShieldCheck, Sliders } from "lucide-react";

export default function Ablations() {
  return (
    <section className="py-12 bg-[#f8fbff] border-b border-blue-100">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-10">
          <h2 className="text-3xl font-bold text-slate-900 tracking-tight font-display">
            Ablation Studies &amp; Statistical Rigor
          </h2>
          <p className="mt-3 text-slate-600">
            Controlled evaluation of Restormer motion restoration impact and McNemar significance testing.
          </p>
        </div>

        <div className="grid md:grid-cols-2 gap-8">
          <div className="clinical-card rounded-2xl p-6">
            <h3 className="text-lg font-bold text-slate-900 mb-3 flex items-center space-x-2">
              <Sliders className="w-5 h-5 text-blue-600" />
              <span>3-Class Model Progression (V1 → V2)</span>
            </h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              Controlled progression on the held-out 624-scan Kermany test split adding CLAHE, balanced sqrt class weights, Mixup, and TTA.
            </p>
            <div className="mt-6 space-y-3">
              <div className="flex justify-between items-center p-3.5 rounded-xl bg-blue-50/80 border border-blue-200 text-sm">
                <span className="text-slate-800 font-medium">V2 Fast (CLAHE + Mixup + TTA, Ep 16)</span>
                <span className="font-mono text-blue-700 font-bold">90.38% Acc · 0.973 AUC</span>
              </div>
              <div className="flex justify-between items-center p-3.5 rounded-xl bg-slate-50 border border-slate-200 text-sm">
                <span className="text-slate-600">V1 Baseline (Standard Run, Ep 11)</span>
                <span className="font-mono text-slate-600 font-bold">85.26% Acc · 0.960 AUC</span>
              </div>
            </div>
          </div>

          <div className="clinical-card rounded-2xl p-6">
            <h3 className="text-lg font-bold text-slate-900 mb-3 flex items-center space-x-2">
              <ShieldCheck className="w-5 h-5 text-blue-600" />
              <span>YOLOv11s Localization Summary</span>
            </h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              RSNA Stage-2 single-class lung opacity bounding box detection evaluated across 12 training epochs (800×800 input).
            </p>
            <div className="mt-6 p-4 rounded-xl bg-blue-50/60 border border-blue-200 font-mono text-xs space-y-2.5 text-slate-700">
              <div>
                • Final Epoch (Ep 12): <span className="text-blue-700 font-bold">mAP@50 = 0.4872 | Recall = 0.5976</span>
              </div>
              <div>
                • Peak Observed (Ep 3–4): <span className="text-blue-700 font-bold">mAP@50 = 0.5278 | mAP@50-95 = 0.1881</span>
              </div>
              <div>
                • Fused Output: <span className="text-blue-700 font-bold">Grad-CAM Opacity + YOLO Boxes</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
