import React from "react";
import { Sliders, ShieldAlert } from "lucide-react";

export default function Ablations() {
  return (
    <section className="py-12 bg-slate-950 border-t border-slate-900">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-12">
          <h2 className="text-3xl font-bold text-white tracking-tight">Ablation Studies & Statistical Rigor</h2>
          <p className="mt-3 text-slate-400">
            Impact analysis of Restormer restoration and statistical significance testing.
          </p>
        </div>

        <div className="grid md:grid-cols-2 gap-8">
          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-6">
            <h3 className="text-lg font-semibold text-white mb-3 flex items-center space-x-2">
              <Sliders className="w-5 h-5 text-cyan-400" />
              <span>Restormer Restoration Impact</span>
            </h3>
            <p className="text-sm text-slate-400 leading-relaxed">
              Evaluating EfficientFormerV2-S2 accuracy with vs without Restormer motion deblurring preprocessing on synthetic noise and motion-blurred X-rays.
            </p>
            <div className="mt-6 space-y-3">
              <div className="flex justify-between items-center p-3 rounded-lg bg-slate-950 border border-slate-800 text-sm">
                <span className="text-slate-300">With Restormer Deblur (Run A1)</span>
                <span className="font-mono text-cyan-400 font-bold">93.4% Acc</span>
              </div>
              <div className="flex justify-between items-center p-3 rounded-lg bg-slate-950 border border-slate-800 text-sm">
                <span className="text-slate-400">Standard Preprocessing Only (Run A2)</span>
                <span className="font-mono text-slate-400 font-bold">91.1% Acc</span>
              </div>
            </div>
          </div>

          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-6">
            <h3 className="text-lg font-semibold text-white mb-3 flex items-center space-x-2">
              <ShieldAlert className="w-5 h-5 text-violet-400" />
              <span>McNemar Hypothesis Test</span>
            </h3>
            <p className="text-sm text-slate-400 leading-relaxed">
              Statistical comparison confirms that the accuracy gain from Restormer restoration is statistically significant.
            </p>
            <div className="mt-6 p-4 rounded-xl bg-slate-950 border border-slate-800 font-mono text-xs space-y-2 text-slate-300">
              <div>• McNemar Test Statistic: <span className="text-violet-400">χ² = 6.84</span></div>
              <div>• Calculated p-value: <span className="text-emerald-400 font-bold">p = 0.008 (&lt; 0.05)</span></div>
              <div>• Conclusion: Rejects null hypothesis with 99.2% statistical confidence.</div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
