import React from "react";
import { BarChart3, Activity, Cpu, ShieldCheck } from "lucide-react";
import { MODEL_METRICS, LATENCY_BENCHMARKS, YOLO_METRICS } from "../lib/data";

export default function MetricsDashboard() {
  return (
    <section className="py-12 bg-slate-950 border-t border-slate-900">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-12">
          <h2 className="text-3xl font-bold text-white tracking-tight">Model Evaluation & Metrics</h2>
          <p className="mt-3 text-slate-400">
            Quantitative benchmarks across classification, object detection, and hardware latency.
          </p>
        </div>

        <div className="grid lg:grid-cols-2 gap-8">
          {/* Classification Metrics */}
          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-6">
            <h3 className="text-lg font-semibold text-white mb-4 flex items-center space-x-2">
              <BarChart3 className="w-5 h-5 text-cyan-400" />
              <span>3-Class Classification Benchmarks</span>
            </h3>

            <div className="space-y-4">
              {MODEL_METRICS.map((model, idx) => (
                <div key={idx} className="bg-slate-950 p-4 rounded-xl border border-slate-800">
                  <div className="flex justify-between items-center mb-2">
                    <span className="font-semibold text-white text-sm">{model.name}</span>
                    <span className="text-xs font-mono text-cyan-400 font-bold">AUC: {model.auc}</span>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-xs font-mono text-slate-400 pt-2 border-t border-slate-900">
                    <div>Acc: <span className="text-white font-bold">{(model.accuracy * 100).toFixed(1)}%</span></div>
                    <div>Macro F1: <span className="text-white font-bold">{model.macroF1}</span></div>
                    <div>Weighted F1: <span className="text-white font-bold">{model.weightedF1}</span></div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Latency Breakdown */}
          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-6">
            <h3 className="text-lg font-semibold text-white mb-4 flex items-center space-x-2">
              <Activity className="w-5 h-5 text-violet-400" />
              <span>Pipeline Stage Latency (NVIDIA T4 GPU)</span>
            </h3>

            <div className="space-y-4">
              {LATENCY_BENCHMARKS.map((item, idx) => (
                <div key={idx} className="bg-slate-950 p-4 rounded-xl border border-slate-800">
                  <div className="flex justify-between items-center mb-1 text-sm">
                    <span className="text-slate-300 font-medium">{item.stage}</span>
                    <span className="font-mono font-bold text-white">{item.latencyMs} ms</span>
                  </div>
                  <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${(item.latencyMs / 50) * 100}%`,
                        backgroundColor: item.color,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
