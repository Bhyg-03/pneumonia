import { Activity, BarChart3 } from "lucide-react";
import { LATENCY_BENCHMARKS, MODEL_METRICS } from "../lib/data";

export default function MetricsDashboard() {
  return (
    <section className="py-12 bg-[#f8fbff] border-b border-blue-100">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-10">
          <h2 className="text-3xl font-bold text-slate-900 tracking-tight font-display">
            Clinical Model Evaluation &amp; Benchmarks
          </h2>
          <p className="mt-3 text-slate-600">
            Quantitative validation across 3-class classification accuracy, ROC-AUC, and NVIDIA T4 pipeline latency.
          </p>
        </div>

        <div className="grid lg:grid-cols-2 gap-8">
          {/* Classification Metrics */}
          <div className="clinical-card rounded-2xl p-6">
            <h3 className="text-lg font-bold text-slate-900 mb-5 flex items-center space-x-2">
              <BarChart3 className="w-5 h-5 text-blue-600" />
              <span>3-Class Classification Benchmarks</span>
            </h3>

            <div className="space-y-4">
              {MODEL_METRICS.map((model, idx) => (
                <div
                  key={idx}
                  className={`p-4 rounded-xl border ${
                    idx === 0
                      ? "bg-blue-50/70 border-blue-200"
                      : "bg-slate-50/70 border-slate-200"
                  }`}
                >
                  <div className="flex justify-between items-center mb-2">
                    <span className="font-semibold text-slate-900 text-sm">{model.name}</span>
                    <span className="text-xs font-mono text-blue-700 bg-white px-2.5 py-0.5 rounded-md border border-blue-200 font-bold">
                      AUC: {model.auc}
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-xs font-mono text-slate-600 pt-2 border-t border-slate-200/70">
                    <div>
                      Acc: <span className="text-slate-900 font-bold">{(model.accuracy * 100).toFixed(1)}%</span>
                    </div>
                    <div>
                      Macro F1: <span className="text-slate-900 font-bold">{model.macroF1}</span>
                    </div>
                    <div>
                      Weighted F1: <span className="text-slate-900 font-bold">{model.weightedF1}</span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Latency Breakdown */}
          <div className="clinical-card rounded-2xl p-6">
            <h3 className="text-lg font-bold text-slate-900 mb-5 flex items-center space-x-2">
              <Activity className="w-5 h-5 text-blue-600" />
              <span>Pipeline Stage Latency (NVIDIA T4 GPU)</span>
            </h3>

            <div className="space-y-4">
              {LATENCY_BENCHMARKS.map((item, idx) => (
                <div key={idx} className="bg-slate-50/70 p-4 rounded-xl border border-slate-200">
                  <div className="flex justify-between items-center mb-2 text-sm">
                    <span className="text-slate-700 font-medium">{item.stage}</span>
                    <span className="font-mono font-bold text-blue-700">{item.latencyMs} ms</span>
                  </div>
                  <div className="w-full bg-blue-100 h-2.5 rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${(item.latencyMs / 25) * 100}%`,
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
