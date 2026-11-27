import { CheckCircle2, Clock, Sparkles } from "lucide-react";
import { ROADMAP_PHASES } from "../lib/data";

export default function Roadmap() {
  return (
    <section className="py-12 bg-[#f8fbff]">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-10">
          <h2 className="text-3xl font-bold text-slate-900 tracking-tight font-display">
            Clinical Implementation Roadmap
          </h2>
          <p className="mt-3 text-slate-600">
            Progressive development lifecycle from dataset ingestion to clinical workstation integration.
          </p>
        </div>

        <div className="space-y-4 max-w-4xl mx-auto">
          {ROADMAP_PHASES.map((item, idx) => (
            <div
              key={idx}
              className={`p-5 rounded-2xl border transition-all flex items-start space-x-4 ${
                item.status === "Active"
                  ? "bg-white border-blue-400 shadow-md shadow-blue-900/5 ring-2 ring-blue-500/10"
                  : item.status === "Completed"
                  ? "bg-white border-blue-100 shadow-xs"
                  : "bg-white/70 border-slate-200 opacity-85"
              }`}
            >
              <div className="mt-1">
                {item.status === "Completed" ? (
                  <CheckCircle2 className="w-5 h-5 text-blue-600" />
                ) : item.status === "Active" ? (
                  <Sparkles className="w-5 h-5 text-blue-600 animate-pulse" />
                ) : (
                  <Clock className="w-5 h-5 text-slate-400" />
                )}
              </div>
              <div className="flex-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-mono text-blue-700 font-bold uppercase">
                    {item.phase}
                  </span>
                  <span
                    className={`text-[10px] font-mono px-2.5 py-0.5 rounded-full uppercase font-semibold ${
                      item.status === "Completed"
                        ? "bg-blue-50 text-blue-700 border border-blue-200"
                        : item.status === "Active"
                        ? "bg-blue-600 text-white"
                        : "bg-slate-100 text-slate-500 border border-slate-200"
                    }`}
                  >
                    {item.status}
                  </span>
                </div>
                <h4 className="text-base sm:text-lg font-bold text-slate-900 mt-1">{item.title}</h4>
                <p className="text-sm text-slate-600 mt-1">{item.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
