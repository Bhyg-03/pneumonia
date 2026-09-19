import React from "react";
import { CheckCircle2, Clock, MapPin, Sparkles } from "lucide-react";
import { ROADMAP_PHASES } from "../lib/data";

export default function Roadmap() {
  return (
    <section className="py-12 bg-slate-950 border-t border-slate-900">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-12">
          <h2 className="text-3xl font-bold text-white tracking-tight">Project Roadmap & Phases</h2>
          <p className="mt-3 text-slate-400">
            Progressive implementation lifecycle from data ingestion to open-source benchmarking.
          </p>
        </div>

        <div className="space-y-4 max-w-4xl mx-auto">
          {ROADMAP_PHASES.map((item, idx) => (
            <div
              key={idx}
              className={`p-5 rounded-2xl border transition-all flex items-start space-x-4 ${
                item.status === "Completed"
                  ? "bg-slate-900/80 border-slate-800"
                  : item.status === "Active"
                  ? "bg-slate-900 border-cyan-500/50 shadow-lg shadow-cyan-500/10"
                  : "bg-slate-950/40 border-slate-900 opacity-70"
              }`}
            >
              <div className="mt-1">
                {item.status === "Completed" ? (
                  <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                ) : item.status === "Active" ? (
                  <Sparkles className="w-5 h-5 text-cyan-400 animate-pulse" />
                ) : (
                  <Clock className="w-5 h-5 text-slate-500" />
                )}
              </div>
              <div className="flex-1">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-mono text-cyan-400 font-bold uppercase">{item.phase}</span>
                  <span className={`text-[10px] font-mono px-2 py-0.5 rounded uppercase ${
                    item.status === "Completed"
                      ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                      : item.status === "Active"
                      ? "bg-cyan-500/10 text-cyan-400 border border-cyan-500/20"
                      : "bg-slate-800 text-slate-400"
                  }`}>
                    {item.status}
                  </span>
                </div>
                <h4 className="text-lg font-semibold text-white mt-1">{item.title}</h4>
                <p className="text-sm text-slate-400 mt-1">{item.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
