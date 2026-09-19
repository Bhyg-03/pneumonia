import React from "react";
import { Database, FileCode } from "lucide-react";
import { DATASET_DISTRIBUTION } from "../lib/data";

export default function DataSection() {
  return (
    <section className="py-12 bg-slate-950/60 border-t border-slate-900">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-12">
          <h2 className="text-3xl font-bold text-white tracking-tight">Dataset Composition</h2>
          <p className="mt-3 text-slate-400">
            Training and validation corpora sourced from Kermany & RSNA Pneumonia Detection challenges.
          </p>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-6">
          {DATASET_DISTRIBUTION.map((item, idx) => (
            <div key={idx} className="bg-slate-900/60 border border-slate-800 p-5 rounded-xl">
              <div className="flex items-center space-x-3 mb-2">
                <Database className="w-4 h-4 text-cyan-400" />
                <h4 className="font-semibold text-white text-sm">{item.category}</h4>
              </div>
              <div className="text-2xl font-bold text-slate-200 font-mono">
                {item.count.toLocaleString()} <span className="text-xs text-slate-500 font-sans font-normal">images</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
