import { Database } from "lucide-react";
import { DATASET_DISTRIBUTION } from "../lib/data";

export default function DataSection() {
  return (
    <section className="py-12 bg-white border-b border-blue-100">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-10">
          <h2 className="text-3xl font-bold text-slate-900 tracking-tight font-display">
            Clinical Dataset Composition
          </h2>
          <p className="mt-3 text-slate-600">
            Training and validation corpora sourced from the Kermany Pediatric Chest X-Ray and RSNA Pneumonia Detection datasets.
          </p>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-6">
          {DATASET_DISTRIBUTION.map((item, idx) => (
            <div key={idx} className="clinical-card p-5 rounded-2xl hover:border-blue-300 transition-colors">
              <div className="flex items-center space-x-3 mb-2">
                <div className="w-8 h-8 rounded-lg bg-blue-50 border border-blue-100 flex items-center justify-center text-blue-600">
                  <Database className="w-4 h-4" />
                </div>
                <h4 className="font-semibold text-slate-900 text-sm">{item.category}</h4>
              </div>
              <div className="text-2xl font-bold text-blue-700 font-mono tabular pl-11">
                {item.count.toLocaleString()}{" "}
                <span className="text-xs text-slate-500 font-sans font-normal">radiographs</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
