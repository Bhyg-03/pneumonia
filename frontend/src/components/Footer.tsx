import React from "react";
import { Activity, Github, Heart } from "lucide-react";

export default function Footer() {
  return (
    <footer className="bg-slate-950 border-t border-slate-900 py-8">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between text-xs text-slate-500 font-mono gap-4">
        <div className="flex items-center space-x-2">
          <Activity className="w-4 h-4 text-cyan-400" />
          <span className="text-slate-400 font-semibold">PneumoAI Diagnostic Suite</span>
          <span>— Restormer + EfficientFormerV2-S2 + YOLOv11n</span>
        </div>
        <div>
          <span>Crafted for Medical AI Research & Benchmarking</span>
        </div>
      </div>
    </footer>
  );
}
