import { Stethoscope, ShieldCheck } from "lucide-react";
import type { ViewMode } from "./Nav";

interface FooterProps {
  onNavigate?: (view: ViewMode) => void;
}

export default function Footer({ onNavigate }: FooterProps) {
  return (
    <footer className="bg-white border-t border-blue-100 py-10 mt-auto">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div className="flex items-center space-x-3">
            <div className="w-9 h-9 rounded-xl bg-blue-600 flex items-center justify-center text-white">
              <Stethoscope className="w-4 h-4" />
            </div>
            <div>
              <div className="text-sm font-bold text-slate-900">
                Pneumo<span className="text-blue-600">AI</span> Clinical Diagnostic Suite
              </div>
              <div className="text-xs text-slate-500">
                Restormer + EfficientFormerV2-S2 + Multi-Scale Grad-CAM + YOLOv11s
              </div>
            </div>
          </div>

          {onNavigate && (
            <div className="flex items-center space-x-6 text-sm font-medium text-slate-600">
              <button type="button" onClick={() => onNavigate("home")} className="hover:text-blue-600 transition-colors cursor-pointer">
                Overview
              </button>
              <button type="button" onClick={() => onNavigate("demo")} className="hover:text-blue-600 transition-colors cursor-pointer">
                Diagnostic Suite
              </button>
              <button type="button" onClick={() => onNavigate("architecture")} className="hover:text-blue-600 transition-colors cursor-pointer">
                Clinical Validation
              </button>
            </div>
          )}
        </div>

        <div className="mt-6 pt-6 border-t border-slate-100 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-xs text-slate-500">
          <div className="flex items-center space-x-1.5">
            <ShieldCheck className="w-4 h-4 text-blue-600 shrink-0" />
            <span>For clinical research &amp; decision-support benchmarking. Always confirm findings with a board-certified radiologist.</span>
          </div>
          <div className="font-mono text-slate-400">PneumoAI · 2026</div>
        </div>
      </div>
    </footer>
  );
}
