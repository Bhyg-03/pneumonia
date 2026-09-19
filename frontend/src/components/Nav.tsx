import React from "react";
import { Activity, Cpu, LayoutDashboard, Play, Sparkles } from "lucide-react";

export type ViewMode = "home" | "demo" | "architecture";

interface NavProps {
  activeView: ViewMode;
  setActiveView: (view: ViewMode) => void;
}

export default function Nav({ activeView, setActiveView }: NavProps) {
  return (
    <header className="sticky top-0 z-50 backdrop-blur-md bg-slate-950/70 border-b border-slate-800/80">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <div 
          onClick={() => setActiveView("home")}
          className="flex items-center space-x-3 cursor-pointer group"
        >
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-500 via-violet-600 to-rose-500 p-0.5 shadow-lg shadow-cyan-500/20 group-hover:scale-105 transition-transform">
            <div className="w-full h-full bg-slate-950 rounded-[10px] flex items-center justify-center">
              <Activity className="w-5 h-5 text-cyan-400" />
            </div>
          </div>
          <div>
            <span className="text-xl font-bold bg-gradient-to-r from-cyan-400 via-violet-400 to-rose-400 bg-clip-text text-transparent">
              PneumoAI
            </span>
            <span className="block text-[10px] font-mono text-cyan-400/80 -mt-1 tracking-wider uppercase">
              Deep Diagnostic System
            </span>
          </div>
        </div>

        <nav className="flex items-center space-x-2 sm:space-x-4">
          <button
            onClick={() => setActiveView("home")}
            className={`px-3 py-1.5 rounded-lg text-sm font-medium transition-all flex items-center space-x-2 ${
              activeView === "home"
                ? "bg-slate-800 text-cyan-400 border border-slate-700 shadow-sm"
                : "text-slate-400 hover:text-slate-200 hover:bg-slate-900"
            }`}
          >
            <LayoutDashboard className="w-4 h-4" />
            <span>Overview</span>
          </button>

          <button
            onClick={() => setActiveView("demo")}
            className={`px-3 py-1.5 rounded-lg text-sm font-medium transition-all flex items-center space-x-2 ${
              activeView === "demo"
                ? "bg-gradient-to-r from-cyan-500 to-violet-600 text-white shadow-lg shadow-cyan-500/25"
                : "text-slate-400 hover:text-slate-200 hover:bg-slate-900"
            }`}
          >
            <Play className="w-4 h-4 fill-current" />
            <span>Interactive Demo</span>
          </button>

          <button
            onClick={() => setActiveView("architecture")}
            className={`px-3 py-1.5 rounded-lg text-sm font-medium transition-all flex items-center space-x-2 ${
              activeView === "architecture"
                ? "bg-slate-800 text-violet-400 border border-slate-700 shadow-sm"
                : "text-slate-400 hover:text-slate-200 hover:bg-slate-900"
            }`}
          >
            <Cpu className="w-4 h-4" />
            <span>Architecture & Benchmarks</span>
          </button>
        </nav>
      </div>
    </header>
  );
}
