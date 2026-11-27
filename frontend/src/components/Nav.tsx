import { Activity, Cpu, LayoutDashboard, Stethoscope } from "lucide-react";

export type ViewMode = "home" | "demo" | "results" | "architecture";

interface NavProps {
  activeView: ViewMode;
  setActiveView: (view: ViewMode) => void;
}

export default function Nav({ activeView, setActiveView }: NavProps) {
  const isDiagnosticActive = activeView === "demo" || activeView === "results";

  return (
    <header className="sticky top-0 z-50 bg-white/95 backdrop-blur-md border-b border-blue-100 shadow-xs">
      {/* Top subtle clinical info bar */}
      <div className="bg-blue-700 text-white text-[11px] font-medium py-1.5 px-4">
        <div className="max-w-7xl mx-auto flex items-center justify-between">
          <span className="flex items-center gap-2">
            <span className="inline-block w-2 h-2 rounded-full bg-sky-300 animate-pulse" />
            <span>Clinical Pulmonology &amp; Thoracic Radiology Decision Support</span>
          </span>
          <span className="hidden sm:inline font-mono text-blue-100">
            Restormer · EfficientFormerV2-S2 · Grad-CAM · YOLOv11s
          </span>
        </div>
      </div>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
        <button
          type="button"
          onClick={() => setActiveView("home")}
          className="flex items-center space-x-3 cursor-pointer group text-left"
        >
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-600 to-sky-500 flex items-center justify-center shadow-md shadow-blue-600/20 group-hover:scale-105 transition-transform">
            <Stethoscope className="w-5 h-5 text-white" />
          </div>
          <div>
            <span className="text-xl font-bold tracking-tight text-slate-900 font-display">
              Pneumo<span className="text-blue-600">AI</span>
            </span>
            <span className="block text-[10px] font-mono text-blue-600 font-semibold -mt-0.5 tracking-wider uppercase">
              Medical Imaging Suite
            </span>
          </div>
        </button>

        <nav className="flex items-center space-x-1.5 sm:space-x-2">
          <button
            type="button"
            onClick={() => setActiveView("home")}
            className={`px-3.5 py-2 rounded-xl text-sm font-medium transition-all flex items-center space-x-2 cursor-pointer ${
              activeView === "home"
                ? "bg-blue-50 text-blue-700 border border-blue-200"
                : "text-slate-600 hover:text-blue-700 hover:bg-blue-50/60"
            }`}
          >
            <LayoutDashboard className="w-4 h-4" />
            <span className="hidden md:inline">Overview</span>
          </button>

          <button
            type="button"
            onClick={() => setActiveView("architecture")}
            className={`px-3.5 py-2 rounded-xl text-sm font-medium transition-all flex items-center space-x-2 cursor-pointer ${
              activeView === "architecture"
                ? "bg-blue-50 text-blue-700 border border-blue-200"
                : "text-slate-600 hover:text-blue-700 hover:bg-blue-50/60"
            }`}
          >
            <Cpu className="w-4 h-4" />
            <span className="hidden md:inline">Clinical Validation</span>
            <span className="md:hidden">Validation</span>
          </button>

          <button
            type="button"
            onClick={() => setActiveView("demo")}
            className={`px-4 py-2 rounded-xl text-sm font-semibold transition-all flex items-center space-x-2 cursor-pointer ${
              isDiagnosticActive
                ? "bg-blue-700 text-white shadow-md shadow-blue-700/25"
                : "bg-blue-600 text-white hover:bg-blue-700 shadow-sm shadow-blue-600/20"
            }`}
          >
            <Activity className="w-4 h-4" />
            <span>Diagnostic Suite</span>
          </button>
        </nav>
      </div>
    </header>
  );
}
