import { ArrowRight, CheckCircle2, Cpu, ShieldCheck, Stethoscope, Activity } from "lucide-react";
import sampleBacterialImg from "../assets/sample_bacterial.jpg";

interface HeroProps {
  onRunDemo: () => void;
  onExploreArchitecture: () => void;
}

export default function Hero({ onRunDemo, onExploreArchitecture }: HeroProps) {
  return (
    <section className="relative overflow-hidden bg-gradient-to-b from-white via-[#f5f9ff] to-[#f8fbff] pt-12 pb-16 lg:pt-16 lg:pb-24 border-b border-blue-100">
      <div className="absolute inset-0 medical-grid-bg pointer-events-none" />

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 relative z-10">
        <div className="grid lg:grid-cols-12 gap-12 items-center">
          {/* Left Column: Clinical Value Proposition */}
          <div className="lg:col-span-7 text-left">
            <div className="inline-flex items-center space-x-2 px-3.5 py-1.5 rounded-full bg-blue-50 border border-blue-200 text-blue-700 text-xs font-semibold tracking-wide mb-6">
              <ShieldCheck className="w-4 h-4 text-blue-600" />
              <span>AI-Assisted Thoracic Radiology · Restormer + EfficientFormerV2 + YOLOv11s</span>
            </div>

            <h1 className="text-4xl sm:text-5xl lg:text-[3.4rem] font-extrabold tracking-tight text-slate-900 leading-[1.12] font-display">
              Precision Chest X-Ray{" "}
              <span className="text-blue-600">Pneumonia Diagnostics</span>{" "}
              for Modern Clinicians
            </h1>

            <p className="mt-5 text-base sm:text-lg text-slate-600 max-w-2xl leading-relaxed">
              An integrated medical imaging suite combining Restormer denoising,
              3-class pulmonary classification (Normal, Viral, Bacterial), and real-time
              YOLOv11s lesion localization with explainable Multi-Scale Grad-CAM heatmaps.
            </p>

            <div className="mt-8 flex flex-col sm:flex-row items-stretch sm:items-center gap-3.5">
              <button
                type="button"
                onClick={onRunDemo}
                className="px-7 py-3.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white font-semibold shadow-lg shadow-blue-600/20 transition-all flex items-center justify-center space-x-2 cursor-pointer"
              >
                <Stethoscope className="w-5 h-5" />
                <span>Launch Diagnostic Suite</span>
                <ArrowRight className="w-4 h-4" />
              </button>

              <button
                type="button"
                onClick={onExploreArchitecture}
                className="px-7 py-3.5 rounded-xl bg-white border border-blue-200 text-blue-700 font-semibold hover:bg-blue-50 transition-all flex items-center justify-center space-x-2 cursor-pointer shadow-xs"
              >
                <Cpu className="w-5 h-5 text-blue-600" />
                <span>View Clinical Validation</span>
              </button>
            </div>

            {/* Clinical Metrics Strip */}
            <div className="mt-10 grid grid-cols-2 sm:grid-cols-4 gap-3.5">
              <div className="bg-white border border-blue-100 p-4 rounded-2xl shadow-xs">
                <div className="text-2xl font-bold text-blue-700 font-mono tabular">90.4%</div>
                <div className="text-[11px] font-medium text-slate-500 mt-1">3-Class Accuracy</div>
              </div>
              <div className="bg-white border border-blue-100 p-4 rounded-2xl shadow-xs">
                <div className="text-2xl font-bold text-blue-700 font-mono tabular">0.973</div>
                <div className="text-[11px] font-medium text-slate-500 mt-1">Macro ROC-AUC</div>
              </div>
              <div className="bg-white border border-blue-100 p-4 rounded-2xl shadow-xs">
                <div className="text-2xl font-bold text-blue-700 font-mono tabular">0.528</div>
                <div className="text-[11px] font-medium text-slate-500 mt-1">YOLOv11s Peak mAP@50</div>
              </div>
              <div className="bg-white border border-blue-100 p-4 rounded-2xl shadow-xs">
                <div className="text-2xl font-bold text-blue-700 font-mono tabular">32,540</div>
                <div className="text-[11px] font-medium text-slate-500 mt-1">Validated X-Rays</div>
              </div>
            </div>
          </div>

          {/* Right Column: Doctor Portal Preview Card */}
          <div className="lg:col-span-5">
            <div className="bg-white rounded-3xl border border-blue-200/80 shadow-xl shadow-blue-900/8 overflow-hidden">
              {/* Card Header */}
              <div className="bg-blue-600 px-6 py-4 flex items-center justify-between text-white">
                <div className="flex items-center space-x-2.5">
                  <Activity className="w-5 h-5 text-sky-200" />
                  <div>
                    <div className="text-sm font-semibold">Radiology Triage Preview</div>
                    <div className="text-[11px] text-blue-100 font-mono">CASE #CXR-2026-084</div>
                  </div>
                </div>
                <span className="px-2.5 py-1 rounded-full bg-white/15 text-[11px] font-mono font-medium">
                  READY
                </span>
              </div>

              {/* Card Body */}
              <div className="p-6 space-y-5">
                <div className="relative rounded-2xl overflow-hidden bg-slate-900 aspect-[16/10] border border-blue-100">
                  <img
                    src={sampleBacterialImg}
                    alt="Clinical Chest Radiograph Preview"
                    className="w-full h-full object-cover opacity-90"
                  />
                  <div className="absolute inset-0 bg-gradient-to-tr from-blue-500/25 via-sky-400/15 to-transparent pointer-events-none" />
                  <div className="absolute top-[24%] left-[32%] w-[36%] h-[40%] border-2 border-sky-400 bg-sky-400/10 rounded-md flex items-start p-1.5">
                    <span className="bg-blue-600 text-white text-[10px] font-mono px-1.5 py-0.5 rounded font-semibold">
                      Opacity 0.92
                    </span>
                  </div>
                  <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between text-[11px] font-mono text-white bg-slate-900/75 backdrop-blur-xs px-3 py-1.5 rounded-lg">
                    <span>Restormer: Deblurred</span>
                    <span className="text-sky-300">Grad-CAM Active</span>
                  </div>
                </div>

                <div className="bg-blue-50/70 border border-blue-100 rounded-2xl p-4">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
                      Primary Assessment
                    </span>
                    <span className="text-xs font-mono font-bold text-blue-700">96.7% Confidence</span>
                  </div>
                  <div className="text-lg font-bold text-slate-900">Bacterial Pneumonia</div>
                  <div className="w-full bg-blue-100 h-2 rounded-full mt-2.5 overflow-hidden">
                    <div className="bg-blue-600 h-full rounded-full w-[96.7%]" />
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="flex items-center space-x-2 text-xs text-slate-700">
                    <CheckCircle2 className="w-4 h-4 text-blue-600 shrink-0" />
                    <span>Right lower lobe focal consolidation localized</span>
                  </div>
                  <div className="flex items-center space-x-2 text-xs text-slate-700">
                    <CheckCircle2 className="w-4 h-4 text-blue-600 shrink-0" />
                    <span>Restormer denoising &amp; CLAHE standardization active</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
