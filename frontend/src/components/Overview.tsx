import { ArrowRight, CheckCircle2, Layers, ShieldCheck, Stethoscope, Zap } from "lucide-react";

interface OverviewProps {
  onRunDemo?: () => void;
}

export default function Overview({ onRunDemo }: OverviewProps) {
  const steps = [
    {
      num: "01",
      icon: Zap,
      title: "Restormer Denoising & CLAHE",
      desc: "Restormer grayscale restoration (sigma=15, alpha=0.40) reduces noise and motion artifacts before feeding both diagnostic branches.",
      tag: "Stage 1 · Restormer",
    },
    {
      num: "02",
      icon: Stethoscope,
      title: "3-Class Triage & Grad-CAM",
      desc: "EfficientFormerV2-S2 classifies Normal, Viral, and Bacterial Pneumonia (90.38% accuracy) with Multi-Scale Grad-CAM opacity heatmaps.",
      tag: "Branch 2A · EfficientFormerV2-S2",
    },
    {
      num: "03",
      icon: Layers,
      title: "YOLOv11s Lesion Localization",
      desc: "YOLOv11s localizes pulmonary opacity bounding boxes in parallel and fuses them with Grad-CAM into one clinical report.",
      tag: "Branch 2B · YOLOv11s",
    },
  ];

  return (
    <section className="py-16 bg-white">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-12">
          <span className="inline-block px-3 py-1 rounded-full bg-blue-50 border border-blue-200 text-blue-700 text-xs font-semibold uppercase tracking-wider mb-3">
            Clinical Workflow
          </span>
          <h2 className="text-3xl sm:text-4xl font-bold text-slate-900 tracking-tight font-display">
            Integrated Thoracic Diagnostic Pipeline
          </h2>
          <p className="mt-3 text-slate-600 text-base">
            Built to assist radiologists and pulmonologists with rapid, interpretable chest radiograph screening.
          </p>
        </div>

        <div className="grid md:grid-cols-3 gap-7">
          {steps.map((step) => {
            const Icon = step.icon;
            return (
              <div
                key={step.num}
                className="clinical-card rounded-2xl p-7 hover:border-blue-300 hover:shadow-lg hover:shadow-blue-900/5 transition-all flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between mb-6">
                    <div className="w-12 h-12 rounded-2xl bg-blue-50 border border-blue-100 flex items-center justify-center text-blue-600">
                      <Icon className="w-6 h-6" />
                    </div>
                    <span className="text-xs font-mono font-bold text-blue-600 bg-blue-50 px-2.5 py-1 rounded-lg border border-blue-100">
                      STEP {step.num}
                    </span>
                  </div>
                  <h3 className="text-xl font-bold text-slate-900 mb-2.5">{step.title}</h3>
                  <p className="text-slate-600 text-sm leading-relaxed">{step.desc}</p>
                </div>

                <div className="mt-6 pt-4 border-t border-slate-100 flex items-center justify-between text-xs font-mono text-blue-700 font-medium">
                  <span>{step.tag}</span>
                  <CheckCircle2 className="w-4 h-4 text-blue-600" />
                </div>
              </div>
            );
          })}
        </div>

        {/* Clinical Assurance Banner */}
        <div className="mt-12 rounded-3xl bg-gradient-to-r from-blue-700 to-blue-600 p-8 sm:p-10 text-white shadow-xl shadow-blue-900/10 flex flex-col lg:flex-row items-start lg:items-center justify-between gap-6">
          <div className="max-w-2xl">
            <div className="flex items-center space-x-2 text-blue-100 text-xs font-mono uppercase tracking-wider mb-2">
              <ShieldCheck className="w-4 h-4" />
              <span>Transparent &amp; Explainable Medical AI</span>
            </div>
            <h3 className="text-2xl font-bold tracking-tight">
              Ready to evaluate chest radiographs in real time?
            </h3>
            <p className="mt-2 text-blue-100 text-sm leading-relaxed">
              Test sample clinical cases or upload your own chest X-ray image in the interactive diagnostic workstation.
            </p>
          </div>
          {onRunDemo && (
            <button
              type="button"
              onClick={onRunDemo}
              className="px-6 py-3.5 rounded-xl bg-white text-blue-700 font-semibold hover:bg-blue-50 transition-all flex items-center space-x-2 shrink-0 shadow-md cursor-pointer"
            >
              <span>Open Diagnostic Suite</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
