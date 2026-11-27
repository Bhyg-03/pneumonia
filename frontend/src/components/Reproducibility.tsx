import { Terminal } from "lucide-react";

export default function Reproducibility() {
  return (
    <section className="py-12 bg-white border-b border-blue-100">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-10">
          <h2 className="text-3xl font-bold text-slate-900 tracking-tight font-display">
            Reproducibility &amp; Research Pipeline
          </h2>
          <p className="mt-3 text-slate-600">
            Deterministic seed execution, transparent dataset splits, and reproducible training commands.
          </p>
        </div>

        <div className="clinical-card-blue rounded-2xl p-6 font-mono text-sm">
          <div className="flex items-center space-x-2 text-blue-700 mb-4">
            <Terminal className="w-5 h-5" />
            <span className="font-bold">Pipeline Execution Commands</span>
          </div>

          <div className="bg-slate-900 p-5 rounded-xl border border-slate-800 space-y-3 text-xs text-slate-200 overflow-x-auto">
            <div>
              <span className="text-slate-400"># 1. Download &amp; Prepare Datasets</span>
            </div>
            <div className="text-sky-300">
              python scripts/download_data.py --dataset kermany --split 80-10-10
            </div>
            <div>
              <span className="text-slate-400"># 2. Train Restormer + EfficientFormerV2-S2</span>
            </div>
            <div className="text-sky-300">
              python scripts/train_classifier.py --model efficientformerv2_s2 --deblur restormer --epochs 30
            </div>
            <div>
              <span className="text-slate-400"># 3. Train YOLOv11n Detection Backbone</span>
            </div>
            <div className="text-sky-300">
              yolo detect train data=rsna.yaml model=yolov11n.pt epochs=50 imgsz=640
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
