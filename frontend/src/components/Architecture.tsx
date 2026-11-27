export default function Architecture() {
  const stages = [
    {
      code: "1",
      title: "Restormer Restoration",
      desc: "Pretrained Restormer grayscale denoiser (sigma=15) restores radiograph detail and forwards the enhanced scan to both downstream models.",
      meta: "Stage 1 · gaussian_gray_denoising_sigma15.pth",
    },
    {
      code: "2A",
      title: "EfficientFormerV2-S2 + Grad-CAM",
      desc: "3-class classifier (Normal / Viral / Bacterial) with CLAHE + TTA, fused with GradCAM++ + LayerCAM + Bilateral Lung Prior.",
      meta: "Test Acc: 90.38% · ROC-AUC: 0.9733",
    },
    {
      code: "2B",
      title: "YOLOv11s Opacity Detector",
      desc: "RSNA Stage-2 object detector running on the Restormer-enhanced scan to produce lung opacity bounding boxes & confidence scores.",
      meta: "mAP@50: 0.4872 (Peak 0.5278) · Recall: 0.5976",
    },
  ];

  return (
    <section className="py-12 bg-white border-b border-blue-100">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center max-w-3xl mx-auto mb-10">
          <span className="inline-block px-3 py-1 rounded-full bg-blue-50 border border-blue-200 text-blue-700 text-xs font-semibold uppercase tracking-wider mb-3">
            System Architecture
          </span>
          <h2 className="text-3xl font-bold text-slate-900 tracking-tight font-display">
            Dual-Branch Clinical AI Pipeline
          </h2>
          <p className="mt-3 text-slate-600">
            Restormer feeds both EfficientFormerV2-S2 (with Multi-Scale Grad-CAM) and YOLOv11s in parallel for fused diagnosis and localization.
          </p>
        </div>

        <div className="clinical-card-blue rounded-3xl p-6 sm:p-8">
          <div className="grid lg:grid-cols-3 gap-6">
            {stages.map((stage) => (
              <div
                key={stage.code}
                className="bg-white border border-blue-100 p-6 rounded-2xl shadow-xs flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center space-x-3 mb-4">
                    <div className="w-9 h-9 rounded-xl bg-blue-600 text-white flex items-center justify-center font-mono font-bold text-sm shadow-xs">
                      {stage.code}
                    </div>
                    <h3 className="font-bold text-slate-900 text-lg">{stage.title}</h3>
                  </div>
                  <p className="text-sm text-slate-600 leading-relaxed">{stage.desc}</p>
                </div>
                <div className="mt-5 pt-4 border-t border-slate-100 text-xs font-mono font-semibold text-blue-700">
                  {stage.meta}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
