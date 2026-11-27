import { useState } from "react";
import { motion, useScroll, useSpring } from "framer-motion";
import Nav, { type ViewMode } from "./components/Nav";
import Hero from "./components/Hero";
import Overview from "./components/Overview";
import Architecture from "./components/Architecture";
import InteractiveDemo from "./components/InteractiveDemo";
import DiagnosisResults from "./components/DiagnosisResults";
import Roadmap from "./components/Roadmap";
import MetricsDashboard from "./components/MetricsDashboard";
import DataSection from "./components/DataSection";
import Ablations from "./components/Ablations";
import Reproducibility from "./components/Reproducibility";
import Footer from "./components/Footer";
import { DiagnosticResult, runDiagnosticPrediction } from "./lib/diagnosticApi";

function ScrollProgress() {
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, { stiffness: 120, damping: 28, restDelta: 0.001 });
  return (
    <motion.div
      style={{ scaleX }}
      className="fixed inset-x-0 top-0 z-[60] h-[3px] origin-left bg-gradient-to-r from-blue-700 via-blue-500 to-sky-400"
    />
  );
}

export default function App() {
  const [activeView, setActiveView] = useState<ViewMode>("home");
  const [useRestormer, setUseRestormer] = useState<boolean>(true);
  const [yoloConf, setYoloConf] = useState<number>(0.15);
  const [diagnosticResult, setDiagnosticResult] = useState<DiagnosticResult | null>(null);
  const [isRerunning, setIsRerunning] = useState<boolean>(false);

  const handleSwitchView = (view: ViewMode) => {
    setActiveView(view);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const handleDiagnosisComplete = (result: DiagnosticResult) => {
    setDiagnosticResult(result);
    handleSwitchView("results");
  };

  const handleRerunCurrent = async () => {
    if (!diagnosticResult) return;
    setIsRerunning(true);
    try {
      const updated = await runDiagnosticPrediction({
        blob: diagnosticResult.sourceBlob,
        fileName: diagnosticResult.fileName,
        originalUrl: diagnosticResult.originalUrl,
        useRestormer,
        yoloConf,
      });
      if (updated.valid) {
        setDiagnosticResult(updated);
      }
    } finally {
      setIsRerunning(false);
    }
  };

  return (
    <div className="relative min-h-screen bg-[#f8fbff] text-slate-900 flex flex-col">
      {/* Subtle clinical blue ambient radial accents */}
      <div className="pointer-events-none fixed inset-0 -z-10 overflow-hidden">
        <div className="absolute -left-32 -top-24 h-[34rem] w-[34rem] rounded-full bg-blue-100/60 blur-[110px]" />
        <div className="absolute right-[-8%] top-[25%] h-[30rem] w-[30rem] rounded-full bg-sky-100/50 blur-[110px]" />
      </div>

      <ScrollProgress />
      <Nav activeView={activeView} setActiveView={handleSwitchView} />

      <main className="flex-1">
        {activeView === "home" && (
          <>
            <Hero
              onRunDemo={() => handleSwitchView("demo")}
              onExploreArchitecture={() => handleSwitchView("architecture")}
            />
            <Overview onRunDemo={() => handleSwitchView("demo")} />
          </>
        )}

        {activeView === "demo" && (
          <div className="py-4">
            <InteractiveDemo
              useRestormer={useRestormer}
              setUseRestormer={setUseRestormer}
              yoloConf={yoloConf}
              setYoloConf={setYoloConf}
              lastResult={diagnosticResult}
              onDiagnosisComplete={handleDiagnosisComplete}
              onOpenLastResults={() => handleSwitchView("results")}
            />
          </div>
        )}

        {activeView === "results" && diagnosticResult && (
          <div className="py-4">
            <DiagnosisResults
              result={diagnosticResult}
              useRestormer={useRestormer}
              setUseRestormer={setUseRestormer}
              yoloConf={yoloConf}
              setYoloConf={setYoloConf}
              isRerunning={isRerunning}
              onUploadNew={() => handleSwitchView("demo")}
              onRerunCurrent={() => void handleRerunCurrent()}
            />
          </div>
        )}

        {activeView === "results" && !diagnosticResult && (
          <div className="py-4">
            <InteractiveDemo
              useRestormer={useRestormer}
              setUseRestormer={setUseRestormer}
              yoloConf={yoloConf}
              setYoloConf={setYoloConf}
              lastResult={null}
              onDiagnosisComplete={handleDiagnosisComplete}
              onOpenLastResults={() => handleSwitchView("results")}
            />
          </div>
        )}

        {activeView === "architecture" && (
          <div className="py-4">
            <Architecture />
            <MetricsDashboard />
            <DataSection />
            <Ablations />
            <Reproducibility />
            <Roadmap />
          </div>
        )}
      </main>

      <Footer onNavigate={handleSwitchView} />
    </div>
  );
}
