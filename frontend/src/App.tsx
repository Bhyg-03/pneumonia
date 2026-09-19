import { useState } from "react";
import { motion, useScroll, useSpring } from "framer-motion";
import Nav, { type ViewMode } from "./components/Nav";
import Hero from "./components/Hero";
import Overview from "./components/Overview";
import Architecture from "./components/Architecture";
import InteractiveDemo from "./components/InteractiveDemo";
import Roadmap from "./components/Roadmap";
import MetricsDashboard from "./components/MetricsDashboard";
import DataSection from "./components/DataSection";
import Ablations from "./components/Ablations";
import Reproducibility from "./components/Reproducibility";
import Footer from "./components/Footer";

function ScrollProgress() {
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, { stiffness: 120, damping: 28, restDelta: 0.001 });
  return (
    <motion.div
      style={{ scaleX }}
      className="fixed inset-x-0 top-0 z-[60] h-0.5 origin-left bg-gradient-to-r from-cyan-400 via-violet-400 to-rose-400"
    />
  );
}

export default function App() {
  const [activeView, setActiveView] = useState<ViewMode>("home");

  const handleSwitchView = (view: ViewMode) => {
    setActiveView(view);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <div className="relative min-h-screen bg-ink-950 text-slate-200">
      {/* ambient background orbs */}
      <div className="pointer-events-none fixed inset-0 -z-20 overflow-hidden">
        <div className="absolute -left-40 top-[10%] h-[40rem] w-[40rem] rounded-full bg-cyan-500/10 blur-[140px]" />
        <div className="absolute right-[-10%] top-[40%] h-[36rem] w-[36rem] rounded-full bg-violet-600/10 blur-[150px]" />
        <div className="absolute bottom-0 left-[20%] h-[34rem] w-[34rem] rounded-full bg-rose-500/[0.07] blur-[150px]" />
      </div>

      <ScrollProgress />
      <Nav activeView={activeView} setActiveView={handleSwitchView} />

      <main className="pt-6">
        {activeView === "home" && (
          <>
            <Hero
              onRunDemo={() => handleSwitchView("demo")}
              onExploreArchitecture={() => handleSwitchView("architecture")}
            />
            <Overview />
          </>
        )}

        {activeView === "demo" && (
          <div className="pt-16">
            <InteractiveDemo />
          </div>
        )}

        {activeView === "architecture" && (
          <div className="pt-16">
            <Architecture />
            <MetricsDashboard />
            <DataSection />
            <Ablations />
            <Reproducibility />
            <Roadmap />
          </div>
        )}
      </main>

      <Footer />
    </div>
  );
}

