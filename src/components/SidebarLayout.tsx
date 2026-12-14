import { useState, type ReactNode } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BrainCircuit,
  ChevronLeft,
  ChevronRight,
  Database,
  Home,
  Menu,
  ShieldCheck,
  X,
} from 'lucide-react';
import type { HealthResponse, PageId } from '../types/oncovigil';

interface NavItem {
  id: PageId;
  label: string;
  icon: typeof Home;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'landing', label: 'Overview', icon: Home },
  { id: 'prediction', label: 'Prediction', icon: Activity },
  { id: 'explain', label: 'Explainable AI', icon: BrainCircuit },
  { id: 'performance', label: 'Model Performance', icon: BarChart3 },
  { id: 'dataset', label: 'Dataset Insights', icon: Database },
];

interface SidebarLayoutProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  health: HealthResponse | null;
  healthError: string | null;
  children: ReactNode;
}

export function SidebarLayout({
  activePage,
  onNavigate,
  health,
  healthError,
  children,
}: SidebarLayoutProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const handleNav = (page: PageId) => {
    onNavigate(page);
    setMobileOpen(false);
  };

  const renderStatusLabel = () => {
    if (healthError) {
      return (
        <div className="flex items-center gap-2 text-xs text-rose-400">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          {!collapsed && <span className="truncate">Backend Disconnected</span>}
        </div>
      );
    }
    if (!health) {
      return (
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <ShieldCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          {!collapsed && <span className="truncate">Checking model...</span>}
        </div>
      );
    }
    if (!health.model_ready) {
      return (
        <div className="flex items-center gap-2 text-xs text-amber-400">
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          {!collapsed && <span className="truncate">Model Not Ready</span>}
        </div>
      );
    }
    return (
      <div className="flex items-center gap-2 text-xs text-teal-400">
        <ShieldCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        {!collapsed && (
          <span className="truncate font-mono">
            {health.model_version ?? 'RACE-XGB'}
          </span>
        )}
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-[#070A10] text-slate-100 flex flex-col lg:flex-row">
      {/* Desktop Sidebar */}
      <motion.aside
        initial={false}
        animate={{ width: collapsed ? 76 : 248 }}
        transition={{ duration: 0.2, ease: [0.16, 1, 0.3, 1] }}
        className="hidden lg:flex flex-col shrink-0 border-r border-slate-800/80 bg-[#0A0E17] sticky top-0 h-screen z-30"
      >
        {/* Brand Header */}
        <div className="h-16 px-4 flex items-center justify-between border-b border-slate-800/80">
          <button
            type="button"
            onClick={() => handleNav('landing')}
            className="flex items-center gap-2.5 text-left focus-visible:outline-2 focus-visible:outline-cyan-400 rounded-md"
          >
            <svg
              width="28"
              height="28"
              viewBox="0 0 28 28"
              fill="none"
              aria-hidden="true"
              className="shrink-0"
            >
              <rect
                x="1.5"
                y="1.5"
                width="25"
                height="25"
                rx="6"
                fill="#0D1522"
                stroke="#06B6D4"
                strokeWidth="1.5"
              />
              <circle cx="14" cy="14" r="5.5" stroke="#14B8A6" strokeWidth="1.5" />
              <path
                d="M14 5.5V9.5M14 18.5V22.5M5.5 14H9.5M18.5 14H22.5"
                stroke="#06B6D4"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </svg>
            {!collapsed && (
              <span className="font-display font-bold text-lg tracking-tight text-slate-50 whitespace-nowrap">
                OncoVigil
              </span>
            )}
          </button>

          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="p-1.5 rounded-md text-slate-400 hover:text-slate-100 hover:bg-slate-800/70 transition-colors focus-visible:outline-2 focus-visible:outline-cyan-400"
          >
            {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
          </button>
        </div>

        {/* Navigation Links */}
        <nav aria-label="Primary Navigation" className="flex-1 px-3 py-5 space-y-1.5 overflow-y-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNav(item.id)}
                title={collapsed ? item.label : undefined}
                aria-current={isActive ? 'page' : undefined}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-cyan-400 ${
                  isActive
                    ? 'bg-cyan-500/12 text-cyan-300 border border-cyan-500/30'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/50 border border-transparent'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                {!collapsed && <span className="truncate">{item.label}</span>}
              </button>
            );
          })}
        </nav>

        {/* Model Status & Disclaimer */}
        <div className="p-3.5 border-t border-slate-800/80 space-y-3">
          <div className="px-2 py-2 rounded-md bg-[#0D121C] border border-slate-800/70">
            {renderStatusLabel()}
            {!collapsed && health?.model_ready && (
              <p className="mt-1 text-[11px] text-slate-400 font-mono tabular-nums">
                {health.selected_feature_count} of {health.total_feature_count} features active
              </p>
            )}
          </div>
          {!collapsed && (
            <p className="text-[11px] leading-relaxed text-slate-400 px-1">
              Research & educational tool only. Not a medical diagnostic device.
            </p>
          )}
        </div>
      </motion.aside>

      {/* Mobile Header (kept compact <= 56px) */}
      <header className="lg:hidden sticky top-0 z-40 h-14 px-4 bg-[#0A0E17]/95 backdrop-blur border-b border-slate-800/80 flex items-center justify-between gap-4">
        <button
          type="button"
          onClick={() => handleNav('landing')}
          className="flex items-center gap-2 text-left whitespace-nowrap shrink-0"
        >
          <svg
            width="24"
            height="24"
            viewBox="0 0 28 28"
            fill="none"
            aria-hidden="true"
            className="shrink-0"
          >
            <rect
              x="1.5"
              y="1.5"
              width="25"
              height="25"
              rx="6"
              fill="#0D1522"
              stroke="#06B6D4"
              strokeWidth="1.5"
            />
            <circle cx="14" cy="14" r="5.5" stroke="#14B8A6" strokeWidth="1.5" />
          </svg>
          <span className="font-display font-bold text-base text-slate-50">OncoVigil</span>
        </button>

        <div className="flex items-center gap-3 shrink-0">
          {renderStatusLabel()}
          <button
            type="button"
            onClick={() => setMobileOpen((o) => !o)}
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            className="p-2 rounded-md text-slate-300 hover:bg-slate-800/80 min-h-[40px] min-w-[40px] flex items-center justify-center"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </header>

      {/* Mobile Drawer */}
      <AnimatePresence>
        {mobileOpen && (
          <motion.div
            initial={{ opacity: 0, y: -8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.16 }}
            className="lg:hidden fixed inset-x-0 top-14 z-30 bg-[#0A0E17] border-b border-slate-800 px-4 py-3 space-y-1 shadow-xl"
          >
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activePage === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNav(item.id)}
                  className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium min-h-[44px] ${
                    isActive
                      ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30'
                      : 'text-slate-300 hover:bg-slate-800/60'
                  }`}
                >
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Main Content Shell */}
      <div className="flex-1 flex flex-col min-w-0">
        {healthError && (
          <div className="bg-rose-950/50 border-b border-rose-500/40 px-4 sm:px-8 py-3 text-sm text-rose-200 flex items-center gap-3">
            <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0" aria-hidden="true" />
            <span>
              Backend connection unavailable: {healthError}. Ensure FastAPI is running on port 8001 and restart the server.
            </span>
          </div>
        )}

        {health && !health.model_ready && (
          <div className="bg-amber-950/40 border-b border-amber-500/40 px-4 sm:px-8 py-3 text-sm text-amber-200 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0" aria-hidden="true" />
              <span>Model artifacts are not loaded yet. Train and export artifacts first:</span>
            </div>
            <code className="font-mono text-xs bg-slate-900/90 border border-slate-700 px-2.5 py-1 rounded">
              {health.training_command ?? 'npm run train'}
            </code>
          </div>
        )}

        <main className="flex-1 w-full max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-10 py-6 lg:py-8">
          {children}
        </main>

        {/* Persistent Research-Only Footer */}
        <footer className="border-t border-slate-800/80 bg-[#090C14] px-4 sm:px-6 lg:px-10 py-4">
          <div className="max-w-[1440px] mx-auto flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 text-xs text-slate-400">
            <p>
              Experimental research tool only. This application is not a medical diagnostic device. Results must not be used for clinical decisions.
            </p>
            <span className="font-mono text-slate-500 whitespace-nowrap shrink-0">
              RACE-XGB · WDBC (n = 569)
            </span>
          </div>
        </footer>
      </div>
    </div>
  );
}
