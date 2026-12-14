import { useState } from 'react';
import { motion } from 'motion/react';
import {
  Activity,
  ArrowRight,
  BrainCircuit,
  GitBranch,
  Layers,
  ShieldAlert,
  Target,
} from 'lucide-react';
import { AnimatedNumber } from '../components/AnimatedNumber';
import type { DatasetResponse, MetricsResponse, PageId } from '../types/oncovigil';

interface LandingPageProps {
  metrics: MetricsResponse | null;
  dataset: DatasetResponse | null;
  loading: boolean;
  error: string | null;
  onNavigate: (page: PageId) => void;
}

const WORKFLOW_STEPS = [
  {
    index: '01',
    title: 'Input Measurements',
    summary: '30 quantitative FNA nuclear morphometry features validated across Mean, SE, and Worst strata.',
  },
  {
    index: '02',
    title: 'RACE-XGB',
    summary: '15 SHAP-stability features scored via Lagrangian recall-constrained gradient boosting.',
  },
  {
    index: '03',
    title: 'Uncertainty Assessment',
    summary: 'Mondrian conformal calibration flags ambiguous or borderline cases for specialist review.',
  },
  {
    index: '04',
    title: 'Explainable Prediction',
    summary: 'Exact TreeSHAP attributions and terminal leaf-proximity second opinions accompany every call.',
  },
];

const CAPABILITIES = [
  {
    title: 'Recall-Targeted LRC-Boost',
    description:
      'Dual-updated Lagrangian weighting dynamically adjusts malignant penalties during boosting to maintain clinical sensitivity targets.',
    icon: Target,
  },
  {
    title: 'Mondrian Conformal Abstention',
    description:
      'Class-conditional nonconformity quantiles separate confident Benign and Malignant decisions from uncertain cases requiring review.',
    icon: ShieldAlert,
  },
  {
    title: 'Leaf-Proximity Second Opinion',
    description:
      'Terminal tree-leaf co-occurrence retrieves the closest historical WDBC cases when borderline profiles trigger abstention.',
    icon: GitBranch,
  },
  {
    title: 'Bootstrap-Stable SHAP Explanations',
    description:
      'Repeated stratified bootstrap SHAP analysis isolates 15 stable biomarkers and decomposes each individual prediction transparently.',
    icon: BrainCircuit,
  },
];

export function LandingPage({
  metrics,
  dataset,
  loading,
  error,
  onNavigate,
}: LandingPageProps) {
  const [imgFailed, setImgFailed] = useState(false);

  const recallMean = metrics ? metrics.race_xgb_summary.metrics.recall.mean * 100 : null;
  const rocMean = metrics ? metrics.race_xgb_summary.metrics.roc_auc.mean * 100 : null;
  const selectiveAcc = metrics ? metrics.race_xgb_selective.accepted_accuracy * 100 : null;
  const abstentionRate = metrics ? metrics.race_xgb_selective.abstention_rate * 100 : null;

  return (
    <div className="space-y-10 pb-6">
      {/* Hero Split */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
          className="lg:col-span-7 flex flex-col justify-between bg-[#0D121C] border border-slate-800/80 rounded-xl p-6 sm:p-8 lg:p-10"
        >
          <div className="space-y-5">
            <div className="flex flex-wrap items-center gap-2 text-xs font-mono text-cyan-400">
              <span>RACE-XGB Framework</span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span className="text-slate-400">Wisconsin Diagnostic Breast Cancer</span>
            </div>

            <h1 className="font-display text-3xl sm:text-4xl lg:text-[42px] font-bold tracking-tight text-slate-50 leading-[1.15]">
              Vigilant, Explainable Breast Tumour Classification.
            </h1>

            <p className="text-base text-slate-300 leading-relaxed max-w-2xl">
              OncoVigil evaluates 30 quantitative cell-nucleus measurements using recall-constrained gradient boosting, conformal uncertainty quantification, and TreeSHAP attribution—classifying cases into Benign, Malignant, or Uncertain for specialist review.
            </p>
          </div>

          <div className="mt-8 space-y-5">
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => onNavigate('prediction')}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-cyan-300"
              >
                <Activity className="h-4 w-4" aria-hidden="true" />
                <span>Start Prediction</span>
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </button>

              <button
                type="button"
                onClick={() => onNavigate('performance')}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[#121826] hover:bg-slate-800 text-slate-200 border border-slate-700 font-medium text-sm transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-cyan-400"
              >
                <Layers className="h-4 w-4 text-cyan-400" aria-hidden="true" />
                <span>Explore Model</span>
              </button>
            </div>

            <p className="text-xs text-slate-400 border-t border-slate-800/80 pt-4">
              Experimental research tool only. Not a medical diagnostic device. Results must not be used for clinical decisions.
            </p>
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.4, delay: 0.06, ease: [0.16, 1, 0.3, 1] }}
          className="lg:col-span-5 relative rounded-xl overflow-hidden border border-slate-800/80 bg-[#0B1019] min-h-[260px] flex flex-col justify-end"
        >
          {!imgFailed ? (
            <img
              src="/src/assets/images/hero_morphometry_analysis_1796967076928.jpg"
              alt="Isometric cellular nuclear morphometry analysis grid"
              referrerPolicy="no-referrer"
              onError={() => setImgFailed(true)}
              className="absolute inset-0 w-full h-full object-cover"
            />
          ) : (
            <div className="absolute inset-0 bg-gradient-to-br from-[#0A1320] via-[#0D1829] to-[#070A10] flex items-center justify-center">
              <BrainCircuit className="h-16 w-16 text-cyan-500/40" aria-hidden="true" />
            </div>
          )}

          <div className="relative z-10 bg-gradient-to-t from-[#070A10] via-[#070A10]/80 to-transparent p-6 pt-16">
            <p className="text-xs font-mono text-cyan-300">Morphometric Inference Engine</p>
            <p className="mt-1 text-sm text-slate-200 font-medium">
              {dataset
                ? `${dataset.summary.total_samples} reference FNA samples · ${metrics?.selected_features.length ?? 15} SHAP-selected biomarkers`
                : '30 WDBC nuclear measurements · Uncertainty-aware classification'}
            </p>
          </div>
        </motion.div>
      </section>

      {/* Exported Model Metrics Strip */}
      <section aria-label="Exported Model Key Metrics">
        {error ? (
          <div className="rounded-xl border border-rose-500/30 bg-rose-950/20 px-5 py-4 text-sm text-rose-200">
            Unable to load exported model metrics from backend: {error}
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5">
              <p className="text-xs text-slate-400">CV Sensitivity (Recall)</p>
              <div className="mt-2 text-2xl font-semibold text-slate-50">
                {loading || recallMean === null ? (
                  <span className="text-slate-500 font-mono text-lg">Loading...</span>
                ) : (
                  <AnimatedNumber value={recallMean} decimals={2} suffix="%" />
                )}
              </div>
              <p className="mt-1 text-xs text-teal-400 font-mono tabular-nums">
                {metrics ? `Target >= ${(metrics.recall_target * 100).toFixed(0)}% · 15 CV folds` : 'Repeated 5x3 CV'}
              </p>
            </div>

            <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5">
              <p className="text-xs text-slate-400">CV ROC-AUC</p>
              <div className="mt-2 text-2xl font-semibold text-slate-50">
                {loading || rocMean === null ? (
                  <span className="text-slate-500 font-mono text-lg">Loading...</span>
                ) : (
                  <AnimatedNumber value={rocMean} decimals={2} suffix="%" />
                )}
              </div>
              <p className="mt-1 text-xs text-slate-400 font-mono tabular-nums">
                {metrics
                  ? `95% CI [${(metrics.race_xgb_summary.metrics.roc_auc.ci95_low * 100).toFixed(1)}%, ${(metrics.race_xgb_summary.metrics.roc_auc.ci95_high * 100).toFixed(1)}%]`
                  : 'Out-of-fold discrimination'}
              </p>
            </div>

            <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5">
              <p className="text-xs text-slate-400">Accepted-Case Accuracy</p>
              <div className="mt-2 text-2xl font-semibold text-slate-50">
                {loading || selectiveAcc === null ? (
                  <span className="text-slate-500 font-mono text-lg">Loading...</span>
                ) : (
                  <AnimatedNumber value={selectiveAcc} decimals={2} suffix="%" />
                )}
              </div>
              <p className="mt-1 text-xs text-slate-400 font-mono tabular-nums">
                {metrics
                  ? `${metrics.race_xgb_selective.accepted_samples} / ${metrics.race_xgb_selective.total_eval_samples} confident calls`
                  : 'Singleton conformal sets'}
              </p>
            </div>

            <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5">
              <p className="text-xs text-slate-400">Conformal Referral Rate</p>
              <div className="mt-2 text-2xl font-semibold text-slate-50">
                {loading || abstentionRate === null ? (
                  <span className="text-slate-500 font-mono text-lg">Loading...</span>
                ) : (
                  <AnimatedNumber value={abstentionRate} decimals={2} suffix="%" />
                )}
              </div>
              <p className="mt-1 text-xs text-amber-400 font-mono tabular-nums">
                Flagged Uncertain for Review
              </p>
            </div>
          </div>
        )}
      </section>

      {/* Visual Workflow Pipeline */}
      <section className="space-y-4">
        <div className="flex items-baseline justify-between gap-4">
          <h2 className="font-display text-xl font-semibold text-slate-100">
            How the Classification Pipeline Works
          </h2>
          <span className="text-xs text-slate-400 font-mono">End-to-End Architecture</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          {WORKFLOW_STEPS.map((step, i) => (
            <motion.div
              key={step.index}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25, delay: 0.04 * i }}
              className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 flex flex-col justify-between"
            >
              <div>
                <div className="flex items-center justify-between text-xs font-mono text-cyan-400">
                  <span>{step.index}</span>
                  {i < WORKFLOW_STEPS.length - 1 && (
                    <ArrowRight className="h-3.5 w-3.5 text-slate-600 hidden lg:block" aria-hidden="true" />
                  )}
                </div>
                <h3 className="mt-3 font-display text-base font-semibold text-slate-100">
                  {step.title}
                </h3>
                <p className="mt-2 text-sm text-slate-400 leading-relaxed">
                  {step.summary}
                </p>
              </div>
            </motion.div>
          ))}
        </div>
      </section>

      {/* Key Capabilities */}
      <section className="space-y-4">
        <h2 className="font-display text-xl font-semibold text-slate-100">
          Core Capabilities
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {CAPABILITIES.map((cap, idx) => {
            const Icon = cap.icon;
            return (
              <motion.div
                key={cap.title}
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.25, delay: 0.05 * idx }}
                className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-6 flex items-start gap-4"
              >
                <div className="p-2.5 rounded-lg bg-[#121826] border border-slate-800 text-cyan-400 shrink-0">
                  <Icon className="h-5 w-5" aria-hidden="true" />
                </div>
                <div>
                  <h3 className="font-display text-base font-semibold text-slate-100">
                    {cap.title}
                  </h3>
                  <p className="mt-1.5 text-sm text-slate-400 leading-relaxed">
                    {cap.description}
                  </p>
                </div>
              </motion.div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
