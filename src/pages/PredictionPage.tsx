import { useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import {
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  CheckCircle2,
  Database,
  Info,
  Loader2,
  RotateCcw,
  Search,
  Send,
  ShieldAlert,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  DatasetResponse,
  FeatureGroup,
  FeatureSpec,
  FeaturesResponse,
  PageId,
  PredictionResponse,
  SampleCase,
} from '../types/oncovigil';

interface PredictionPageProps {
  featuresMeta: FeaturesResponse | null;
  dataset: DatasetResponse | null;
  latestPrediction: PredictionResponse | null;
  latestInputFeatures: Record<string, number> | null;
  latestPredictionLabel: string | null;
  onPredictionComplete: (result: PredictionResponse, inputFeatures: Record<string, number>, label?: string) => void;
  onNavigate: (page: PageId) => void;
}

const GROUP_LABELS: Record<FeatureGroup | 'all', string> = {
  all: 'All 30 Features',
  mean: 'Mean (10)',
  se: 'Standard Error (10)',
  worst: 'Worst (10)',
};

export function PredictionPage({
  featuresMeta,
  dataset,
  latestPrediction,
  latestInputFeatures,
  latestPredictionLabel,
  onPredictionComplete,
  onNavigate,
}: PredictionPageProps) {
  const [values, setValues] = useState<Record<string, string>>(() => {
    if (!latestInputFeatures) return {};
    const initial: Record<string, string> = {};
    for (const [k, v] of Object.entries(latestInputFeatures)) {
      initial[k] = String(v);
    }
    return initial;
  });
  const [touched, setTouched] = useState<Record<string, boolean>>({});
  const [activeGroup, setActiveGroup] = useState<FeatureGroup | 'all'>('mean');
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedSampleId, setSelectedSampleId] = useState<string>(
    latestPredictionLabel && latestPredictionLabel !== 'Custom Input' ? latestPredictionLabel : '',
  );
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(latestPrediction);
  const autoInitializedRef = useRef(Boolean(latestInputFeatures || latestPrediction));

  useEffect(() => {
    setResult(latestPrediction);
  }, [latestPrediction]);

  const specs = featuresMeta?.features ?? [];
  const sampleCases: SampleCase[] = dataset?.sample_cases ?? [];

  const getDefaultFeaturesPayload = (): {
    payload: Record<string, number>;
    label: string;
    sampleId: string;
  } | null => {
    if (sampleCases.length > 0) {
      const defCase = sampleCases[0];
      return {
        payload: { ...defCase.features },
        label: defCase.case_id,
        sampleId: defCase.case_id,
      };
    }
    if (specs.length > 0 && specs.every((s) => s.dataset_stats)) {
      const medPayload: Record<string, number> = {};
      for (const s of specs) {
        medPayload[s.name] = Number(s.dataset_stats!.median.toPrecision(5));
      }
      return {
        payload: medPayload,
        label: 'WDBC Cohort Medians',
        sampleId: '',
      };
    }
    return null;
  };

  useEffect(() => {
    if (autoInitializedRef.current || !specs.length) return;
    const def = getDefaultFeaturesPayload();
    if (!def) return;

    autoInitializedRef.current = true;
    const nextStrings: Record<string, string> = {};
    for (const [k, v] of Object.entries(def.payload)) {
      nextStrings[k] = String(v);
    }
    setValues(nextStrings);
    setSelectedSampleId(def.sampleId);
    setTouched({});
    setSubmitError(null);

    let active = true;
    setSubmitting(true);
    api
      .predict(def.payload)
      .then((res) => {
        if (!active) return;
        setResult(res);
        onPredictionComplete(res, def.payload, def.label);
      })
      .catch((err) => {
        if (!active) return;
        setSubmitError(err instanceof Error ? err.message : 'Default prediction request failed.');
      })
      .finally(() => {
        if (active) setSubmitting(false);
      });

    return () => {
      active = false;
    };
  }, [specs.length, sampleCases.length]);

  const validateField = (spec: FeatureSpec, raw: string | undefined): string | null => {
    if (!raw || raw.trim() === '') {
      return 'Required';
    }
    const num = Number(raw);
    if (!Number.isFinite(num)) {
      return 'Must be numeric';
    }
    if (num < spec.min_valid || num > spec.max_valid) {
      return `Range: ${spec.min_valid}–${spec.max_valid}`;
    }
    return null;
  };

  const fieldErrors = useMemo(() => {
    const errs: Record<string, string> = {};
    for (const spec of specs) {
      const msg = validateField(spec, values[spec.name]);
      if (msg) errs[spec.name] = msg;
    }
    return errs;
  }, [specs, values]);

  const filledCount = useMemo(() => {
    return specs.filter((s) => (values[s.name] ?? '').trim() !== '' && !fieldErrors[s.name]).length;
  }, [specs, values, fieldErrors]);

  const groupErrorCounts = useMemo(() => {
    const counts: Record<FeatureGroup, number> = { mean: 0, se: 0, worst: 0 };
    for (const spec of specs) {
      if (fieldErrors[spec.name]) counts[spec.group] += 1;
    }
    return counts;
  }, [specs, fieldErrors]);

  const filteredSpecs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return specs.filter((s) => {
      if (activeGroup !== 'all' && s.group !== activeGroup) return false;
      if (q && !s.name.toLowerCase().includes(q) && !s.label.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [specs, activeGroup, searchQuery]);

  const handleLoadSample = (caseId: string) => {
    setSelectedSampleId(caseId);
    const chosen = sampleCases.find((c) => c.case_id === caseId);
    if (!chosen) return;
    const nextValues: Record<string, string> = {};
    for (const [k, v] of Object.entries(chosen.features)) {
      nextValues[k] = String(v);
    }
    setValues(nextValues);
    setTouched({});
    setSubmitError(null);
  };

  const handleClear = () => {
    setValues({});
    setTouched({});
    setSelectedSampleId('');
    setSubmitError(null);
    setResult(null);
  };

  const handleLoadDefaults = async () => {
    const def = getDefaultFeaturesPayload();
    if (!def) return;
    const nextStrings: Record<string, string> = {};
    for (const [k, v] of Object.entries(def.payload)) {
      nextStrings[k] = String(v);
    }
    setValues(nextStrings);
    setSelectedSampleId(def.sampleId);
    setTouched({});
    setSubmitError(null);
    setSubmitting(true);
    try {
      const res = await api.predict(def.payload);
      setResult(res);
      onPredictionComplete(res, def.payload, def.label);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Default prediction request failed.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitError(null);

    if (!specs.length) {
      setSubmitError('Feature metadata has not loaded from backend yet.');
      return;
    }

    const allTouched: Record<string, boolean> = {};
    for (const s of specs) allTouched[s.name] = true;
    setTouched(allTouched);

    const errorKeys = Object.keys(fieldErrors);
    if (errorKeys.length > 0) {
      const firstInvalid = specs.find((s) => fieldErrors[s.name]);
      if (firstInvalid && activeGroup !== 'all' && firstInvalid.group !== activeGroup) {
        setActiveGroup(firstInvalid.group);
      }
      setSubmitError(
        `Please complete or fix ${errorKeys.length} measurement field${errorKeys.length > 1 ? 's' : ''} (e.g., ${firstInvalid?.label}: ${fieldErrors[errorKeys[0]]}).`,
      );
      return;
    }

    const payload: Record<string, number> = {};
    for (const s of specs) {
      payload[s.name] = Number(values[s.name]);
    }

    setSubmitting(true);
    try {
      const res = await api.predict(payload);
      setResult(res);
      onPredictionComplete(res, payload, selectedSampleId || 'Custom Input');
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : 'Prediction request failed.');
    } finally {
      setSubmitting(false);
    }
  };

  const renderStatusStyle = (predClass: PredictionResponse['predicted_class']) => {
    if (predClass === 'BENIGN') {
      return {
        border: 'border-emerald-500/40',
        bg: 'bg-emerald-500/10',
        text: 'text-emerald-300',
        bar: 'bg-emerald-400',
        icon: CheckCircle2,
      };
    }
    if (predClass === 'MALIGNANT') {
      return {
        border: 'border-rose-500/40',
        bg: 'bg-rose-500/10',
        text: 'text-rose-300',
        bar: 'bg-rose-400',
        icon: AlertTriangle,
      };
    }
    return {
      border: 'border-amber-500/45',
      bg: 'bg-amber-500/10',
      text: 'text-amber-300',
      bar: 'bg-amber-400',
      icon: ShieldAlert,
    };
  };

  return (
    <div className="space-y-6 pb-8">
      {/* Page Header & Research Notice */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-slate-800/80 pb-5">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-50">
            Tumour Measurement Classification
          </h1>
          <p className="mt-1.5 text-sm text-slate-400 max-w-2xl">
            Enter 30 WDBC nuclear morphometry measurements or load a verified reference sample from the dataset for RACE-XGB classification.
          </p>
        </div>

        <div className="text-xs text-slate-300 bg-[#0D121C] border border-slate-800 rounded-lg px-3.5 py-2.5 max-w-md">
          Experimental research tool only. This application is not a medical diagnostic device. Results must not be used for clinical decisions.
        </div>
      </div>

      {/* Dataset Sample Loader & Actions Bar */}
      <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-4 flex flex-col xl:flex-row xl:items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-300">
            <Database className="h-4 w-4 text-cyan-400" aria-hidden="true" />
            <span>Load WDBC Reference Sample:</span>
          </div>

          <select
            aria-label="Select a WDBC reference sample"
            value={selectedSampleId}
            onChange={(e) => handleLoadSample(e.target.value)}
            className="bg-[#121826] border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-cyan-400 min-h-[40px]"
          >
            <option value="">-- Choose real WDBC case --</option>
            {sampleCases.map((sc) => (
              <option key={sc.case_id} value={sc.case_id}>
                {sc.case_id} · {sc.predicted_class} (p = {(sc.malignant_probability * 100).toFixed(1)}%)
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <span className="text-xs font-mono tabular-nums text-slate-400">
            Validated Fields: <strong className="text-slate-100">{filledCount}</strong> / {specs.length || 30}
          </span>

          <button
            type="button"
            onClick={() => void handleLoadDefaults()}
            disabled={submitting || !specs.length}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-cyan-500/40 bg-cyan-500/10 hover:bg-cyan-500/20 disabled:opacity-50 text-xs font-medium text-cyan-300 transition-colors whitespace-nowrap shrink-0 min-h-[40px]"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Reset to Defaults</span>
          </button>

          <button
            type="button"
            onClick={handleClear}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg border border-slate-700 bg-[#121826] hover:bg-slate-800 text-xs font-medium text-slate-200 transition-colors whitespace-nowrap shrink-0 min-h-[40px]"
          >
            <span>Clear All</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: 30-Feature Input Form */}
        <form onSubmit={handleSubmit} className="xl:col-span-7 space-y-5">
          {/* Group Tabs + Search */}
          <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-4 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1 p-1 rounded-lg bg-[#070A10] border border-slate-800/80">
                {(['mean', 'se', 'worst', 'all'] as const).map((grp) => {
                  const isActive = activeGroup === grp;
                  const errCount = grp === 'all' ? Object.keys(fieldErrors).length : groupErrorCounts[grp];
                  const showTouchedErr = Object.keys(touched).length > 0 && errCount > 0;
                  return (
                    <button
                      key={grp}
                      type="button"
                      onClick={() => setActiveGroup(grp)}
                      className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 flex items-center gap-1.5 ${
                        isActive
                          ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30'
                          : 'text-slate-400 hover:text-slate-200 border border-transparent'
                      }`}
                    >
                      <span>{GROUP_LABELS[grp]}</span>
                      {showTouchedErr && (
                        <span className="font-mono text-[11px] text-rose-400">({errCount})</span>
                      )}
                    </button>
                  );
                })}
              </div>

              <div className="relative">
                <Search className="h-3.5 w-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Filter features..."
                  aria-label="Filter measurement features"
                  className="w-full sm:w-48 pl-8 pr-3 py-1.5 rounded-lg bg-[#070A10] border border-slate-800 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500 min-h-[36px]"
                />
              </div>
            </div>

            {!featuresMeta ? (
              <div className="py-12 text-center text-sm text-slate-400">
                Loading WDBC feature schema from backend...
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                {filteredSpecs.map((spec) => {
                  const rawVal = values[spec.name] ?? '';
                  const errMsg = touched[spec.name] ? fieldErrors[spec.name] : undefined;
                  return (
                    <div
                      key={spec.name}
                      className={`rounded-lg p-3.5 bg-[#090D16] border transition-colors ${
                        errMsg
                          ? 'border-rose-500/60'
                          : 'border-slate-800/80 focus-within:border-cyan-500/60'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <label
                          htmlFor={`input-${spec.name}`}
                          className="text-xs font-medium text-slate-200 leading-snug"
                        >
                          {spec.label}
                        </label>
                        <span className="text-[11px] font-mono text-slate-400 whitespace-nowrap shrink-0">
                          {spec.unit}
                        </span>
                      </div>

                      <div className="mt-2">
                        <input
                          id={`input-${spec.name}`}
                          type="number"
                          step="any"
                          value={rawVal}
                          onChange={(e) => {
                            const val = e.target.value;
                            setValues((prev) => ({ ...prev, [spec.name]: val }));
                          }}
                          onBlur={() => setTouched((prev) => ({ ...prev, [spec.name]: true }))}
                          placeholder={
                            spec.dataset_stats
                              ? `e.g. ${spec.dataset_stats.p05.toPrecision(3)}–${spec.dataset_stats.p95.toPrecision(3)}`
                              : `${spec.min_valid}–${spec.max_valid}`
                          }
                          className="w-full px-3 py-2 rounded-md bg-[#0D1320] border border-slate-700/80 text-sm font-mono tabular-nums text-slate-100 placeholder:text-slate-600 focus:outline-none focus:border-cyan-400 min-h-[40px]"
                        />
                      </div>

                      <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px]">
                        <span className="text-slate-500 truncate" title={spec.description}>
                          {spec.selected_by_race_xgb ? 'Selected feature · ' : ''}
                          {spec.dataset_stats
                            ? `WDBC median ${spec.dataset_stats.median.toPrecision(4)}`
                            : spec.description}
                        </span>
                        {errMsg && (
                          <span className="text-rose-400 font-medium whitespace-nowrap shrink-0">
                            {errMsg}
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {submitError && (
              <div
                role="alert"
                className="rounded-lg bg-rose-950/40 border border-rose-500/40 px-4 py-3 text-xs text-rose-200 flex items-start gap-2.5"
              >
                <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{submitError}</span>
              </div>
            )}

            <div className="pt-2 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80">
              <p className="text-xs text-slate-400 flex items-center gap-1.5">
                <Info className="h-3.5 w-3.5 text-cyan-400 shrink-0" aria-hidden="true" />
                <span>Default WDBC values are pre-loaded. Adjust any measurement and click Predict Classification.</span>
              </p>

              <button
                type="submit"
                disabled={submitting || !featuresMeta}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 disabled:cursor-not-allowed text-slate-950 font-semibold text-sm transition-colors whitespace-nowrap shrink-0 min-h-[42px]"
              >
                {submitting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    <span>Running RACE-XGB...</span>
                  </>
                ) : (
                  <>
                    <Send className="h-4 w-4" aria-hidden="true" />
                    <span>Predict Classification</span>
                  </>
                )}
              </button>
            </div>
          </div>
        </form>

        {/* Right: Prediction Result & Similar-Case Evidence */}
        <div className="xl:col-span-5 space-y-5">
          <AnimatePresence mode="wait">
            {!result ? (
              <motion.div
                key="empty-result"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-8 text-center space-y-3"
              >
                <BrainCircuit className="h-10 w-10 text-cyan-500/50 mx-auto" aria-hidden="true" />
                <h2 className="font-display text-lg font-semibold text-slate-200">
                  Awaiting Tumour Measurements
                </h2>
                <p className="text-sm text-slate-400 max-w-sm mx-auto leading-relaxed">
                  Enter all 30 measurements or select a real WDBC reference sample above, then submit to compute RACE-XGB probability, Mondrian conformal set, and SHAP explanations.
                </p>
              </motion.div>
            ) : (
              <motion.div
                key={`${result.predicted_class}-${result.malignant_probability}`}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.28, ease: [0.16, 1, 0.3, 1] }}
                className="space-y-5"
              >
                {(() => {
                  const st = renderStatusStyle(result.predicted_class);
                  const StatusIcon = st.icon;
                  const probPct = result.malignant_probability * 100;
                  const thrPct = result.threshold * 100;
                  return (
                    <div className={`rounded-xl border ${st.border} bg-[#0D121C] p-6 space-y-5`}>
                      <div className={`rounded-lg ${st.bg} border ${st.border} p-4 flex items-start gap-3`}>
                        <StatusIcon className={`h-6 w-6 ${st.text} shrink-0 mt-0.5`} aria-hidden="true" />
                        <div>
                          <p className="text-xs text-slate-300">Conformal Decision Outcome</p>
                          <h2 className={`mt-0.5 font-display text-xl font-bold tracking-tight ${st.text}`}>
                            {result.predicted_class}
                          </h2>
                          <p className="mt-1 text-xs text-slate-300 leading-relaxed">
                            {result.abstention_reason}
                          </p>
                        </div>
                      </div>

                      {/* Probability Bar with Threshold */}
                      <div className="space-y-2">
                        <div className="flex items-baseline justify-between text-xs">
                          <span className="text-slate-400">Malignant Probability (LRC-Boost)</span>
                          <span className="font-mono tabular-nums text-base font-semibold text-slate-50">
                            {probPct.toFixed(2)}%
                          </span>
                        </div>
                        <div className="relative h-3 rounded-full bg-slate-800 overflow-hidden">
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${Math.min(100, Math.max(0, probPct))}%` }}
                            transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
                            className={`h-full ${st.bar}`}
                          />
                          <div
                            title={`Operating threshold: ${thrPct.toFixed(1)}%`}
                            style={{ left: `${Math.min(99, Math.max(1, thrPct))}%` }}
                            className="absolute top-0 bottom-0 w-0.5 bg-slate-100"
                          />
                        </div>
                        <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-400">
                          <span>0% Benign</span>
                          <span>Threshold: {thrPct.toFixed(1)}%</span>
                          <span>100% Malignant</span>
                        </div>
                      </div>

                      {/* Conformal Metadata Grid */}
                      <div className="grid grid-cols-2 gap-3 pt-2 border-t border-slate-800/80 text-xs">
                        <div className="bg-[#090D16] border border-slate-800/80 rounded-lg p-3">
                          <p className="text-slate-400">Conformal Prediction Set</p>
                          <p className="mt-1 font-mono font-semibold text-slate-100">
                            {result.conformal_set.length > 0
                              ? `{ ${result.conformal_set.join(', ')} }`
                              : '{ Empty / OOD }'}
                          </p>
                        </div>

                        <div className="bg-[#090D16] border border-slate-800/80 rounded-lg p-3">
                          <p className="text-slate-400">Referral / Abstention</p>
                          <p className={`mt-1 font-semibold ${result.abstained ? 'text-amber-300' : 'text-teal-300'}`}>
                            {result.abstained ? 'Abstained — Refer' : 'Accepted (Singleton)'}
                          </p>
                        </div>

                        <div className="bg-[#090D16] border border-slate-800/80 rounded-lg p-3">
                          <p className="text-slate-400">Mondrian p-values (B / M)</p>
                          <p className="mt-1 font-mono tabular-nums text-slate-200">
                            {result.p_value_benign.toFixed(3)} / {result.p_value_malignant.toFixed(3)}
                          </p>
                        </div>

                        <div className="bg-[#090D16] border border-slate-800/80 rounded-lg p-3">
                          <p className="text-slate-400">Model & Training Date</p>
                          <p className="mt-1 font-mono text-slate-200 truncate" title={result.trained_at}>
                            {result.model_version} · {result.trained_at.slice(0, 10)}
                          </p>
                        </div>
                      </div>

                      {/* Top SHAP Drivers Preview + Link */}
                      <div className="pt-2 border-t border-slate-800/80 space-y-2.5">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-medium text-slate-300">
                            Top SHAP Drivers (Log-Odds)
                          </span>
                          <button
                            type="button"
                            onClick={() => onNavigate('explain')}
                            className="inline-flex items-center gap-1 text-xs font-medium text-cyan-400 hover:text-cyan-300 transition-colors"
                          >
                            <span>Full SHAP Waterfall</span>
                            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                          </button>
                        </div>

                        <div className="space-y-1.5">
                          {result.shap.contributions.slice(0, 4).map((c) => (
                            <div
                              key={c.feature}
                              className="flex items-center justify-between text-xs bg-[#090D16] border border-slate-800/70 rounded px-3 py-1.5"
                            >
                              <span className="font-mono text-slate-300 truncate mr-2">{c.feature}</span>
                              <span
                                className={`font-mono tabular-nums shrink-0 ${
                                  c.shap_margin >= 0 ? 'text-rose-400' : 'text-emerald-400'
                                }`}
                              >
                                {c.shap_margin >= 0 ? '+' : ''}
                                {c.shap_margin.toFixed(3)} ({c.direction})
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  );
                })()}

                {/* Leaf-Proximity Similar-Case Second Opinion */}
                <div
                  className={`rounded-xl bg-[#0D121C] border p-5 space-y-3.5 ${
                    result.abstained ? 'border-amber-500/45' : 'border-slate-800/80'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h3 className="font-display text-base font-semibold text-slate-100">
                        {result.abstained
                          ? 'Similar-Case Second Opinion (Referral Evidence)'
                          : 'Leaf-Proximity Reference Cases'}
                      </h3>
                      <p className="mt-0.5 text-xs text-slate-400">
                        Nearest WDBC cases ranked by XGBoost terminal leaf co-occurrence.
                      </p>
                    </div>
                  </div>

                  <div className="space-y-2.5">
                    {result.similar_cases.map((sc) => (
                      <div
                        key={sc.case_id}
                        className="rounded-lg bg-[#090D16] border border-slate-800/80 p-3 space-y-2"
                      >
                        <div className="flex items-center justify-between text-xs">
                          <div className="flex items-center gap-2">
                            <span className="font-mono font-semibold text-slate-100">{sc.case_id}</span>
                            <span className="text-slate-600">·</span>
                            <span
                              className={
                                sc.true_label === 'Malignant' ? 'text-rose-400 font-medium' : 'text-emerald-400 font-medium'
                              }
                            >
                              True: {sc.true_label}
                            </span>
                          </div>
                          <span className="font-mono tabular-nums text-cyan-300">
                            {(sc.leaf_similarity * 100).toFixed(1)}% leaf match
                          </span>
                        </div>

                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5 text-[11px] font-mono tabular-nums text-slate-400">
                          {sc.matching_features.map((mf) => (
                            <div key={mf.feature} className="truncate" title={`${mf.feature}: query ${mf.query_value} vs case ${mf.case_value}`}>
                              <span className="text-slate-500">{mf.feature.replace('_', ' ')}:</span>{' '}
                              <span className="text-slate-200">{mf.case_value.toPrecision(4)}</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}
