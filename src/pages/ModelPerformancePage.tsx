import { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { AlertTriangle, CheckCircle2 } from 'lucide-react';
import { api } from '../api/client';
import { AnimatedNumber } from '../components/AnimatedNumber';
import type {
  ComparisonResponse,
  ConfusionMatrixResponse,
  MetricsResponse,
  RocResponse,
  TrainingHistoryResponse,
} from '../types/oncovigil';

const MODEL_COLORS: Record<string, string> = {
  'RACE-XGB': '#06B6D4',
  'Default XGBoost': '#64748B',
  'Tuned XGBoost': '#38BDF8',
  'XGBoost (scale_pos_weight)': '#A855F7',
  'XGBoost (OOF Threshold Tuning)': '#F59E0B',
  'Logistic Regression': '#10B981',
  'Random Forest': '#EC4899',
  LightGBM: '#84CC16',
  CatBoost: '#F97316',
};

export function ModelPerformancePage() {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [comparison, setComparison] = useState<ComparisonResponse | null>(null);
  const [history, setHistory] = useState<TrainingHistoryResponse | null>(null);
  const [roc, setRoc] = useState<RocResponse | null>(null);
  const [cmData, setCmData] = useState<ConfusionMatrixResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedCmModel, setSelectedCmModel] = useState('RACE-XGB');
  const [rocVisibleModels, setRocVisibleModels] = useState<string[]>([
    'RACE-XGB',
    'Default XGBoost',
    'Logistic Regression',
    'LightGBM',
  ]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.all([
      api.getMetrics(),
      api.getModelComparison(),
      api.getTrainingHistory(),
      api.getModelRoc(),
      api.getConfusionMatrix(),
    ])
      .then(([m, comp, hist, r, cm]) => {
        if (!active) return;
        setMetrics(m);
        setComparison(comp);
        setHistory(hist);
        setRoc(r);
        setCmData(cm);
        setError(null);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Failed to load model evaluation artifacts.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const comparisonBarData = useMemo(() => {
    if (!comparison) return [];
    return comparison.models.map((m) => ({
      name: m.model.replace('XGBoost ', 'XGB '),
      fullName: m.model,
      Recall: Number((m.metrics.recall.mean * 100).toFixed(2)),
      Specificity: Number((m.metrics.specificity.mean * 100).toFixed(2)),
      F2: Number((m.metrics.f2_score.mean * 100).toFixed(2)),
      ROC_AUC: Number((m.metrics.roc_auc.mean * 100).toFixed(2)),
    }));
  }, [comparison]);

  const recallSpecScatterData = useMemo(() => {
    if (!comparison) return [];
    return comparison.models.map((m) => ({
      model: m.model,
      specificity: Number((m.metrics.specificity.mean * 100).toFixed(2)),
      recall: Number((m.metrics.recall.mean * 100).toFixed(2)),
      rocAuc: Number((m.metrics.roc_auc.mean * 100).toFixed(2)),
    }));
  }, [comparison]);

  // Interpolate ROC curves onto common FPR grid for crisp multi-series Recharts rendering
  const rocSeriesGrid = useMemo(() => {
    if (!roc) return [];
    const gridFpr = Array.from({ length: 41 }, (_, i) => Number((i / 40).toFixed(3)));
    return gridFpr.map((fprTarget) => {
      const point: Record<string, number> = { fpr: fprTarget, diagonal: fprTarget };
      for (const mName of rocVisibleModels) {
        const curve = roc.roc_curves[mName];
        if (!curve || curve.length === 0) continue;
        // Find rightmost point with fpr <= fprTarget or linear interpolation
        let tprVal = curve[curve.length - 1].tpr;
        for (let i = 0; i < curve.length; i += 1) {
          if (curve[i].fpr >= fprTarget) {
            if (i === 0) {
              tprVal = curve[0].tpr;
            } else {
              const prev = curve[i - 1];
              const curr = curve[i];
              const span = curr.fpr - prev.fpr;
              const t = span > 1e-9 ? (fprTarget - prev.fpr) / span : 0;
              tprVal = prev.tpr + t * (curr.tpr - prev.tpr);
            }
            break;
          }
        }
        point[mName] = Number(tprVal.toFixed(4));
      }
      return point;
    });
  }, [roc, rocVisibleModels]);

  const calibrationGrid = useMemo(() => {
    if (!roc) return [];
    const raceCal = roc.calibration_curves['RACE-XGB'] ?? [];
    const defCal = roc.calibration_curves['Default XGBoost'] ?? [];
    const lrCal = roc.calibration_curves['Logistic Regression'] ?? [];
    const maxLen = Math.max(raceCal.length, defCal.length, lrCal.length);
    const rows = [];
    for (let i = 0; i < maxLen; i += 1) {
      const ref = raceCal[i] ?? defCal[i] ?? lrCal[i];
      rows.push({
        prob: Number((ref?.mean_predicted_prob ?? (i + 0.5) / maxLen).toFixed(3)),
        perfect: Number((ref?.mean_predicted_prob ?? (i + 0.5) / maxLen).toFixed(3)),
        'RACE-XGB': raceCal[i] ? Number(raceCal[i].fraction_of_positives.toFixed(3)) : undefined,
        'Default XGBoost': defCal[i] ? Number(defCal[i].fraction_of_positives.toFixed(3)) : undefined,
        'Logistic Regression': lrCal[i] ? Number(lrCal[i].fraction_of_positives.toFixed(3)) : undefined,
      });
    }
    return rows;
  }, [roc]);

  const activeBinaryCm = useMemo(() => {
    if (!cmData) return null;
    return cmData.models.find((m) => m.model === selectedCmModel)?.confusion_matrix ?? cmData.race_xgb_binary;
  }, [cmData, selectedCmModel]);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="h-10 w-80 bg-slate-800/60 rounded animate-pulse" />
        <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
          {Array.from({ length: 9 }).map((_, i) => (
            <div key={i} className="h-24 bg-[#0D121C] border border-slate-800/80 rounded-xl animate-pulse" />
          ))}
        </div>
      </div>
    );
  }

  if (error || !metrics || !comparison || !history || !roc || !cmData) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-950/20 p-6 text-sm text-rose-200 flex items-center gap-3">
        <AlertTriangle className="h-5 w-5 text-rose-400 shrink-0" aria-hidden="true" />
        <span>{error ?? 'Model performance artifacts unavailable.'}</span>
      </div>
    );
  }

  const rm = metrics.race_xgb_summary.metrics;
  const kpiCards = [
    { label: 'Accuracy', val: rm.accuracy.mean * 100, suffix: '%', ci: rm.accuracy.ci95_half * 100 },
    { label: 'Precision', val: rm.precision.mean * 100, suffix: '%', ci: rm.precision.ci95_half * 100 },
    { label: 'Recall / Sensitivity', val: rm.recall.mean * 100, suffix: '%', ci: rm.recall.ci95_half * 100 },
    { label: 'Specificity', val: rm.specificity.mean * 100, suffix: '%', ci: rm.specificity.ci95_half * 100 },
    { label: 'F1-Score', val: rm.f1_score.mean * 100, suffix: '%', ci: rm.f1_score.ci95_half * 100 },
    { label: 'F2-Score', val: rm.f2_score.mean * 100, suffix: '%', ci: rm.f2_score.ci95_half * 100 },
    { label: 'ROC-AUC', val: rm.roc_auc.mean * 100, suffix: '%', ci: rm.roc_auc.ci95_half * 100 },
    { label: 'Brier Score', val: rm.brier_score.mean, suffix: '', ci: rm.brier_score.ci95_half, decimals: 4 },
    { label: 'Abstention Rate', val: rm.abstention_rate.mean * 100, suffix: '%', ci: rm.abstention_rate.ci95_half * 100 },
  ];

  const toggleRocModel = (name: string) => {
    setRocVisibleModels((prev) =>
      prev.includes(name) ? (prev.length > 1 ? prev.filter((m) => m !== name) : prev) : [...prev, name],
    );
  };

  return (
    <div className="space-y-8 pb-8">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-slate-800/80 pb-5">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-50">
            Model Performance & Validation Analytics
          </h1>
          <p className="mt-1.5 text-sm text-slate-400">
            {metrics.evaluation_protocol} · Seed {metrics.random_seed} · Completed experimental artifacts only.
          </p>
        </div>
        <div className="text-xs font-mono text-teal-300 flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{metrics.model_version} · Trained {metrics.trained_at.slice(0, 10)}</span>
        </div>
      </div>

      {/* 9 Core Metrics + Selective Summary */}
      <section className="space-y-4">
        <div className="grid grid-cols-1 sm:grid-cols-3 lg:grid-cols-5 gap-3.5">
          {kpiCards.map((k) => (
            <div key={k.label} className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-4">
              <p className="text-xs text-slate-400">{k.label}</p>
              <div className="mt-1.5 text-xl font-semibold text-slate-50">
                <AnimatedNumber value={k.val} decimals={k.decimals ?? 2} suffix={k.suffix} />
              </div>
              <p className="mt-1 text-[11px] font-mono tabular-nums text-slate-400">
                ± {k.ci.toFixed(k.decimals ?? 2)}
                {k.suffix} (95% CI)
              </p>
            </div>
          ))}

          <div className="rounded-xl bg-[#0D121C] border border-cyan-500/30 p-4">
            <p className="text-xs text-cyan-300">Selective Accepted Recall</p>
            <div className="mt-1.5 text-xl font-semibold text-slate-50">
              <AnimatedNumber value={metrics.race_xgb_selective.accepted_recall * 100} decimals={2} suffix="%" />
            </div>
            <p className="mt-1 text-[11px] font-mono tabular-nums text-slate-400">
              Acc {(metrics.race_xgb_selective.accepted_accuracy * 100).toFixed(1)}% · Spec {(metrics.race_xgb_selective.accepted_specificity * 100).toFixed(1)}%
            </p>
          </div>
        </div>
      </section>

      {/* Chart 1 (Confusion Matrices) & Chart 2 (ROC Curve) */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Confusion Matrices */}
        <div className="xl:col-span-5 rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-lg font-semibold text-slate-100">
                1. Confusion Matrix
              </h2>
              <p className="text-xs text-slate-400">Out-of-fold binary matrix & RACE-XGB 3-way conformal referrals</p>
            </div>
            <select
              aria-label="Select model confusion matrix"
              value={selectedCmModel}
              onChange={(e) => setSelectedCmModel(e.target.value)}
              className="bg-[#121826] border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-slate-100"
            >
              {cmData.models.map((m) => (
                <option key={m.model} value={m.model}>
                  {m.model}
                </option>
              ))}
            </select>
          </div>

          {activeBinaryCm && (
            <div className="grid grid-cols-2 gap-2.5 text-center">
              <div className="rounded-lg bg-emerald-500/10 border border-emerald-500/30 p-4">
                <p className="text-[11px] text-slate-400">True Benign / Pred Benign (TN)</p>
                <p className="mt-1 font-mono tabular-nums text-2xl font-bold text-emerald-300">
                  {activeBinaryCm.tn}
                </p>
              </div>
              <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 p-4">
                <p className="text-[11px] text-slate-400">True Benign / Pred Malignant (FP)</p>
                <p className="mt-1 font-mono tabular-nums text-2xl font-bold text-amber-300">
                  {activeBinaryCm.fp}
                </p>
              </div>
              <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 p-4">
                <p className="text-[11px] text-slate-400">True Malignant / Pred Benign (FN)</p>
                <p className="mt-1 font-mono tabular-nums text-2xl font-bold text-rose-300">
                  {activeBinaryCm.fn}
                </p>
              </div>
              <div className="rounded-lg bg-cyan-500/10 border border-cyan-500/30 p-4">
                <p className="text-[11px] text-slate-400">True Malignant / Pred Malignant (TP)</p>
                <p className="mt-1 font-mono tabular-nums text-2xl font-bold text-cyan-300">
                  {activeBinaryCm.tp}
                </p>
              </div>
            </div>
          )}

          {/* 3-way RACE-XGB conformal breakdown */}
          <div className="pt-3 border-t border-slate-800/80 space-y-2">
            <h3 className="text-xs font-semibold text-slate-300">
              RACE-XGB Conformal 3-Way Breakdown (1,707 Fold-Evaluations)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="text-slate-400 border-b border-slate-800">
                    <th className="py-1.5 pr-3">True Class</th>
                    <th className="py-1.5 pr-3 text-right">Benign</th>
                    <th className="py-1.5 pr-3 text-right">Malignant</th>
                    <th className="py-1.5 text-right text-amber-300">Referred (Uncertain)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                  <tr>
                    <td className="py-2 pr-3 font-sans text-emerald-300">Benign</td>
                    <td className="py-2 pr-3 text-right text-slate-200">{cmData.race_xgb_3way.true_benign.benign}</td>
                    <td className="py-2 pr-3 text-right text-slate-300">{cmData.race_xgb_3way.true_benign.malignant}</td>
                    <td className="py-2 text-right text-amber-300">{cmData.race_xgb_3way.true_benign.uncertain}</td>
                  </tr>
                  <tr>
                    <td className="py-2 pr-3 font-sans text-rose-300">Malignant</td>
                    <td className="py-2 pr-3 text-right text-rose-300">{cmData.race_xgb_3way.true_malignant.benign}</td>
                    <td className="py-2 pr-3 text-right text-slate-200">{cmData.race_xgb_3way.true_malignant.malignant}</td>
                    <td className="py-2 text-right text-amber-300">{cmData.race_xgb_3way.true_malignant.uncertain}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* ROC Curve */}
        <div className="xl:col-span-7 rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-lg font-semibold text-slate-100">
                2. Receiver Operating Characteristic (ROC) Curve
              </h2>
              <p className="text-xs text-slate-400">Aggregated out-of-fold discrimination curves across models</p>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {Object.keys(roc.roc_curves).map((mName) => {
              const active = rocVisibleModels.includes(mName);
              return (
                <button
                  key={mName}
                  type="button"
                  onClick={() => toggleRocModel(mName)}
                  className={`px-2.5 py-1 rounded text-[11px] font-medium border transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? 'bg-[#121826] text-slate-100 border-cyan-500/40'
                      : 'bg-transparent text-slate-500 border-slate-800 hover:text-slate-300'
                  }`}
                >
                  {mName}
                </button>
              );
            })}
          </div>

          <div className="h-[310px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocSeriesGrid} margin={{ top: 8, right: 16, bottom: 16, left: 0 }}>
                <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                <XAxis
                  dataKey="fpr"
                  type="number"
                  domain={[0, 1]}
                  stroke="#64748B"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                  label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -8, fill: '#94A3B8', fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  stroke="#64748B"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                  label={{ value: 'True Positive Rate', angle: -90, position: 'insideLeft', fill: '#94A3B8', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0A0E17',
                    borderColor: '#1E293B',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                <Line
                  type="monotone"
                  dataKey="diagonal"
                  name="Random Baseline"
                  stroke="#334155"
                  strokeDasharray="4 4"
                  dot={false}
                />
                {rocVisibleModels.map((mName) => (
                  <Line
                    key={mName}
                    type="monotone"
                    dataKey={mName}
                    stroke={MODEL_COLORS[mName] ?? '#38BDF8'}
                    strokeWidth={mName === 'RACE-XGB' ? 2.5 : 1.7}
                    dot={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Chart 3: Model Comparison Chart & Table */}
      <section className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-5">
        <div>
          <h2 className="font-display text-lg font-semibold text-slate-100">
            3. Nine-Model Benchmark Comparison
          </h2>
          <p className="text-xs text-slate-400">
            All 9 models evaluated on identical Repeated Stratified 5-Fold × 3 CV splits (15 folds).
          </p>
        </div>

        <div className="h-[320px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={comparisonBarData} margin={{ top: 10, right: 16, bottom: 28, left: 0 }}>
              <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="name"
                stroke="#64748B"
                tick={{ fill: '#CBD5E1', fontSize: 10 }}
                interval={0}
                angle={-15}
                textAnchor="end"
              />
              <YAxis domain={[80, 100]} stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0A0E17',
                  borderColor: '#1E293B',
                  borderRadius: '8px',
                  fontSize: '12px',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '12px' }} />
              <Bar dataKey="Recall" fill="#06B6D4" radius={[3, 3, 0, 0]} />
              <Bar dataKey="Specificity" fill="#14B8A6" radius={[3, 3, 0, 0]} />
              <Bar dataKey="F2" fill="#F59E0B" radius={[3, 3, 0, 0]} />
              <Bar dataKey="ROC_AUC" fill="#38BDF8" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="overflow-x-auto pt-2 border-t border-slate-800/80">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2.5 pr-4 font-medium">Model</th>
                <th className="py-2.5 pr-3 font-medium">Status</th>
                <th className="py-2.5 pr-3 font-medium text-right">Recall</th>
                <th className="py-2.5 pr-3 font-medium text-right">Specificity</th>
                <th className="py-2.5 pr-3 font-medium text-right">Precision</th>
                <th className="py-2.5 pr-3 font-medium text-right">F1</th>
                <th className="py-2.5 pr-3 font-medium text-right">F2</th>
                <th className="py-2.5 pr-3 font-medium text-right">ROC-AUC</th>
                <th className="py-2.5 pr-3 font-medium text-right">Brier</th>
                <th className="py-2.5 font-medium text-right">Abstention</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {comparison.models.map((m) => {
                const isRace = m.model === 'RACE-XGB';
                const available = m.status === 'completed';
                return (
                  <tr key={m.model} className={isRace ? 'bg-cyan-500/8' : 'hover:bg-slate-800/25'}>
                    <td className={`py-2.5 pr-4 font-medium ${isRace ? 'text-cyan-300' : 'text-slate-200'}`}>
                      {m.model}
                    </td>
                    <td className="py-2.5 pr-3 text-slate-400">
                      {available ? 'Completed CV' : 'Not available'}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-mono tabular-nums text-slate-100 font-semibold">
                      {available ? `${(m.metrics.recall.mean * 100).toFixed(2)}%` : 'Not available'}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-mono tabular-nums text-slate-300">
                      {available ? `${(m.metrics.specificity.mean * 100).toFixed(2)}%` : 'Not available'}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-mono tabular-nums text-slate-300">
                      {available ? `${(m.metrics.precision.mean * 100).toFixed(2)}%` : 'Not available'}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-mono tabular-nums text-slate-300">
                      {available ? `${(m.metrics.f1_score.mean * 100).toFixed(2)}%` : 'Not available'}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-mono tabular-nums text-slate-300">
                      {available ? `${(m.metrics.f2_score.mean * 100).toFixed(2)}%` : 'Not available'}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-mono tabular-nums text-slate-300">
                      {available ? `${(m.metrics.roc_auc.mean * 100).toFixed(2)}%` : 'Not available'}
                    </td>
                    <td className="py-2.5 pr-3 text-right font-mono tabular-nums text-slate-400">
                      {available ? m.metrics.brier_score.mean.toFixed(4) : 'Not available'}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-amber-300">
                      {available ? `${(m.metrics.abstention_rate.mean * 100).toFixed(2)}%` : 'Not available'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Chart 4 (LRC-Boost Training Curve) & Chart 5 (Recall vs Specificity) */}
      <section className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-100">
              4. LRC-Boost Training Curve (Recall & Dual Weight)
            </h2>
            <p className="text-xs text-slate-400">
              Round-by-round validation recall convergence against target ({(history.recall_target * 100).toFixed(0)}%) and adaptive malignant weight w_pos.
            </p>
          </div>
          <div className="h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history.history} margin={{ top: 8, right: 16, bottom: 16, left: 0 }}>
                <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                <XAxis
                  dataKey="round"
                  stroke="#64748B"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                  label={{ value: 'Boosting Round', position: 'insideBottom', offset: -8, fill: '#94A3B8', fontSize: 11 }}
                />
                <YAxis
                  yAxisId="left"
                  domain={[0.7, 1.02]}
                  stroke="#06B6D4"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  stroke="#F59E0B"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0A0E17',
                    borderColor: '#1E293B',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                <ReferenceLine
                  yAxisId="left"
                  y={history.recall_target}
                  stroke="#10B981"
                  strokeDasharray="4 4"
                />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="val_recall"
                  name="Val Recall"
                  stroke="#06B6D4"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="val_specificity"
                  name="Val Specificity"
                  stroke="#14B8A6"
                  strokeWidth={1.6}
                  dot={false}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="pos_weight"
                  name="Dual Weight (w_pos)"
                  stroke="#F59E0B"
                  strokeWidth={1.8}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-100">
              5. Recall vs. Specificity Comparison
            </h2>
            <p className="text-xs text-slate-400">
              Sensitivity-specificity tradeoff across all 9 evaluated models (bubble size = ROC-AUC).
            </p>
          </div>
          <div className="h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 12, right: 20, bottom: 16, left: 0 }}>
                <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                <XAxis
                  type="number"
                  dataKey="specificity"
                  name="Specificity"
                  domain={[90, 100]}
                  unit="%"
                  stroke="#64748B"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                  label={{ value: 'Specificity (%)', position: 'insideBottom', offset: -8, fill: '#94A3B8', fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  dataKey="recall"
                  name="Recall"
                  domain={[90, 100]}
                  unit="%"
                  stroke="#64748B"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                  label={{ value: 'Recall (%)', angle: -90, position: 'insideLeft', fill: '#94A3B8', fontSize: 11 }}
                />
                <ZAxis type="number" dataKey="rocAuc" range={[90, 260]} />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  contentStyle={{
                    backgroundColor: '#0A0E17',
                    borderColor: '#1E293B',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                  formatter={(value: unknown, name: unknown) => [`${value}%`, String(name)]}
                  labelFormatter={(_, payload) => payload?.[0]?.payload?.model ?? ''}
                />
                <Scatter name="Models" data={recallSpecScatterData} fill="#06B6D4" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Chart 6 (Coverage vs Abstention) & Chart 7 (Calibration / Reliability) */}
      <section className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-100">
              6. Coverage vs. Abstention Plot
            </h2>
            <p className="text-xs text-slate-400">
              Empirical conformal set coverage, abstention rate, and accepted-case accuracy across significance levels alpha.
            </p>
          </div>
          <div className="h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={roc.coverage_abstention_sweep} margin={{ top: 8, right: 16, bottom: 16, left: 0 }}>
                <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                <XAxis
                  dataKey="alpha"
                  stroke="#64748B"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                  label={{ value: 'Significance Level (alpha)', position: 'insideBottom', offset: -8, fill: '#94A3B8', fontSize: 11 }}
                />
                <YAxis domain={[0, 1.02]} stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0A0E17',
                    borderColor: '#1E293B',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                <Line
                  type="monotone"
                  dataKey="empirical_coverage"
                  name="Empirical Coverage"
                  stroke="#06B6D4"
                  strokeWidth={2.2}
                />
                <Line
                  type="monotone"
                  dataKey="target_coverage"
                  name="Target (1 - alpha)"
                  stroke="#64748B"
                  strokeDasharray="4 4"
                />
                <Line
                  type="monotone"
                  dataKey="abstention_rate"
                  name="Abstention Rate"
                  stroke="#F59E0B"
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="accepted_accuracy"
                  name="Accepted Accuracy"
                  stroke="#10B981"
                  strokeWidth={1.8}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-100">
              7. Calibration / Reliability Curve
            </h2>
            <p className="text-xs text-slate-400">
              Predicted malignant probability versus empirical malignant frequency across probability bins.
            </p>
          </div>
          <div className="h-[300px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={calibrationGrid} margin={{ top: 8, right: 16, bottom: 16, left: 0 }}>
                <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                <XAxis
                  dataKey="prob"
                  type="number"
                  domain={[0, 1]}
                  stroke="#64748B"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                  label={{ value: 'Mean Predicted Probability', position: 'insideBottom', offset: -8, fill: '#94A3B8', fontSize: 11 }}
                />
                <YAxis
                  domain={[0, 1]}
                  stroke="#64748B"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                  label={{ value: 'Observed Positive Fraction', angle: -90, position: 'insideLeft', fill: '#94A3B8', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0A0E17',
                    borderColor: '#1E293B',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                <Line
                  type="monotone"
                  dataKey="perfect"
                  name="Perfect Calibration"
                  stroke="#475569"
                  strokeDasharray="4 4"
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="RACE-XGB"
                  stroke="#06B6D4"
                  strokeWidth={2.3}
                />
                <Line
                  type="monotone"
                  dataKey="Default XGBoost"
                  stroke="#F59E0B"
                  strokeWidth={1.7}
                />
                <Line
                  type="monotone"
                  dataKey="Logistic Regression"
                  stroke="#10B981"
                  strokeWidth={1.7}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>
    </div>
  );
}
