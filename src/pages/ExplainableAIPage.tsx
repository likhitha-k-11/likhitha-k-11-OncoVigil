import { useEffect, useMemo, useState } from 'react';
import { motion } from 'motion/react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle, BrainCircuit, CheckCircle2, ShieldAlert } from 'lucide-react';
import type { Data, Layout } from 'plotly.js-dist-min';
import { api } from '../api/client';
import { PlotlyChart } from '../components/PlotlyChart';
import type {
  GlobalExplainResponse,
  PredictionResponse,
  SampleExplanationEntry,
} from '../types/oncovigil';

interface ExplainableAIPageProps {
  latestPrediction: PredictionResponse | null;
  latestPredictionLabel: string | null;
}

export function ExplainableAIPage({
  latestPrediction,
  latestPredictionLabel,
}: ExplainableAIPageProps) {
  const [data, setData] = useState<GlobalExplainResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedCaseKey, setSelectedCaseKey] = useState<string>('live');
  const [stabilityFilter, setStabilityFilter] = useState<'all' | 'selected' | 'pruned'>('all');

  useEffect(() => {
    let active = true;
    setLoading(true);
    api
      .getGlobalExplain()
      .then((res) => {
        if (!active) return;
        setData(res);
        setError(null);
        if (!latestPrediction && res.sample_explanations.length > 0) {
          setSelectedCaseKey(res.sample_explanations[0].case_id);
        }
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Failed to load SHAP explanations');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (latestPrediction) {
      setSelectedCaseKey('live');
    }
  }, [latestPrediction]);

  const activeCase: SampleExplanationEntry | null = useMemo(() => {
    if (selectedCaseKey === 'live' && latestPrediction) {
      return {
        case_id: latestPredictionLabel || 'Live Input',
        true_label: latestPrediction.malignant_probability >= 0.5 ? 'Malignant' : 'Benign',
        predicted_class: latestPrediction.predicted_class,
        abstained: latestPrediction.abstained,
        conformal_set: latestPrediction.conformal_set,
        malignant_probability: latestPrediction.malignant_probability,
        threshold: latestPrediction.threshold,
        shap: latestPrediction.shap,
        similar_cases: latestPrediction.similar_cases,
      };
    }
    if (!data) return null;
    return (
      data.sample_explanations.find((s) => s.case_id === selectedCaseKey) ??
      data.sample_explanations[0] ??
      null
    );
  }, [selectedCaseKey, latestPrediction, latestPredictionLabel, data]);

  const globalTop15 = useMemo(() => {
    if (!data) return [];
    return [...data.global_importance]
      .slice(0, 15)
      .reverse()
      .map((item) => ({
        ...item,
        shortName: item.feature,
      }));
  }, [data]);

  const beeswarmTraces: Data[] = useMemo(() => {
    if (!data) return [];
    const orderedFeatures = [...data.global_importance].slice(0, 15).map((g) => g.feature).reverse();
    const yIndexMap = new Map(orderedFeatures.map((f, idx) => [f, idx]));

    const points = data.beeswarm_points.filter((p) => yIndexMap.has(p.feature));
    // Deterministic slight jitter by case_id hash for readability
    const yVals = points.map((p, i) => {
      const base = yIndexMap.get(p.feature) ?? 0;
      const jitter = (((i * 37) % 19) - 9) * 0.022;
      return base + jitter;
    });

    return [
      {
        type: 'scatter',
        mode: 'markers',
        x: points.map((p) => p.shap_value),
        y: yVals,
        text: points.map(
          (p) =>
            `${p.feature}<br>Case: ${p.case_id} (${p.true_label})<br>Value: ${p.feature_value.toPrecision(4)}<br>SHAP: ${p.shap_value.toFixed(4)}`,
        ),
        hoverinfo: 'text',
        marker: {
          size: 6,
          opacity: 0.78,
          color: points.map((p) => p.normalized_value),
          colorscale: [
            [0, '#06B6D4'],
            [0.5, '#94A3B8'],
            [1, '#F43F5E'],
          ],
          colorbar: {
            title: { text: 'Feature Value', side: 'right' },
            tickvals: [0, 1],
            ticktext: ['Low', 'High'],
            thickness: 12,
            len: 0.7,
          },
        },
      },
    ];
  }, [data]);

  const beeswarmLayout: Partial<Layout> = useMemo(() => {
    if (!data) return {};
    const orderedFeatures = [...data.global_importance].slice(0, 15).map((g) => g.feature).reverse();
    return {
      height: 460,
      margin: { t: 20, r: 75, b: 48, l: 175 },
      xaxis: {
        title: { text: 'SHAP Value (Impact on Malignant Log-Odds)' },
        zeroline: true,
        zerolinecolor: '#475569',
        gridcolor: '#1E293B',
      },
      yaxis: {
        tickmode: 'array',
        tickvals: orderedFeatures.map((_, i) => i),
        ticktext: orderedFeatures,
        gridcolor: '#1E293B',
      },
    };
  }, [data]);

  const waterfallData: Data[] = useMemo(() => {
    if (!activeCase) return [];
    const topContribs = activeCase.shap.contributions.slice(0, 10);
    const otherSum = activeCase.shap.contributions
      .slice(10)
      .reduce((acc, c) => acc + c.shap_margin, 0);

    const labels = [
      'Base Margin',
      ...topContribs.map((c) => `${c.feature} (${c.feature_value.toPrecision(3)})`),
      ...(activeCase.shap.contributions.length > 10 ? ['Remaining 5 Features'] : []),
      'Final Log-Odds',
    ];
    const measures = [
      'absolute',
      ...topContribs.map(() => 'relative'),
      ...(activeCase.shap.contributions.length > 10 ? ['relative'] : []),
      'total',
    ];
    const values = [
      activeCase.shap.base_margin,
      ...topContribs.map((c) => c.shap_margin),
      ...(activeCase.shap.contributions.length > 10 ? [otherSum] : []),
      activeCase.shap.raw_margin,
    ];

    return [
      {
        type: 'waterfall',
        orientation: 'v',
        measure: measures,
        x: labels,
        y: values,
        connector: { line: { color: '#334155', width: 1 } },
        increasing: { marker: { color: '#F43F5E' } },
        decreasing: { marker: { color: '#10B981' } },
        totals: { marker: { color: '#06B6D4' } },
        textposition: 'outside',
        text: values.map((v) => v.toFixed(2)),
      } as unknown as Data,
    ];
  }, [activeCase]);

  const waterfallLayout: Partial<Layout> = useMemo(
    () => ({
      height: 400,
      margin: { t: 24, r: 20, b: 120, l: 64 },
      xaxis: { tickangle: -32, gridcolor: '#1E293B' },
      yaxis: { title: { text: 'Log-Odds Contribution' }, gridcolor: '#1E293B', zerolinecolor: '#475569' },
      showlegend: false,
    }),
    [],
  );

  const filteredStability = useMemo(() => {
    if (!data) return [];
    return data.stability_report.filter((r) => {
      if (stabilityFilter === 'selected') return r.selected;
      if (stabilityFilter === 'pruned') return !r.selected;
      return true;
    });
  }, [data, stabilityFilter]);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="h-10 w-72 bg-slate-800/60 rounded animate-pulse" />
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="h-96 bg-[#0D121C] border border-slate-800/80 rounded-xl animate-pulse" />
          <div className="h-96 bg-[#0D121C] border border-slate-800/80 rounded-xl animate-pulse" />
        </div>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-950/20 p-6 text-sm text-rose-200 flex items-center gap-3">
        <AlertTriangle className="h-5 w-5 text-rose-400 shrink-0" aria-hidden="true" />
        <span>{error ?? 'Explainability artifacts unavailable.'}</span>
      </div>
    );
  }

  return (
    <div className="space-y-8 pb-8">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-slate-800/80 pb-5">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-50">
            Explainable AI & SHAP Attribution
          </h1>
          <p className="mt-1.5 text-sm text-slate-400 max-w-2xl">
            Global TreeSHAP feature importance, bootstrap selection stability across 30 WDBC biomarkers, and individual waterfall decomposition.
          </p>
        </div>
        <span className="text-xs font-mono text-slate-400">
          {data.model_version} · {data.selected_features.length} Selected Features
        </span>
      </div>

      {/* Global Importance + SHAP Summary Beeswarm */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          className="xl:col-span-5 rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-4"
        >
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-100">
              Global Top 15 Feature Importance
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Mean absolute TreeSHAP contribution across all 569 WDBC observations.
            </p>
          </div>

          <div className="h-[440px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={globalTop15}
                layout="vertical"
                margin={{ top: 6, right: 20, bottom: 6, left: 20 }}
              >
                <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" horizontal={false} />
                <XAxis
                  type="number"
                  stroke="#64748B"
                  tick={{ fill: '#94A3B8', fontSize: 11 }}
                />
                <YAxis
                  type="category"
                  dataKey="shortName"
                  width={145}
                  stroke="#64748B"
                  tick={{ fill: '#CBD5E1', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0A0E17',
                    borderColor: '#1E293B',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                  formatter={(value: unknown) => [Number(value).toFixed(4), 'Mean |SHAP|']}
                />
                <Bar dataKey="mean_abs_shap" radius={[0, 4, 4, 0]}>
                  {globalTop15.map((entry, idx) => (
                    <Cell
                      key={entry.feature}
                      fill={idx >= globalTop15.length - 5 ? '#06B6D4' : '#14B8A6'}
                      fillOpacity={0.85}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.05 }}
          className="xl:col-span-7 rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-3"
        >
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-100">
              SHAP Summary Beeswarm Distribution
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Directional log-odds impact colored by feature magnitude (Cyan = Low, Rose = High) across 120 stratified samples.
            </p>
          </div>
          <PlotlyChart data={beeswarmTraces} layout={beeswarmLayout} />
        </motion.div>
      </section>

      {/* Individual Prediction Explanation */}
      <section className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-6 space-y-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800/80 pb-4">
          <div className="flex items-center gap-2.5">
            <BrainCircuit className="h-5 w-5 text-cyan-400 shrink-0" aria-hidden="true" />
            <div>
              <h2 className="font-display text-lg font-semibold text-slate-100">
                Individual Prediction Waterfall & Directional Drivers
              </h2>
              <p className="text-xs text-slate-400">
                Inspect your latest live prediction or any pre-evaluated WDBC reference case.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <label htmlFor="explain-case-select" className="text-xs text-slate-400 whitespace-nowrap">
              Inspect Case:
            </label>
            <select
              id="explain-case-select"
              value={selectedCaseKey}
              onChange={(e) => setSelectedCaseKey(e.target.value)}
              className="bg-[#121826] border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-cyan-400 min-h-[40px]"
            >
              {latestPrediction && (
                <option value="live">
                  Latest Prediction ({latestPredictionLabel || 'Custom'}) · {latestPrediction.predicted_class}
                </option>
              )}
              {data.sample_explanations.map((sc) => (
                <option key={sc.case_id} value={sc.case_id}>
                  {sc.case_id} · True: {sc.true_label} · Pred: {sc.predicted_class}
                </option>
              ))}
            </select>
          </div>
        </div>

        {activeCase && (
          <div className="space-y-6">
            {/* Case Summary Strip */}
            <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
              <div className="bg-[#090D16] border border-slate-800/80 rounded-lg p-3.5">
                <p className="text-xs text-slate-400">Case Identifier</p>
                <p className="mt-1 font-mono font-semibold text-slate-100">{activeCase.case_id}</p>
              </div>
              <div className="bg-[#090D16] border border-slate-800/80 rounded-lg p-3.5">
                <p className="text-xs text-slate-400">RACE-XGB Decision</p>
                <p
                  className={`mt-1 text-xs font-semibold flex items-center gap-1.5 ${
                    activeCase.predicted_class === 'BENIGN'
                      ? 'text-emerald-400'
                      : activeCase.predicted_class === 'MALIGNANT'
                        ? 'text-rose-400'
                        : 'text-amber-400'
                  }`}
                >
                  {activeCase.predicted_class === 'BENIGN' ? (
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  ) : activeCase.abstained ? (
                    <ShieldAlert className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  ) : (
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  )}
                  <span className="truncate">{activeCase.predicted_class}</span>
                </p>
              </div>
              <div className="bg-[#090D16] border border-slate-800/80 rounded-lg p-3.5">
                <p className="text-xs text-slate-400">Malignant Probability</p>
                <p className="mt-1 font-mono tabular-nums font-semibold text-slate-100">
                  {(activeCase.malignant_probability * 100).toFixed(2)}%
                </p>
              </div>
              <div className="bg-[#090D16] border border-slate-800/80 rounded-lg p-3.5">
                <p className="text-xs text-slate-400">Base Probability</p>
                <p className="mt-1 font-mono tabular-nums text-slate-200">
                  {(activeCase.shap.base_probability * 100).toFixed(2)}%
                </p>
              </div>
              <div className="bg-[#090D16] border border-slate-800/80 rounded-lg p-3.5">
                <p className="text-xs text-slate-400">Conformal Set</p>
                <p className="mt-1 font-mono text-slate-200">
                  {activeCase.conformal_set.length > 0
                    ? `{ ${activeCase.conformal_set.join(', ')} }`
                    : '{ Empty }'}
                </p>
              </div>
            </div>

            {/* Waterfall Chart */}
            <div className="rounded-lg bg-[#090D16] border border-slate-800/80 p-4">
              <h3 className="text-sm font-semibold text-slate-200 mb-2">
                SHAP Waterfall Decomposition (Log-Odds Margin Space)
              </h3>
              <PlotlyChart data={waterfallData} layout={waterfallLayout} />
            </div>

            {/* Benign vs Malignant Push Split */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <div className="rounded-lg bg-[#090D16] border border-slate-800/80 p-4 space-y-3">
                <h3 className="text-sm font-semibold text-emerald-300">
                  Features Pushing Toward Benign
                </h3>
                {activeCase.shap.pushing_benign.length === 0 ? (
                  <p className="text-xs text-slate-400">No features pushed negatively for this sample.</p>
                ) : (
                  <div className="space-y-2">
                    {activeCase.shap.pushing_benign.map((c) => (
                      <div
                        key={c.feature}
                        className="flex items-center justify-between text-xs border-b border-slate-800/60 pb-2 last:border-0 last:pb-0"
                      >
                        <div>
                          <span className="font-mono text-slate-200">{c.feature}</span>
                          <span className="ml-2 text-slate-500 font-mono tabular-nums">
                            val = {c.feature_value.toPrecision(4)}
                          </span>
                        </div>
                        <span className="font-mono tabular-nums text-emerald-400">
                          {c.shap_margin.toFixed(4)} ({(c.shap_probability * 100).toFixed(2)}%)
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="rounded-lg bg-[#090D16] border border-slate-800/80 p-4 space-y-3">
                <h3 className="text-sm font-semibold text-rose-300">
                  Features Pushing Toward Malignant
                </h3>
                {activeCase.shap.pushing_malignant.length === 0 ? (
                  <p className="text-xs text-slate-400">No features pushed positively for this sample.</p>
                ) : (
                  <div className="space-y-2">
                    {activeCase.shap.pushing_malignant.map((c) => (
                      <div
                        key={c.feature}
                        className="flex items-center justify-between text-xs border-b border-slate-800/60 pb-2 last:border-0 last:pb-0"
                      >
                        <div>
                          <span className="font-mono text-slate-200">{c.feature}</span>
                          <span className="ml-2 text-slate-500 font-mono tabular-nums">
                            val = {c.feature_value.toPrecision(4)}
                          </span>
                        </div>
                        <span className="font-mono tabular-nums text-rose-400">
                          +{c.shap_margin.toFixed(4)} (+{(c.shap_probability * 100).toFixed(2)}%)
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Similar-Case Leaf-Proximity Evidence */}
            <div className="rounded-lg bg-[#090D16] border border-slate-800/80 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-100">
                  Similar-Case Evidence (XGBoost Leaf Proximity)
                </h3>
                <span className="text-xs text-slate-400">Top 5 closest terminal leaf trajectories</span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 pr-4 font-medium">Case ID</th>
                      <th className="py-2 pr-4 font-medium">Reference Label</th>
                      <th className="py-2 pr-4 font-medium text-right">Leaf Similarity</th>
                      <th className="py-2 pr-4 font-medium text-right">Malignant Prob</th>
                      <th className="py-2 font-medium">Closest Morphometric Matches</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {activeCase.similar_cases.map((sc) => (
                      <tr key={sc.case_id} className="hover:bg-slate-800/25">
                        <td className="py-2.5 pr-4 font-mono text-slate-200">{sc.case_id}</td>
                        <td
                          className={`py-2.5 pr-4 font-medium ${
                            sc.true_label === 'Malignant' ? 'text-rose-400' : 'text-emerald-400'
                          }`}
                        >
                          {sc.true_label}
                        </td>
                        <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-cyan-300">
                          {(sc.leaf_similarity * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-300">
                          {(sc.model_probability * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 font-mono tabular-nums text-slate-400">
                          {sc.matching_features
                            .map((m) => `${m.feature}: ${m.case_value.toPrecision(3)}`)
                            .join(' · ')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* SHAP Feature Stability Across Bootstraps */}
      <section className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-100">
              Bootstrap SHAP Feature Stability Analysis (30 → 15 Features)
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Out-of-bag SHAP stability across 15 stratified bootstrap resamples used to prune redundant features.
            </p>
          </div>

          <div className="flex items-center gap-1 p-1 rounded-lg bg-[#070A10] border border-slate-800/80">
            {(['all', 'selected', 'pruned'] as const).map((f) => (
              <button
                key={f}
                type="button"
                onClick={() => setStabilityFilter(f)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium capitalize transition-colors ${
                  stabilityFilter === f
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                {f}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2.5 pr-3 font-medium">Rank</th>
                <th className="py-2.5 pr-4 font-medium">Feature</th>
                <th className="py-2.5 pr-4 font-medium">Status</th>
                <th className="py-2.5 pr-4 font-medium text-right">Mean Importance</th>
                <th className="py-2.5 pr-4 font-medium text-right">Std Importance</th>
                <th className="py-2.5 pr-4 font-medium text-right">Mean Rank</th>
                <th className="py-2.5 pr-4 font-medium text-right">Top-15 Freq</th>
                <th className="py-2.5 font-medium text-right">Stability Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {filteredStability.map((row) => (
                <tr key={row.feature} className="hover:bg-slate-800/25">
                  <td className="py-2 pr-3 font-mono tabular-nums text-slate-400">{row.rank}</td>
                  <td className="py-2 pr-4 font-mono text-slate-200">{row.feature}</td>
                  <td className="py-2 pr-4">
                    <span className={row.selected ? 'text-teal-400 font-medium' : 'text-slate-500'}>
                      {row.selected ? 'Selected (Top 15)' : 'Pruned'}
                    </span>
                  </td>
                  <td className="py-2 pr-4 text-right font-mono tabular-nums text-slate-200">
                    {(row.mean_importance * 100).toFixed(2)}%
                  </td>
                  <td className="py-2 pr-4 text-right font-mono tabular-nums text-slate-400">
                    {(row.std_importance * 100).toFixed(2)}%
                  </td>
                  <td className="py-2 pr-4 text-right font-mono tabular-nums text-slate-300">
                    {row.mean_rank.toFixed(1)}
                  </td>
                  <td className="py-2 pr-4 text-right font-mono tabular-nums text-cyan-300">
                    {(row.selection_frequency * 100).toFixed(0)}%
                  </td>
                  <td className="py-2 text-right font-mono tabular-nums text-slate-100 font-semibold">
                    {row.stability_score.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
