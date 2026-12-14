import { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle, Search } from 'lucide-react';
import type { Data, Layout } from 'plotly.js-dist-min';
import { api } from '../api/client';
import { AnimatedNumber } from '../components/AnimatedNumber';
import { PlotlyChart } from '../components/PlotlyChart';
import type {
  CorrelationResponse,
  DatasetDistributionsResponse,
  DatasetResponse,
  FeatureGroup,
} from '../types/oncovigil';

export function DatasetInsightsPage() {
  const [dataset, setDataset] = useState<DatasetResponse | null>(null);
  const [distData, setDistData] = useState<DatasetDistributionsResponse | null>(null);
  const [corrData, setCorrData] = useState<CorrelationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedFeature, setSelectedFeature] = useState<string>('radius_worst');
  const [groupFilter, setGroupFilter] = useState<FeatureGroup | 'all'>('all');
  const [searchQuery, setSearchQuery] = useState('');

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.all([
      api.getDataset(),
      api.getDatasetDistributions(),
      api.getDatasetCorrelation(),
    ])
      .then(([ds, dist, corr]) => {
        if (!active) return;
        setDataset(ds);
        setDistData(dist);
        setCorrData(corr);
        if (ds.selected_features.length > 0) {
          setSelectedFeature(ds.selected_features[0]);
        }
        setError(null);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Failed to load dataset insights.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const classDistData = useMemo(() => {
    if (!dataset) return [];
    return [
      {
        label: 'Benign',
        count: dataset.summary.benign_samples,
        pct: Number((dataset.summary.benign_ratio * 100).toFixed(1)),
        color: '#10B981',
      },
      {
        label: 'Malignant',
        count: dataset.summary.malignant_samples,
        pct: Number((dataset.summary.malignant_ratio * 100).toFixed(1)),
        color: '#F43F5E',
      },
    ];
  }, [dataset]);

  const activeFeatureStat = useMemo(() => {
    if (!dataset) return null;
    return dataset.feature_stats.find((f) => f.name === selectedFeature) ?? dataset.feature_stats[0];
  }, [dataset, selectedFeature]);

  const activeHistogram = useMemo(() => {
    if (!distData) return [];
    const bins = distData.distributions[selectedFeature] ?? [];
    return bins.map((b) => ({
      binLabel: b.bin_center.toPrecision(3),
      Benign: b.benign_count,
      Malignant: b.malignant_count,
    }));
  }, [distData, selectedFeature]);

  const selectionChartData = useMemo(() => {
    if (!distData) return [];
    return distData.feature_selection_report.slice(0, 20).map((r) => ({
      feature: r.feature,
      stability: Number(r.stability_score.toFixed(4)),
      freq: Number((r.selection_frequency * 100).toFixed(0)),
      selected: r.selected,
    }));
  }, [distData]);

  const correlationTraces: Data[] = useMemo(() => {
    if (!corrData) return [];
    return [
      {
        type: 'heatmap',
        z: corrData.matrix,
        x: corrData.features,
        y: corrData.features,
        zmin: -1,
        zmax: 1,
        colorscale: [
          [0, '#0284C7'],
          [0.5, '#0F172A'],
          [1, '#F43F5E'],
        ],
        hovertemplate: '%{x} vs %{y}<br>Pearson r = %{z:.3f}<extra></extra>',
      },
    ];
  }, [corrData]);

  const correlationLayout: Partial<Layout> = useMemo(
    () => ({
      height: 540,
      margin: { t: 20, r: 20, b: 130, l: 150 },
      xaxis: { tickangle: -45, tickfont: { size: 10 } },
      yaxis: { tickfont: { size: 10 }, autorange: 'reversed' },
    }),
    [],
  );

  const filteredStats = useMemo(() => {
    if (!dataset) return [];
    const q = searchQuery.trim().toLowerCase();
    return dataset.feature_stats.filter((f) => {
      if (groupFilter !== 'all' && f.group !== groupFilter) return false;
      if (q && !f.name.toLowerCase().includes(q) && !f.label.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [dataset, groupFilter, searchQuery]);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="h-10 w-72 bg-slate-800/60 rounded animate-pulse" />
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <div key={i} className="h-24 bg-[#0D121C] border border-slate-800/80 rounded-xl animate-pulse" />
          ))}
        </div>
      </div>
    );
  }

  if (error || !dataset || !distData || !corrData) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-950/20 p-6 text-sm text-rose-200 flex items-center gap-3">
        <AlertTriangle className="h-5 w-5 text-rose-400 shrink-0" aria-hidden="true" />
        <span>{error ?? 'Dataset insights unavailable.'}</span>
      </div>
    );
  }

  return (
    <div className="space-y-8 pb-8">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-slate-800/80 pb-5">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-50">
            WDBC Dataset Insights & Morphometry Explorer
          </h1>
          <p className="mt-1.5 text-sm text-slate-400">
            Read-only exploratory analysis of the Wisconsin Diagnostic Breast Cancer cohort (n = {dataset.summary.total_samples}).
          </p>
        </div>
        <span className="text-xs font-mono text-slate-400">
          Missing values: {dataset.summary.missing_values} · 30 numeric features
        </span>
      </div>

      {/* Summary KPIs */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5">
          <p className="text-xs text-slate-400">Total Samples</p>
          <div className="mt-1.5 text-2xl font-semibold text-slate-50">
            <AnimatedNumber value={dataset.summary.total_samples} decimals={0} />
          </div>
          <p className="mt-1 text-xs text-slate-400">Diagnostic FNA records</p>
        </div>
        <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5">
          <p className="text-xs text-slate-400">Total Features</p>
          <div className="mt-1.5 text-2xl font-semibold text-slate-50">
            <AnimatedNumber value={dataset.summary.num_features} decimals={0} />
          </div>
          <p className="mt-1 text-xs text-cyan-400 font-mono">
            {dataset.selected_features.length} retained by RACE-XGB
          </p>
        </div>
        <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5">
          <p className="text-xs text-slate-400">Benign Samples</p>
          <div className="mt-1.5 text-2xl font-semibold text-emerald-300">
            <AnimatedNumber value={dataset.summary.benign_samples} decimals={0} />
          </div>
          <p className="mt-1 text-xs font-mono tabular-nums text-slate-400">
            {(dataset.summary.benign_ratio * 100).toFixed(1)}% of cohort
          </p>
        </div>
        <div className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5">
          <p className="text-xs text-slate-400">Malignant Samples</p>
          <div className="mt-1.5 text-2xl font-semibold text-rose-300">
            <AnimatedNumber value={dataset.summary.malignant_samples} decimals={0} />
          </div>
          <p className="mt-1 text-xs font-mono tabular-nums text-slate-400">
            {(dataset.summary.malignant_ratio * 100).toFixed(1)}% of cohort
          </p>
        </div>
      </section>

      {/* Class Distribution & Feature Distribution Explorer */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-4 rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-100">
              Class Distribution
            </h2>
            <p className="text-xs text-slate-400">Benign vs. Malignant sample balance</p>
          </div>

          <div className="h-[240px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classDistData} margin={{ top: 12, right: 16, bottom: 8, left: 0 }}>
                <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="label" stroke="#64748B" tick={{ fill: '#CBD5E1', fontSize: 12 }} />
                <YAxis stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0A0E17',
                    borderColor: '#1E293B',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                  formatter={(v: unknown, _: unknown, item: { payload?: { pct: number } }) => [
                    `${v} (${item?.payload?.pct ?? 0}%)`,
                    'Count',
                  ]}
                />
                <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                  {classDistData.map((entry) => (
                    <Cell key={entry.label} fill={entry.color} fillOpacity={0.85} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="xl:col-span-8 rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-lg font-semibold text-slate-100">
                Feature Distribution (Benign vs. Malignant)
              </h2>
              <p className="text-xs text-slate-400">
                {activeFeatureStat ? `${activeFeatureStat.description} (${activeFeatureStat.unit})` : ''}
              </p>
            </div>

            <select
              aria-label="Select feature distribution"
              value={selectedFeature}
              onChange={(e) => setSelectedFeature(e.target.value)}
              className="bg-[#121826] border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-cyan-400 min-h-[40px]"
            >
              {dataset.feature_stats.map((f) => (
                <option key={f.name} value={f.name}>
                  {f.label} ({f.name})
                </option>
              ))}
            </select>
          </div>

          <div className="h-[240px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={activeHistogram} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
                <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="binLabel" stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 10 }} />
                <YAxis stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0A0E17',
                    borderColor: '#1E293B',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="Benign" fill="#10B981" fillOpacity={0.78} radius={[3, 3, 0, 0]} />
                <Bar dataKey="Malignant" fill="#F43F5E" fillOpacity={0.78} radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Feature Selection Analysis (30 -> 15) */}
      <section className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-4">
        <div>
          <h2 className="font-display text-lg font-semibold text-slate-100">
            Feature Selection Analysis (30 → 15 Features)
          </h2>
          <p className="text-xs text-slate-400">
            Top 20 WDBC features ranked by bootstrap SHAP stability score (Cyan = Selected 15, Slate = Pruned).
          </p>
        </div>

        <div className="h-[280px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={selectionChartData} margin={{ top: 8, right: 16, bottom: 52, left: 0 }}>
              <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="feature"
                stroke="#64748B"
                tick={{ fill: '#CBD5E1', fontSize: 10 }}
                interval={0}
                angle={-30}
                textAnchor="end"
              />
              <YAxis stroke="#64748B" tick={{ fill: '#94A3B8', fontSize: 11 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0A0E17',
                  borderColor: '#1E293B',
                  borderRadius: '8px',
                  fontSize: '12px',
                }}
              />
              <Bar dataKey="stability" name="Stability Score" radius={[4, 4, 0, 0]}>
                {selectionChartData.map((entry) => (
                  <Cell
                    key={entry.feature}
                    fill={entry.selected ? '#06B6D4' : '#475569'}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Interactive Correlation Heatmap */}
      <section className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-3">
        <div>
          <h2 className="font-display text-lg font-semibold text-slate-100">
            30 × 30 Pearson Correlation Heatmap
          </h2>
          <p className="text-xs text-slate-400">
            Interactive correlation matrix across all 30 morphometric features (hover or drag to zoom).
          </p>
        </div>
        <PlotlyChart data={correlationTraces} layout={correlationLayout} />
      </section>

      {/* Feature Statistics Table */}
      <section className="rounded-xl bg-[#0D121C] border border-slate-800/80 p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-100">
              Complete Feature Statistics (30 Features)
            </h2>
            <p className="text-xs text-slate-400">Click any row to inspect its distribution chart above.</p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1 p-1 rounded-lg bg-[#070A10] border border-slate-800">
              {(['all', 'mean', 'se', 'worst'] as const).map((g) => (
                <button
                  key={g}
                  type="button"
                  onClick={() => setGroupFilter(g)}
                  className={`px-2.5 py-1 rounded text-xs font-medium uppercase transition-colors ${
                    groupFilter === g
                      ? 'bg-cyan-500/20 text-cyan-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {g}
                </button>
              ))}
            </div>

            <div className="relative">
              <Search className="h-3.5 w-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search features..."
                aria-label="Search dataset statistics"
                className="pl-8 pr-3 py-1.5 rounded-lg bg-[#070A10] border border-slate-800 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500"
              />
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2.5 pr-4 font-medium">Feature</th>
                <th className="py-2.5 pr-3 font-medium">Unit</th>
                <th className="py-2.5 pr-3 font-medium text-right">Overall Mean ± SD</th>
                <th className="py-2.5 pr-3 font-medium text-right">Benign Mean</th>
                <th className="py-2.5 pr-3 font-medium text-right">Malignant Mean</th>
                <th className="py-2.5 font-medium text-right">Min – Max</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {filteredStats.map((f) => {
                const isSelected = f.name === selectedFeature;
                return (
                  <tr
                    key={f.name}
                    onClick={() => setSelectedFeature(f.name)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-cyan-500/10' : 'hover:bg-slate-800/25'
                    }`}
                  >
                    <td className="py-2 pr-4 font-mono text-slate-200">{f.name}</td>
                    <td className="py-2 pr-3 font-mono text-slate-400">{f.unit}</td>
                    <td className="py-2 pr-3 text-right font-mono tabular-nums text-slate-300">
                      {f.overall.mean.toPrecision(4)} ± {f.overall.std.toPrecision(3)}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono tabular-nums text-emerald-300">
                      {f.benign.mean.toPrecision(4)}
                    </td>
                    <td className="py-2 pr-3 text-right font-mono tabular-nums text-rose-300">
                      {f.malignant.mean.toPrecision(4)}
                    </td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-400">
                      {f.overall.min.toPrecision(3)} – {f.overall.max.toPrecision(3)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
