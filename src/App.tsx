import { useEffect, useState } from 'react';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import { api } from './api/client';
import { SidebarLayout } from './components/SidebarLayout';
import { DatasetInsightsPage } from './pages/DatasetInsightsPage';
import { ExplainableAIPage } from './pages/ExplainableAIPage';
import { LandingPage } from './pages/LandingPage';
import { ModelPerformancePage } from './pages/ModelPerformancePage';
import { PredictionPage } from './pages/PredictionPage';
import type {
  DatasetResponse,
  FeaturesResponse,
  HealthResponse,
  MetricsResponse,
  PageId,
  PredictionResponse,
} from './types/oncovigil';

const VALID_PAGES: PageId[] = ['landing', 'prediction', 'explain', 'performance', 'dataset'];

function getPageFromHash(): PageId {
  if (typeof window === 'undefined') return 'landing';
  const raw = window.location.hash.replace(/^#\/?/, '').toLowerCase() as PageId;
  return VALID_PAGES.includes(raw) ? raw : 'landing';
}

export default function App() {
  const [activePage, setActivePage] = useState<PageId>(getPageFromHash);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [featuresMeta, setFeaturesMeta] = useState<FeaturesResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [dataset, setDataset] = useState<DatasetResponse | null>(null);
  const [bootLoading, setBootLoading] = useState(true);
  const [bootError, setBootError] = useState<string | null>(null);

  const [latestPrediction, setLatestPrediction] = useState<PredictionResponse | null>(null);
  const [latestInputFeatures, setLatestInputFeatures] = useState<Record<string, number> | null>(null);
  const [latestPredictionLabel, setLatestPredictionLabel] = useState<string | null>(null);

  useEffect(() => {
    const onHashChange = () => {
      setActivePage(getPageFromHash());
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  useEffect(() => {
    let active = true;
    setBootLoading(true);

    api
      .getHealth()
      .then(async (h) => {
        if (!active) return;
        setHealth(h);
        setHealthError(null);

        const featPromise = api.getFeatures();
        if (h.model_ready) {
          const [f, m, d] = await Promise.all([
            featPromise,
            api.getMetrics(),
            api.getDataset(),
          ]);
          if (!active) return;
          setFeaturesMeta(f);
          setMetrics(m);
          setDataset(d);
          setBootError(null);
        } else {
          const f = await featPromise;
          if (!active) return;
          setFeaturesMeta(f);
        }
      })
      .catch((err) => {
        if (!active) return;
        const msg = err instanceof Error ? err.message : 'Unable to connect to OncoVigil API';
        setHealthError(msg);
        setBootError(msg);
      })
      .finally(() => {
        if (active) setBootLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  const handleNavigate = (page: PageId) => {
    setActivePage(page);
    const nextHash = page === 'landing' ? '' : `#${page}`;
    if (window.location.hash !== nextHash) {
      window.history.replaceState(null, '', nextHash || window.location.pathname);
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handlePredictionComplete = (
    res: PredictionResponse,
    inputFeatures: Record<string, number>,
    label?: string,
  ) => {
    setLatestPrediction(res);
    setLatestInputFeatures(inputFeatures);
    setLatestPredictionLabel(label ?? 'Custom Input');
  };

  return (
    <MotionConfig reducedMotion="user">
      <SidebarLayout
        activePage={activePage}
        onNavigate={handleNavigate}
        health={health}
        healthError={healthError}
      >
        <AnimatePresence mode="wait">
          <motion.div
            key={activePage}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.18, ease: [0.16, 1, 0.3, 1] }}
          >
            {activePage === 'landing' && (
              <LandingPage
                metrics={metrics}
                dataset={dataset}
                loading={bootLoading}
                error={bootError}
                onNavigate={handleNavigate}
              />
            )}

            {activePage === 'prediction' && (
              <PredictionPage
                featuresMeta={featuresMeta}
                dataset={dataset}
                latestPrediction={latestPrediction}
                latestInputFeatures={latestInputFeatures}
                latestPredictionLabel={latestPredictionLabel}
                onPredictionComplete={handlePredictionComplete}
                onNavigate={handleNavigate}
              />
            )}

            {activePage === 'explain' && (
              <ExplainableAIPage
                latestPrediction={latestPrediction}
                latestPredictionLabel={latestPredictionLabel}
              />
            )}

            {activePage === 'performance' && <ModelPerformancePage />}

            {activePage === 'dataset' && <DatasetInsightsPage />}
          </motion.div>
        </AnimatePresence>
      </SidebarLayout>
    </MotionConfig>
  );
}
