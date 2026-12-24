import { Database, FileText } from 'lucide-react';
import type { RealDatasetMetrics } from '../types';

const VARIANT_LABEL: Record<string, string> = {
  zscore_only: 'Z-score only',
  zscore_live_iforest: 'Z-score + live IsolationForest',
  zscore_live_iforest_pretrained: 'Z-score + live IF + NAB-pretrained IF',
};

const pct = (v?: number | null) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);

function SourceChip({ source }: { source?: string | null }) {
  if (!source) return null;
  const real = source === 'real';
  return (
    <span
      className={`source-chip ${real ? 'real' : 'fixture'}`}
      title={real ? 'Scored on the downloaded public dataset' : 'Offline fixture: run scripts/ingest_real_datasets.py for real data'}
    >
      {real ? 'real data' : source}
    </span>
  );
}

function Tile({ label, value, bar, color }: { label: string; value: string; bar?: number | null; color?: string }) {
  return (
    <div className="bench-tile">
      <div className="bench-label">{label}</div>
      <div className="bench-value mono" style={{ color: color || '#f8fafc' }}>
        {value}
      </div>
      {bar != null && (
        <div className="bench-bar">
          <span style={{ width: `${Math.max(2, Math.min(100, bar * 100))}%` }} />
        </div>
      )}
    </div>
  );
}

export function RealDatasetPanel({ data, llmMode, embedded }: { data?: RealDatasetMetrics | null; llmMode?: string | null; embedded?: boolean }) {
  return (
    <div className={embedded ? 'panel-embedded' : 'panel'}>
      <div className="panel-header">
        <div className="panel-title">
          <Database size={16} color="var(--cyan)" />
          <span>Real-Dataset Benchmarks — NAB &amp; Loghub</span>
        </div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
          {llmMode && <span className="badge">llm_mode: {llmMode}</span>}
          {data?.published && (
            <span
              className="badge cyan"
              title="This deployment has no raw datasets downloaded; showing the recorded run on the real NAB/Loghub data"
            >
              published real-data run
            </span>
          )}
          {data?.generated_at && data.generated_at !== 'test' && (
            <span className="badge" title="Benchmark is cached until the datasets or models change">
              {new Date(data.generated_at).toLocaleString()}
            </span>
          )}
        </div>
      </div>

      {!data ? (
        <div className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>
          Run the benchmark eval to score the detectors on NAB (AWS CloudWatch anomalies) and Loghub (HDFS / OpenStack logs).
        </div>
      ) : data.error ? (
        <div className="mono" style={{ fontSize: 12, color: '#fbbf24' }}>Benchmark failed: {data.error}</div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8, flexWrap: 'wrap' }}>
              <span style={{ fontSize: 12, fontWeight: 600 }}>NAB realAWSCloudwatch — anomaly detection (3 held-out series)</span>
              <SourceChip source={data.nab_source} />
            </div>
            <div className="bench-grid">
              <Tile label="F1 (best detector)" value={pct(data.nab_f1)} bar={data.nab_f1} color="var(--cyan)" />
              <Tile label="Precision" value={pct(data.nab_precision)} bar={data.nab_precision} />
              <Tile label="Recall (windows hit)" value={pct(data.nab_recall)} bar={data.nab_recall} />
            </div>
            {Object.keys(data.nab_variants).length > 0 && (
              <div style={{ overflowX: 'auto', marginTop: 10 }}>
                <table className="table-compact">
                  <thead>
                    <tr>
                      <th>Detector</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(data.nab_variants).map(([variant, m]) => (
                      <tr key={variant}>
                        <td style={{ color: variant === data.nab_best_variant ? 'var(--cyan)' : 'var(--text-primary)' }}>
                          {variant === data.nab_best_variant ? '★ ' : ''}
                          {VARIANT_LABEL[variant] || variant}
                        </td>
                        <td>{pct(m.precision)}</td>
                        <td>{pct(m.recall)}</td>
                        <td style={{ fontWeight: 600 }}>{pct(m.f1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8, flexWrap: 'wrap' }}>
              <FileText size={13} color="var(--cyan)" />
              <span style={{ fontSize: 12, fontWeight: 600 }}>Loghub 2k — log template clustering vs ground-truth EventIds</span>
              <SourceChip source={data.loghub_source} />
            </div>
            <div className="bench-grid">
              <Tile label="Compression ratio" value={pct(data.loghub_compression_ratio)} bar={data.loghub_compression_ratio} color="var(--emerald)" />
              <Tile label="Cluster purity" value={pct(data.loghub_purity)} bar={data.loghub_purity} />
              <Tile label="Top anomaly cluster purity" value={pct(data.loghub_top_cluster_purity)} bar={data.loghub_top_cluster_purity} />
            </div>
            {data.loghub_datasets.length > 0 && (
              <div style={{ overflowX: 'auto', marginTop: 10 }}>
                <table className="table-compact">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Lines</th>
                      <th>True templates</th>
                      <th>Clusters</th>
                      <th>Compression</th>
                      <th>Purity</th>
                      <th>ARI</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.loghub_datasets.map((d) => (
                      <tr key={d.dataset}>
                        <td style={{ color: 'var(--text-primary)' }}>
                          {d.dataset} <SourceChip source={d.source} />
                        </td>
                        <td>{d.lines}</td>
                        <td>{d.ground_truth_templates}</td>
                        <td>{d.clusters}</td>
                        <td>{pct(d.compression_ratio)}</td>
                        <td>{pct(d.purity)}</td>
                        <td>{d.adjusted_rand_index.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
