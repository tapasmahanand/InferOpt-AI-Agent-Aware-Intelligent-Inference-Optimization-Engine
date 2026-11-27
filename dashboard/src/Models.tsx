import { useState } from 'react'
import { Box, Filter, Network, Search } from 'lucide-react'
import {
  candidateModel,
  count,
  dateTime,
  decisionCandidates,
  duration,
  label,
  money,
  num,
  percent,
  record,
  type Model,
  type Row,
  type Trace,
} from './data'
import { BlankDecision, Definition, Empty, Pill, Section } from './ui'

const axes: Record<string, string> = {
  latency_ms: 'Predicted latency (ms)',
  tokens: 'Predicted output tokens',
  usd: 'Estimated cost (USD)',
}
function Frontier({ candidates }: { candidates: Row[] }) {
  const [axis, setAxis] = useState('latency_ms'),
    [frontierOnly, setFrontierOnly] = useState(false)
  const [inspected, setInspected] = useState<number | null>(null)
  const plotted = candidates
    .map((c, i) => ({ c, i }))
    .filter(
      ({ c }) =>
        num(c[axis]) !== null &&
        num(c.quality) !== null &&
        (!frontierOnly || c.frontier),
    )
  const selected =
    plotted.find((p) => p.i === inspected) ??
    plotted.find((p) => p.c.selected) ??
    plotted[0]
  const maxX = Math.max(0.00000001, ...plotted.map(({ c }) => Number(c[axis])))
  const x = (n: number) => 58 + (380 * n) / maxX,
    y = (n: number) => 172 - 144 * n
  return (
    <>
      <div className="plot-toolbar">
        <label>
          Horizontal axis
          <select value={axis} onChange={(e) => setAxis(e.target.value)}>
            {Object.entries(axes).map(([v, l]) => (
              <option value={v} key={v}>
                {l}
              </option>
            ))}
          </select>
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={frontierOnly}
            onChange={(e) => setFrontierOnly(e.target.checked)}
          />
          Frontier only
        </label>
      </div>
      {plotted.length > 0 ? (
        <div className="pareto-grid">
          <svg
            className="pareto"
            viewBox="0 0 475 217"
            aria-label={'Candidate quality by ' + axes[axis]}
            role="group"
          >
            {[0, 0.25, 0.5, 0.75, 1].map((n) => (
              <g key={n}>
                <line
                  x1="58"
                  x2="438"
                  y1={y(n)}
                  y2={y(n)}
                  stroke="#d9e1db"
                  strokeDasharray="3 4"
                />
                <text x="46" y={y(n) + 4} textAnchor="end">
                  {percent(n)}
                </text>
              </g>
            ))}
            {[0, 0.25, 0.5, 0.75, 1].map((n) => (
              <g key={n}>
                <line
                  x1={x(n * maxX)}
                  x2={x(n * maxX)}
                  y1="28"
                  y2="172"
                  stroke="#e6ebe6"
                />
                <text x={x(n * maxX)} y="190" textAnchor="middle">
                  {axis === 'usd'
                    ? money(maxX === 0.00000001 ? 0 : n * maxX)
                    : count(Math.round(n * maxX))}
                </text>
              </g>
            ))}
            <text x="58" y="15">
              Predicted quality
            </text>
            <text x="250" y="211" textAnchor="middle">
              {axes[axis]}
            </text>
            {plotted.map(({ c, i }) => (
              <g
                key={i}
                role="button"
                aria-label={
                  candidateModel(c) +
                  ' ' +
                  label(record(c.reasoning).effort, 'default') +
                  ' candidate'
                }
                tabIndex={0}
                onMouseEnter={() => setInspected(i)}
                onFocus={() => setInspected(i)}
                onClick={() => setInspected(i)}
                onKeyDown={(e) => {
                  if ([' ', 'Enter'].includes(e.key)) {
                    e.preventDefault()
                    setInspected(i)
                  }
                }}
                className="point"
              >
                <title>
                  {candidateModel(c)} · {percent(c.quality)} quality
                </title>
                <circle
                  r="10"
                  cx={x(Number(c[axis]))}
                  cy={y(Number(c.quality))}
                  fill="transparent"
                />
                <circle
                  cx={x(Number(c[axis]))}
                  cy={y(Number(c.quality))}
                  r={c.selected ? 6 : 4.5}
                  fill={
                    c.selected ? '#205643' : c.frontier ? '#81ad8b' : '#a6a2ca'
                  }
                  stroke={i === selected?.i ? '#173a2e' : 'white'}
                  strokeWidth={i === selected?.i ? 2 : 1}
                />
              </g>
            ))}
          </svg>
          {selected && (
            <div className="candidate-focus">
              <small>INSPECTED CANDIDATE</small>
              <h3>{candidateModel(selected.c)}</h3>
              <Pill tone={selected.c.selected ? 'good' : 'neutral'}>
                {selected.c.selected
                  ? 'Selected route'
                  : selected.c.frontier
                    ? 'Frontier candidate'
                    : 'Candidate'}
              </Pill>
              <Definition
                items={[
                  ['Quality estimate', percent(selected.c.quality)],
                  ['Latency estimate', duration(selected.c.latency_ms)],
                  ['Cost estimate', money(selected.c.usd)],
                  [
                    'Reasoning effort',
                    label(record(selected.c.reasoning).effort, 'Default'),
                  ],
                  ['Estimator', label(selected.c.prediction_source)],
                ]}
              />
            </div>
          )}
        </div>
      ) : (
        <Empty title="No candidates on these axes" icon={Filter}>
          Change the axis or frontier filter to inspect other estimates.
        </Empty>
      )}
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Candidate</th>
              <th>Reasoning</th>
              <th>Quality</th>
              <th>Latency</th>
              <th>Tokens</th>
              <th>Estimated USD</th>
              <th>Decision</th>
            </tr>
          </thead>
          <tbody>
            {candidates.map((c, i) => (
              <tr key={i}>
                <td>
                  <button
                    onClick={() => {
                      setInspected(i)
                      if (!c.frontier) setFrontierOnly(false)
                    }}
                    className="table-link"
                  >
                    {candidateModel(c)}
                  </button>
                </td>
                <td>{label(record(c.reasoning).effort, 'Default')}</td>
                <td>{percent(c.quality)}</td>
                <td>{duration(c.latency_ms)}</td>
                <td>{count(c.tokens)}</td>
                <td>{money(c.usd)}</td>
                <td>
                  <Pill
                    tone={
                      c.selected
                        ? 'good'
                        : c.feasible === false
                          ? 'bad'
                          : 'neutral'
                    }
                  >
                    {c.selected
                      ? 'Selected'
                      : c.frontier
                        ? 'Frontier'
                        : c.feasible === false
                          ? 'Excluded'
                          : 'Feasible'}
                  </Pill>
                  <small>{label(c.reason, '')}</small>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}
export function ModelsPage({
  models,
  traces,
  traceId,
  setTraceId,
}: {
  models: Model[]
  traces: Trace[]
  traceId: string
  setTraceId: (id: string) => void
}) {
  const possible = traces.filter((t) => decisionCandidates(t).length),
    trace = possible.find((t) => t.id === traceId) ?? possible[0]
  const [query, setQuery] = useState('')
  const shown = models.filter((m) =>
    [m.id, m.tier, m.provider]
      .join(' ')
      .toLowerCase()
      .includes(query.toLowerCase()),
  )
  return (
    <>
      <Section
        title="Pareto frontier"
        subtitle="Inspect candidate estimates and the optimizer’s selection"
        action={<Network size={19} className="section-icon" />}
      >
        {trace ? (
          <>
            <div className="model-trace">
              <label>
                Routing decision
                <select
                  value={trace.id}
                  onChange={(e) => setTraceId(e.target.value)}
                >
                  {possible.map((t) => (
                    <option key={t.id} value={t.id}>
                      {dateTime(t.created_at)} · {t.id}
                    </option>
                  ))}
                </select>
              </label>
              <p>{label(trace.decision?.reason, '')}</p>
            </div>
            <Frontier key={trace.id} candidates={decisionCandidates(trace)} />
          </>
        ) : (
          <BlankDecision />
        )}
      </Section>
      <Section
        title="Model catalog"
        subtitle={count(models.length) + ' registered models'}
        action={
          <label className="search">
            <Search size={15} />
            <input
              aria-label="Filter models"
              placeholder="Filter models"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
        }
      >
        {shown.length ? (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Provider</th>
                  <th>Tier</th>
                  <th>Context</th>
                  <th>Capabilities</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((m) => (
                  <tr key={m.id}>
                    <td className="model-name">{m.id}</td>
                    <td>{label(m.provider)}</td>
                    <td>
                      <Pill>{label(m.tier)}</Pill>
                    </td>
                    <td>{count(m.context_length)}</td>
                    <td className="caps">
                      {Array.isArray(m.supported_parameters)
                        ? m.supported_parameters.map(String).join(', ')
                        : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty
            icon={Box}
            title={query ? 'No matching models' : 'No models discovered'}
          >
            {query
              ? 'Try another model, tier, or provider.'
              : 'Check the gateway and provider connection in System health.'}
          </Empty>
        )}
      </Section>
    </>
  )
}
