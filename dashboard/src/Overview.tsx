import { useState } from 'react'
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  Box,
  CheckCheck,
  ChevronRight,
  CircuitBoard,
  Clock3,
  Database,
  GitFork,
  Layers3,
  ListTree,
  Radio,
  Search,
  Terminal,
  Workflow as Flow,
} from 'lucide-react'
import {
  count,
  dateTime,
  duration,
  label,
  money,
  num,
  percentile,
  percent,
  record,
  sloRate,
  total,
  type Model,
  type Overview,
  type Trace,
} from './data'
import {
  Definition,
  Empty,
  Metric,
  Midlink,
  Modal,
  Pill,
  Raw,
  RunLink,
  Section,
  Status,
} from './ui'

function Topology({ models }: { models: Model[] }) {
  const tiers = [
    ...new Set(models.map((m) => String(m.tier ?? m.provider ?? 'Model'))),
  ]
  const grouped = tiers
    .slice(0, 3)
    .map((tier, i) =>
      i === 2 && tiers.length > 3
        ? {
            name: 'Other tiers',
            count: models.filter((m) =>
              tiers.slice(2).includes(String(m.tier ?? m.provider ?? 'Model')),
            ).length,
          }
        : {
            name: tier,
            count: models.filter(
              (m) => String(m.tier ?? m.provider ?? 'Model') === tier,
            ).length,
          },
    )
  const active = grouped.length > 0
  const nodes = active ? grouped : [{ name: 'Model pool', count: 0 }]
  const yAt = (i: number) => 112 + (i - (nodes.length - 1) / 2) * 59
  return (
    <div className="topology">
      <svg
        role="img"
        aria-label={
          'Gateway sends requests through the optimizer to ' +
          (active ? grouped.map((g) => g.name).join(', ') : 'the model pool')
        }
        viewBox="0 0 540 222"
      >
        <defs>
          <pattern
            id="dots"
            width="14"
            height="14"
            patternUnits="userSpaceOnUse"
          >
            <circle cx="1" cy="1" r="1" fill="#64938b" opacity=".32" />
          </pattern>
          <linearGradient id="tile" x2="1" y2="1">
            <stop stopColor="#28574a" />
            <stop offset="1" stopColor="#172f2a" />
          </linearGradient>
        </defs>
        <rect width="540" height="222" fill="url(#dots)" />
        <g className="diagram-label" fill="#9cb9af" fontSize="9">
          <text x="32" y="21">
            INGRESS
          </text>
          <text x="191" y="21">
            ROUTING
          </text>
          <text x="386" y="21">
            MODEL POOL
          </text>
        </g>
        <g fill="none" stroke="#73cdae" strokeWidth="1.6">
          <path d="M110 112H206" />
          {nodes.map((n, i) => (
            <path
              key={n.name}
              d={`M272 112 H319 Q327 112 327 ${112 + (yAt(i) > 112 ? 8 : yAt(i) < 112 ? -8 : 0)} V${yAt(i) + (yAt(i) > 112 ? -8 : yAt(i) < 112 ? 8 : 0)} Q327 ${yAt(i)} 336 ${yAt(i)} H382`}
            />
          ))}
        </g>
        <g fill="#c3f6d9">
          <circle cx="161" cy="112" r="3" />
          <circle cx="327" cy="112" r="3" />
          {nodes.map((n, i) => (
            <circle key={n.name} cx="379" cy={yAt(i)} r="2.8" />
          ))}
        </g>
        <rect
          x="38"
          y="86"
          width="69"
          height="52"
          rx="10"
          fill="#1b342d"
          stroke="#63897b"
        />
        <Terminal
          x="60"
          y="99"
          width="25"
          height="25"
          color="#c7e9d8"
          strokeWidth="1.6"
        />
        <text className="diagram-name" x="73" y="160" textAnchor="middle">
          Gateway
        </text>
        <rect
          x="196"
          y="75"
          width="86"
          height="74"
          rx="14"
          fill="none"
          stroke="#5d9a82"
          strokeDasharray="3 4"
        />
        <rect
          x="202"
          y="81"
          width="74"
          height="62"
          rx="11"
          fill="url(#tile)"
          stroke="#a6e3b4"
        />
        <GitFork
          x="225"
          y="97"
          width="28"
          height="28"
          color="#c5f1b6"
          strokeWidth="1.8"
        />
        <text className="diagram-name" x="239" y="168" textAnchor="middle">
          Optimizer
        </text>
        {nodes.map((n, i) => (
          <g key={n.name}>
            <rect
              x="382"
              y={yAt(i) - 20}
              width="137"
              height="40"
              rx="7"
              fill="#233d33"
              stroke="#507360"
            />
            <Box
              x="394"
              y={yAt(i) - 7}
              width="15"
              height="15"
              color="#d4eabe"
            />
            <text x="416" y={yAt(i) + 4} className="diagram-node">
              {n.name.slice(0, 12)}
            </text>
            <text
              x="508"
              y={yAt(i) + 4}
              textAnchor="end"
              fill="#91af99"
              fontSize="10"
              className="mono"
            >
              {n.count}
            </text>
          </g>
        ))}
      </svg>
    </div>
  )
}
function LatencyChart({ traces }: { traces: Trace[] }) {
  const points = traces
    .filter((t) => num(t.latency_ms) !== null && t.status !== 'error')
    .slice(0, 20)
    .reverse()
  const [index, setIndex] = useState<number | null>(null)
  const selected =
    points[Math.min(index ?? points.length - 1, points.length - 1)]
  const top = Math.max(
    1,
    ...points.flatMap((t) => [
      num(t.latency_ms) ?? 0,
      num(t.predicted_ms) ?? 0,
    ]),
  )
  const x = (i: number) =>
    29 + (points.length > 1 ? i / (points.length - 1) : 0.5) * 278
  const y = (v: number) => 103 - (v / top) * 86
  const line = (key: string) =>
    points
      .map((t, i) =>
        num(t[key]) === null
          ? ''
          : `${i === 0 || num(points[i - 1]?.[key]) === null ? 'M' : 'L'}${x(i)} ${y(Number(t[key]))}`,
      )
      .join(' ')
  return (
    <div className="latency-body">
      <div className="legend">
        <span>
          <i className="swatch" />
          Actual
        </span>
        <span>
          <i className="swatch predicted" />
          Predicted
        </span>
      </div>
      {points.length ? (
        <>
          <svg
            className="latency-svg"
            viewBox="0 0 320 125"
            role="img"
            aria-label="Predicted and measured latency, oldest to newest"
          >
            {[0, 0.5, 1].map((f) => (
              <g key={f}>
                <line
                  x1="29"
                  x2="308"
                  y1={y(top * f)}
                  y2={y(top * f)}
                  stroke="#dfe5df"
                  strokeDasharray="3 4"
                />
                <text x="25" y={y(top * f) + 4} textAnchor="end" fontSize="9">
                  {count(Math.round(top * f))}
                </text>
              </g>
            ))}
            <path
              d={line('predicted_ms')}
              fill="none"
              stroke="#8d86c8"
              strokeWidth="2"
              strokeDasharray="4 3"
            />
            <path
              d={line('latency_ms')}
              fill="none"
              stroke="#29836c"
              strokeWidth="2.4"
            />
            {points.map((t, i) => (
              <g key={t.id}>
                <circle
                  cx={x(i)}
                  cy={y(Number(t.latency_ms))}
                  r="3"
                  fill="#29836c"
                />
                {num(t.predicted_ms) !== null && (
                  <circle
                    cx={x(i)}
                    cy={y(Number(t.predicted_ms))}
                    r="2"
                    fill="#8d86c8"
                  />
                )}
                <rect
                  x={x(i) - 7}
                  y="4"
                  width="14"
                  height="103"
                  fill="transparent"
                  onMouseEnter={() => setIndex(i)}
                  onClick={() => setIndex(i)}
                />
              </g>
            ))}
            <text x="29" y="121" fontSize="9">
              Older
            </text>
            <text textAnchor="end" x="307" y="121" fontSize="9">
              Latest
            </text>
          </svg>
          <label className="chart-inspect">
            <span>Inspect request</span>
            <input
              aria-label="Inspect request on latency chart"
              type="range"
              min="0"
              max={Math.max(0, points.length - 1)}
              value={Math.min(index ?? points.length - 1, points.length - 1)}
              onChange={(e) => setIndex(Number(e.target.value))}
            />
          </label>
          <div className="chart-values">
            <span>
              Actual <b>{duration(selected?.latency_ms)}</b>
            </span>
            <span>
              Predicted <b>{duration(selected?.predicted_ms)}</b>
            </span>
          </div>
        </>
      ) : (
        <div className="chart-empty">
          <Activity size={23} />
          <strong>Waiting for a request</strong>
          <p>Recorded latencies will appear here.</p>
        </div>
      )}
    </div>
  )
}
export function OverviewPage({
  data,
  traces,
  onTrace,
}: {
  data: Overview | null
  traces: Trace[]
  onTrace: (t: Trace) => void
}) {
  return (
    <>
      <div className="metrics">
        <Metric
          label="Requests"
          icon={Radio}
          value={data ? count(traces.length) : '—'}
          tone="mint"
          detail="Recorded in window"
        />
        <Metric
          label="P95 latency"
          icon={Clock3}
          value={duration(
            percentile(
              traces.map((t) => t.latency_ms),
              0.95,
            ),
          )}
          tone="lavender"
          detail="End-to-end duration"
        />
        <Metric
          label="Token consumption"
          icon={Layers3}
          value={count(total(traces.map((t) => t.tokens)) ?? (data ? 0 : null))}
          tone="peach"
          detail="Input and output tokens"
        />
        <Metric
          label="SLO compliance"
          icon={CheckCheck}
          value={percent(sloRate(traces))}
          tone="blue"
          detail="Requests within deadline"
        />
      </div>
      <div className="overview-charts">
        <Section
          title="Routing topology"
          subtitle="Request path through the inference gateway"
          action={<Midlink to="models">Models</Midlink>}
        >
          <Topology models={data?.models ?? []} />
          <div className="topology-foot">
            <span>
              <i className="dot" />
              {count(data?.models.length)} registered models
            </span>
            <span>
              <GitFork size={13} />
              Policy-based selection
            </span>
          </div>
        </Section>
        <Section
          title="Latency monitor"
          subtitle="Actual vs. predicted · milliseconds"
        >
          <LatencyChart traces={traces} />
        </Section>
      </div>
      <Section
        title="Recent requests"
        subtitle="Latest recorded inference decisions"
        action={<Midlink to="traces">All traces</Midlink>}
      >
        <TraceTable traces={traces.slice(0, 5)} onTrace={onTrace} />
      </Section>
      <div className="shortcuts">
        {[
          {
            to: 'workflows',
            icon: Flow,
            title: 'Agent workflows',
            desc: 'Execute a six-stage workflow',
          },
          {
            to: 'resources',
            icon: Database,
            title: 'Cache & budgets',
            desc: 'Inspect reuse and resource limits',
          },
          {
            to: 'evaluation',
            icon: CircuitBoard,
            title: 'Evaluation',
            desc: 'Review benchmark comparisons',
          },
        ].map(({ to, icon: Icon, title, desc }) => (
          <a key={to} href={'#' + to}>
            <span className="shortcut-icon">
              <Icon size={19} />
            </span>
            <span>
              <b>{title}</b>
              <small>{desc}</small>
            </span>
            <ChevronRight size={16} />
          </a>
        ))}
      </div>
    </>
  )
}
export function TraceTable({
  traces,
  onTrace,
  filtered = false,
}: {
  traces: Trace[]
  onTrace: (t: Trace) => void
  filtered?: boolean
}) {
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Request ID</th>
            <th>Model</th>
            <th>Latency</th>
            <th>Tokens</th>
            <th>Status</th>
            <th>
              <span className="sr-only">Details</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {traces.map((t) => (
            <tr key={t.id}>
              <td>
                <button className="table-link mono" onClick={() => onTrace(t)}>
                  {t.id.slice(0, 14)}
                  <ArrowUpRight size={12} />
                </button>
                <small>{dateTime(t.created_at)}</small>
              </td>
              <td className="model-name">{label(t.model)}</td>
              <td className="mono">{duration(t.latency_ms)}</td>
              <td className="mono">{count(t.tokens)}</td>
              <td>
                <Status value={t.status} />
              </td>
              <td>
                <button
                  className="iconbtn"
                  aria-label={'Inspect trace ' + t.id}
                  onClick={() => onTrace(t)}
                >
                  <ChevronRight size={16} />
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {!traces.length && (
        <Empty
          title={
            filtered ? 'No matching requests' : 'No requests in this window'
          }
          icon={ListTree}
          action={!filtered && <RunLink />}
        >
          {filtered
            ? 'Try a different search term or time window.'
            : 'Send a request in the playground to record a trace.'}
        </Empty>
      )}
    </div>
  )
}
export function TracesPage({
  traces,
  onTrace,
}: {
  traces: Trace[]
  onTrace: (t: Trace) => void
}) {
  const [query, setQuery] = useState('')
  const matching = traces.filter((t) =>
    [t.id, t.model, t.status, t.stage, t.workflow_id]
      .join(' ')
      .toLowerCase()
      .includes(query.toLowerCase()),
  )
  return (
    <Section
      title="Request log"
      subtitle={count(matching.length) + ' matching requests'}
      action={
        <label className="search">
          <Search size={16} />
          <input
            placeholder="Search traces"
            aria-label="Search traces"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
      }
    >
      <TraceTable traces={matching} onTrace={onTrace} filtered={!!query} />
    </Section>
  )
}
export function TraceDetail({
  trace: t,
  onClose,
  onCompare,
}: {
  trace: Trace
  onClose: () => void
  onCompare: (id: string) => void
}) {
  const attempts = t.attempts ?? t.escalations ?? t.escalation_history
  return (
    <Modal title="Request detail" onClose={onClose} wide>
      <div className="modal-body">
        <div className="detail-heading">
          <span className="mono wrap">{t.id}</span>
          <Status value={t.status} />
        </div>
        <Definition
          items={[
            ['Recorded', dateTime(t.created_at)],
            ['Model', label(t.model)],
            ['Stage', label(t.stage)],
            ['Workflow', label(t.workflow_id)],
            ['Actual latency', duration(t.latency_ms)],
            ['Predicted latency', duration(t.predicted_ms)],
            ['Deadline', duration(t.deadline_ms)],
            [
              'Cache',
              typeof t.cache === 'string'
                ? t.cache
                : label(record(t.cache).status),
            ],
            ['Input tokens', count(t.input_tokens)],
            ['Output tokens', count(t.output_tokens)],
            ['Billed cost', money(t.cost_usd)],
            ['Estimated equivalent', money(t.equivalent_usd)],
          ]}
        />
        <h3>Selection reason</h3>
        <p className="body-copy">
          {label(
            t.decision?.reason,
            'No selection explanation was recorded for this request.',
          )}
        </p>
        {!!t.decision?.candidates && (
          <button className="button secondary" onClick={() => onCompare(t.id)}>
            Compare candidates
            <ArrowRight size={15} />
          </button>
        )}
        <h3>Execution attempts</h3>
        {Array.isArray(attempts) && attempts.length ? (
          <Raw
            value={attempts}
            title={count(attempts.length) + ' recorded attempts'}
          />
        ) : (
          <p className="body-copy">
            No escalation history was recorded for this request.
          </p>
        )}
        <Raw value={t} title="Trace JSON" />
      </div>
    </Modal>
  )
}
