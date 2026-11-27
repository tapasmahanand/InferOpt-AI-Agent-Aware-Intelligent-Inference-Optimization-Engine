import { useEffect, useState } from 'react'
import {
  Activity,
  BarChart3,
  Boxes,
  CircleCheck,
  Database,
  FlaskConical,
  HardDrive,
  Landmark,
  Layers3,
  ListChecks,
  RotateCw,
} from 'lucide-react'
import {
  count,
  dateTime,
  duration,
  label,
  money,
  num,
  percent,
  record,
  request,
  resources,
  rows,
  type Overview,
  type Row,
} from './data'
import { Definition, Empty, Metric, Pill, Raw, Section, Status } from './ui'

function LedgerPanel({
  accounts,
  idKey,
  title,
}: {
  accounts: Row[]
  idKey: string
  title: string
}) {
  const [chosen, setChosen] = useState('')
  const account = accounts.find((w) => w[idKey] === chosen) ?? accounts[0]
  return (
    <Section title={title} subtitle="Usage against the durable resource ledger">
      {account ? (
        <div className="form-body">
          <label>
            {idKey === 'workflow_id' ? 'Workflow' : 'Agent'}
            <select
              value={String(account[idKey])}
              onChange={(e) => setChosen(e.target.value)}
            >
              {accounts.map((a) => (
                <option key={String(a[idKey])}>{label(a[idKey])}</option>
              ))}
            </select>
          </label>
          <div className="ledger-grid">
            {resources.map(([key, title]) => {
              const used = num(record(account.used)[key]),
                limit = num(record(account.limits)[key]),
                fmt = key === 'usd' ? money : count
              return (
                <div className="ledger-item" key={key}>
                  <div>
                    <b>{title}</b>
                    <small>
                      {fmt(used)} / {fmt(limit)}
                    </small>
                  </div>
                  <progress
                    aria-label={title + ' used'}
                    value={used ?? 0}
                    max={limit || 1}
                  />
                  <span>
                    {fmt(used === null || limit === null ? null : limit - used)}{' '}
                    remaining
                  </span>
                </div>
              )
            })}
          </div>
        </div>
      ) : (
        <Empty
          title={
            'No ' +
            (idKey === 'workflow_id' ? 'workflow' : 'agent') +
            ' budget recorded'
          }
          icon={Landmark}
        >
          Run inference or an agent workflow to create a ledger entry.
        </Empty>
      )}
    </Section>
  )
}
export function Resources({ data }: { data: Overview | null }) {
  const cache = data?.cache ?? {},
    hits = num(cache.hits),
    misses = num(cache.misses),
    sum = hits !== null && misses !== null ? hits + misses : null
  return (
    <>
      <div className="metrics">
        <Metric
          label="Cache hits"
          icon={CircleCheck}
          value={count(hits)}
          detail="Recorded response reuse"
          tone="mint"
        />
        <Metric
          label="Cache misses"
          icon={Database}
          value={count(misses)}
          detail="Recorded lookup misses"
          tone="peach"
        />
        <Metric
          label="Cache hit rate"
          icon={Activity}
          value={percent(sum && hits !== null ? hits / sum : null)}
          detail="Hits per lookup"
          tone="lavender"
        />
        <Metric
          label="Workflow ledgers"
          icon={Layers3}
          value={count(data?.workflows.length)}
          detail="Returned by the gateway"
          tone="blue"
        />
      </div>
      <LedgerPanel
        title="Workflow budgets"
        accounts={data?.workflows ?? []}
        idKey="workflow_id"
      />
      {data?.agents && (
        <LedgerPanel
          title="Agent budgets"
          accounts={data.agents}
          idKey="agent_id"
        />
      )}
      <Section
        title="Cache analytics"
        subtitle="Counters and backend state reported by the gateway"
      >
        <div className="form-body">
          {Object.keys(cache).length ? (
            <>
              <Definition
                items={Object.entries(cache)
                  .filter(([, v]) =>
                    ['boolean', 'number', 'string'].includes(typeof v),
                  )
                  .map(([key, v]) => [
                    key.replaceAll('_', ' '),
                    typeof v === 'number' ? count(v) : String(v),
                  ])}
              />
              <Raw value={cache} title="Cache telemetry" />
            </>
          ) : (
            <Empty title="No cache telemetry available" icon={HardDrive}>
              Connect the gateway to inspect cache activity.
            </Empty>
          )}
        </div>
      </Section>
    </>
  )
}
export function Evaluation({ evaluation }: { evaluation: Row | null }) {
  const policies = rows(evaluation?.policies)
  return (
    <Section
      title="Benchmark comparison"
      subtitle={
        evaluation
          ? 'Latest recorded evaluation report'
          : 'Policy performance on recorded evaluation tasks'
      }
      action={<FlaskConical size={19} className="section-icon" />}
    >
      {evaluation ? (
        <>
          <div className="form-body">
            <div className="report-summary">
              <Pill tone="good">
                <BarChart3 size={13} />
                Recorded experiment
              </Pill>
              <span>{dateTime(evaluation.generated_at)}</span>
            </div>
            <h3>Provenance</h3>
            {typeof evaluation.provenance === 'string' ? (
              <p className="body-copy">{evaluation.provenance}</p>
            ) : (
              <Raw
                value={evaluation.provenance ?? evaluation.mode}
                title="Experiment provenance"
              />
            )}
          </div>
          {!!policies.length && (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Policy</th>
                    <th>Tasks</th>
                    <th>Success rate</th>
                    <th>Tokens</th>
                    <th>P95 latency</th>
                  </tr>
                </thead>
                <tbody>
                  {policies.map((p, i) => (
                    <tr key={i}>
                      <td>{label(p.policy)}</td>
                      <td>{count(p.tasks)}</td>
                      <td>{percent(p.success_rate)}</td>
                      <td>{count(p.tokens)}</td>
                      <td>{duration(p.latency_p95_ms)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="form-body">
            <Raw value={evaluation} title="Complete evaluation report" />
          </div>
        </>
      ) : (
        <Empty title="No evaluation report available" icon={ListChecks}>
          Run the benchmark to compare policies on the same evaluation tasks.
        </Empty>
      )}
    </Section>
  )
}
type Check = {
  name: string
  path: string
  state: string
  payload?: Row
  message?: string
}
const checks = [
  { name: 'Gateway liveness', path: '/health', state: 'Checking' },
  { name: 'Gateway readiness', path: '/ready', state: 'Checking' },
]
export function SystemHealth({
  data,
  token,
}: {
  data: Overview | null
  token: string
}) {
  const [result, setResult] = useState<Check[]>(checks),
    [refresh, setRefresh] = useState(0)
  useEffect(() => {
    const ctrl = new AbortController()
    setResult(checks)
    Promise.all(
      checks.map(async (check) => {
        try {
          const payload = await request(
            check.path,
            token,
            undefined,
            ctrl.signal,
          )
          return { ...check, state: 'Healthy', payload }
        } catch (err) {
          return {
            ...check,
            state: 'Unavailable',
            message: err instanceof Error ? err.message : 'Check failed',
          }
        }
      }),
    ).then((values) => {
      if (!ctrl.signal.aborted) setResult(values)
    })
    return () => ctrl.abort()
  }, [token, refresh])
  const health = record(data?.provider_health)
  return (
    <>
      <Section
        title="Gateway probes"
        subtitle="Direct responses from the health and readiness endpoints"
        action={
          <button
            className="button secondary compact"
            onClick={() => setRefresh((v) => v + 1)}
          >
            <RotateCw size={14} />
            Check now
          </button>
        }
      >
        <div className="probe-list">
          {result.map((r) => (
            <div key={r.path}>
              <span className="shortcut-icon">
                <Activity size={18} />
              </span>
              <div>
                <b>{r.name}</b>
                <small className="mono">{r.path}</small>
              </div>
              <Status value={r.state} />
              {r.message && <p>{r.message}</p>}
              {r.payload && <Raw value={r.payload} title="Response" />}
            </div>
          ))}
        </div>
      </Section>
      <Section
        title="Provider health"
        subtitle="Adapter and circuit state reported by the gateway"
        action={<Boxes size={19} className="section-icon" />}
      >
        {data?.provider_health != null && Object.keys(health).length ? (
          <div className="form-body">
            <Definition
              items={Object.entries(health).map(([k, v]) => [
                k.replaceAll('_', ' '),
                typeof v === 'object' && v !== null ? (
                  <Raw value={v} title="Inspect" />
                ) : typeof v === 'boolean' ? (
                  String(v)
                ) : (
                  String(v ?? '—')
                ),
              ])}
            />
          </div>
        ) : (
          <Empty icon={Boxes} title="No provider health report">
            The gateway will publish adapter status when it is available.
          </Empty>
        )}
      </Section>
    </>
  )
}
