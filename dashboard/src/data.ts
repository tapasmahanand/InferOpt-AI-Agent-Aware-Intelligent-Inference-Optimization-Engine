export type Row = Record<string, unknown>
export interface Trace extends Row {
  id: string
  created_at?: string
  model?: string
  status?: string
  decision?: Row
}
export interface Model extends Row {
  id: string
  provider?: string
  tier?: string
  context_length?: number
}
export interface Overview {
  mode: string
  provider_health: unknown
  cache: Row
  models: Model[]
  traces: Trace[]
  agents?: Row[]
  workflows: Row[]
  evaluation: Row | null
}
export const policies = [
  'pareto',
  'strongest',
  'cheapest',
  'weighted',
  'static',
]
export const allocations = ['utility', 'equal', 'static', 'dynamic']
export const resources = [
  ['input_tokens', 'Input tokens'],
  ['output_tokens', 'Output tokens'],
  ['usd', 'Spend (USD)'],
  ['tool_calls', 'Tool calls'],
] as const
export const record = (v: unknown): Row =>
  v && typeof v === 'object' && !Array.isArray(v) ? (v as Row) : {}
export const rows = (v: unknown): Row[] =>
  Array.isArray(v) ? v.filter((item) => item && typeof item === 'object') : []
export const num = (v: unknown): number | null =>
  typeof v === 'number' && Number.isFinite(v) ? v : null
export const label = (v: unknown, fallback = '—') =>
  typeof v === 'string' && v.length ? v : fallback
export const count = (v: unknown) => {
  const n = num(v)
  return n === null
    ? '—'
    : n.toLocaleString('en-US', { maximumFractionDigits: 1 })
}
export const duration = (v: unknown) => {
  const n = num(v)
  return n === null
    ? '—'
    : n >= 1000
      ? `${(n / 1000).toFixed(2)} s`
      : `${count(n)} ms`
}
export const percent = (v: unknown) => {
  const n = num(v)
  return n === null ? '—' : `${Math.round(n * 100)}%`
}
export const money = (v: unknown) => {
  const n = num(v)
  return n === null
    ? '—'
    : n === 0
      ? '$0.00'
      : '$' + n.toLocaleString('en-US', { maximumSignificantDigits: 5 })
}
export const dateTime = (v: unknown) => {
  if (typeof v !== 'string' || !Number.isFinite(Date.parse(v))) return '—'
  return new Date(v).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}
export const dateMillis = (t: Trace) => Date.parse(t.created_at ?? '')
export function visibleTraces(
  traces: Trace[],
  hours: number,
  now = Date.now(),
) {
  return [...traces]
    .filter(
      (t) =>
        !hours ||
        (dateMillis(t) >= now - hours * 3600000 && dateMillis(t) <= now),
    )
    .sort((a, b) => (dateMillis(b) || 0) - (dateMillis(a) || 0))
}
export function percentile(values: unknown[], fraction: number) {
  const measured = values
    .map(num)
    .filter((n): n is number => n !== null)
    .sort((a, b) => a - b)
  return measured.length
    ? measured[Math.ceil(measured.length * fraction) - 1]
    : null
}
export function total(values: unknown[]) {
  const numeric = values.map(num).filter((n): n is number => n !== null)
  return numeric.length ? numeric.reduce((a, b) => a + b, 0) : null
}
export function sloRate(traces: Trace[]) {
  const results = traces.flatMap((t) => {
    if (typeof t.slo_met === 'boolean') return [t.slo_met]
    if (num(t.deadline_ms) === null || num(t.latency_ms) === null) return []
    return [t.status === 'ok' && Number(t.latency_ms) <= Number(t.deadline_ms)]
  })
  return results.length ? results.filter(Boolean).length / results.length : null
}
export function candidateModel(c: Row) {
  return label(c.model, label(c.model_id))
}
export function decisionCandidates(t?: Trace): Row[] {
  return rows(t?.decision?.candidates)
}
export function numericFields(inputs: Record<string, string>) {
  return Object.fromEntries(
    Object.entries(inputs)
      .filter(([, val]) => val.trim() !== '')
      .map(([key, val]) => [key, Number(val)]),
  )
}
export function modeLabel(mode?: string) {
  if (!mode) return 'Connecting'
  return mode.toLowerCase().includes('mock') ? 'Deterministic mock' : mode
}
export function parseOverview(value: unknown): Overview {
  const data = record(value)
  if (
    !Array.isArray(data.traces) ||
    !Array.isArray(data.models) ||
    typeof data.mode !== 'string'
  )
    throw new Error('The gateway returned an unrecognized overview.')
  return {
    mode: data.mode,
    provider_health: data.provider_health,
    cache: record(data.cache),
    models: rows(data.models).filter(
      (m) => typeof m.id === 'string',
    ) as Model[],
    traces: rows(data.traces).filter(
      (t) => typeof t.id === 'string',
    ) as Trace[],
    agents: Array.isArray(data.agents) ? rows(data.agents) : undefined,
    workflows: rows(data.workflows),
    evaluation: data.evaluation ? record(data.evaluation) : null,
  }
}
export async function request(
  path: string,
  token: string,
  body?: unknown,
  signal?: AbortSignal,
) {
  const response = await fetch(path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: {
      Accept: 'application/json',
      ...(body === undefined ? {} : { 'Content-Type': 'application/json' }),
      ...(token ? { Authorization: 'Bearer ' + token } : {}),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
    cache: 'no-store',
  })
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    const detail = payload.detail ?? payload.error
    const message = typeof detail === 'string' ? detail : detail?.message
    throw new Error(message || `Gateway returned HTTP ${response.status}.`)
  }
  return payload as Row
}
