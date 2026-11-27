import { useState, type FormEvent } from 'react'
import {
  ArrowRight,
  Check,
  ChevronDown,
  CircleAlert,
  CornerDownLeft,
  LoaderCircle,
  Play,
  SlidersHorizontal,
  Terminal,
  Workflow,
} from 'lucide-react'
import {
  allocations,
  count,
  duration,
  label,
  money,
  numericFields,
  policies,
  record,
  request,
  resources,
  rows,
  type Model,
  type Row,
  type Trace,
} from './data'
import { Definition, Empty, Pill, Raw, Section, Status } from './ui'

export function PolicyField({
  value,
  change,
}: {
  value: string
  change: (value: string) => void
}) {
  return (
    <label>
      Routing policy
      <select value={value} onChange={(e) => change(e.target.value)}>
        {policies.map((p) => (
          <option value={p} key={p}>
            {p[0].toUpperCase() + p.slice(1)}
          </option>
        ))}
      </select>
    </label>
  )
}
function BudgetFields({
  value,
  onChange,
  prefix = '',
}: {
  value: Record<string, string>
  onChange: (value: Record<string, string>) => void
  prefix?: string
}) {
  const max = {
    input_tokens: 100000000,
    output_tokens: 100000000,
    usd: 1000,
    tool_calls: 10000,
  }
  return (
    <>
      {resources.map(([key, title]) => (
        <label key={key}>
          {prefix + title}
          <input
            type="number"
            min="0"
            max={max[key]}
            step={key === 'usd' ? 'any' : 1}
            placeholder="Gateway default"
            value={value[key] ?? ''}
            onChange={(e) => onChange({ ...value, [key]: e.target.value })}
          />
        </label>
      ))}
    </>
  )
}
export function ErrorBox({ message }: { message: string }) {
  return (
    <div className="inline-error" role="alert">
      <CircleAlert size={17} />
      <span>{message}</span>
    </div>
  )
}
type ExecutionProps = {
  token: string
  refresh: () => void
  defaultPolicy: string
}
export function Playground({
  token,
  refresh,
  defaultPolicy,
  models,
  onTrace,
}: { models: Model[]; onTrace: (t: Trace) => void } & ExecutionProps) {
  const [prompt, setPrompt] = useState(''),
    [model, setModel] = useState('auto'),
    [policy, setPolicy] = useState(defaultPolicy)
  const [quality, setQuality] = useState('0.50'),
    [deadline, setDeadline] = useState(''),
    [allocation, setAllocation] = useState('utility')
  const [workflow, setWorkflow] = useState(''),
    [budget, setBudget] = useState<Record<string, string>>({}),
    [safe, setSafe] = useState(false)
  const [agent, setAgent] = useState(''),
    [agentBudget, setAgentBudget] = useState<Record<string, string>>({})
  const [result, setResult] = useState<Row | null>(null),
    [error, setError] = useState(''),
    [busy, setBusy] = useState(false)
  const receipt = record(result?.x_inferopt),
    usage = record(result?.usage),
    choices = rows(result?.choices)
  const completion = label(
    record(choices[0]?.message).content,
    'The model returned an empty message.',
  )
  async function submit(e: FormEvent) {
    e.preventDefault()
    if (busy || !prompt.trim()) return
    setBusy(true)
    setError('')
    setResult(null)
    const constraints = numericFields(budget)
    try {
      const response = await request('/v1/chat/completions', token, {
        model,
        messages: [{ role: 'user', content: prompt.trim() }],
        temperature: 0,
        metadata: {
          policy,
          allocation,
          min_quality: Number(quality),
          cache_safe: safe,
          ...numericFields({ deadline_ms: deadline }),
          ...(agent.trim() ? { agent_id: agent.trim() } : {}),
          ...(Object.keys(numericFields(agentBudget)).length
            ? { agent_budget: numericFields(agentBudget) }
            : {}),
          ...(workflow.trim() ? { workflow_id: workflow.trim() } : {}),
          ...(Object.keys(constraints).length ? { budget: constraints } : {}),
        },
      })
      setResult(response)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The request failed.')
    } finally {
      setBusy(false)
      refresh()
    }
  }
  return (
    <div className="execution-grid">
      <Section
        title="Request composer"
        subtitle="Send a chat completion through the gateway"
        action={<Terminal size={18} className="section-icon" />}
      >
        <form className="form-body" onSubmit={submit}>
          <label>
            Prompt
            <textarea
              rows={6}
              placeholder="What should the model help you with?"
              required
              maxLength={100000}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
            />
          </label>
          <div className="fields">
            <label>
              Model
              <select value={model} onChange={(e) => setModel(e.target.value)}>
                <option value="auto">Automatic selection</option>
                {models.map((m) => (
                  <option key={m.id}>{m.id}</option>
                ))}
              </select>
            </label>
            <PolicyField value={policy} change={setPolicy} />
          </div>
          <div className="fields">
            <label>
              Minimum quality
              <input
                type="number"
                min="0"
                max="1"
                step=".01"
                required
                value={quality}
                onChange={(e) => setQuality(e.target.value)}
              />
            </label>
            <label>
              Deadline (ms)
              <input
                type="number"
                min="1"
                max="300000"
                step="1"
                placeholder="Gateway default"
                value={deadline}
                onChange={(e) => setDeadline(e.target.value)}
              />
            </label>
          </div>
          <label className="check">
            <input
              type="checkbox"
              checked={safe}
              onChange={(e) => setSafe(e.target.checked)}
            />
            Allow caching for this immutable prompt
          </label>
          <details className="form-details">
            <summary>
              <SlidersHorizontal size={15} />
              Workflow and budget constraints
              <ChevronDown size={15} />
            </summary>
            <div className="fields">
              <label>
                Workflow ID
                <input
                  value={workflow}
                  maxLength={128}
                  onChange={(e) => setWorkflow(e.target.value)}
                  placeholder="Gateway default"
                />
              </label>
              <label>
                Allocation
                <select
                  value={allocation}
                  onChange={(e) => setAllocation(e.target.value)}
                >
                  {allocations.map((a) => (
                    <option key={a}>{a}</option>
                  ))}
                </select>
              </label>
              <BudgetFields value={budget} onChange={setBudget} />
            </div>
            <h3>Agent constraints</h3>
            <div className="fields">
              <label>
                Agent ID
                <input
                  maxLength={128}
                  value={agent}
                  placeholder="Gateway default"
                  onChange={(e) => setAgent(e.target.value)}
                />
              </label>
              <BudgetFields
                value={agentBudget}
                onChange={setAgentBudget}
                prefix="Agent "
              />
            </div>
          </details>
          {error && <ErrorBox message={error} />}
          <button className="button primary" disabled={busy || !prompt.trim()}>
            {busy ? (
              <LoaderCircle className="spin" size={16} />
            ) : (
              <Play size={15} />
            )}{' '}
            {busy ? 'Running inference…' : 'Run inference'}
          </button>
        </form>
      </Section>
      <Section
        title="Completion"
        subtitle="Model response and execution receipt"
        action={
          result ? (
            <Pill tone="good">
              <Check size={12} />
              Completed
            </Pill>
          ) : undefined
        }
      >
        {result ? (
          <div className="form-body">
            <div className="completion-text">{completion}</div>
            <Definition
              items={[
                ['Model', label(result.model)],
                ['Input tokens', count(usage.prompt_tokens)],
                ['Output tokens', count(usage.completion_tokens)],
                ['Latency', duration(receipt.latency_ms)],
                ['Billed cost', money(receipt.cost_usd)],
                ['Cache', label(receipt.cache)],
              ]}
            />
            {typeof receipt.id === 'string' && (
              <button
                className="button secondary"
                onClick={() => onTrace(receipt as Trace)}
              >
                Inspect trace
                <ArrowRight size={15} />
              </button>
            )}
            <Raw value={receipt} title="Decision metadata" />
          </div>
        ) : (
          <Empty
            title={busy ? 'Awaiting model response' : 'Ready for a request'}
            icon={CornerDownLeft}
          >
            {busy
              ? 'The gateway is executing your request.'
              : 'Enter a prompt and run inference to inspect the response.'}
          </Empty>
        )}
      </Section>
    </div>
  )
}
export function Workflows({ token, refresh, defaultPolicy }: ExecutionProps) {
  const [budget, setBudget] = useState<Record<string, string>>({}),
    [allocation, setAllocation] = useState('utility'),
    [deadline, setDeadline] = useState('')
  const [query, setQuery] = useState(
    'How does InferOpt control workflow budgets and enforce deadlines?',
  )
  const [policy, setPolicy] = useState(defaultPolicy),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(''),
    [result, setResult] = useState<Row | null>(null)
  async function submit(e: FormEvent) {
    e.preventDefault()
    if (!query.trim() || busy) return
    setBusy(true)
    setResult(null)
    setError('')
    try {
      setResult(
        await request('/api/workflows/run', token, {
          query: query.trim(),
          policy,
          metadata: {
            allocation,
            ...numericFields({ workflow_deadline_ms: deadline }),
            ...(Object.keys(numericFields(budget)).length
              ? { budget: numericFields(budget) }
              : {}),
          },
        }),
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The workflow failed.')
    } finally {
      setBusy(false)
      refresh()
    }
  }
  const stages = rows(result?.stages)
  return (
    <>
      <Section
        title="Workflow runner"
        subtitle="Execute the retrieval and synthesis workflow over the local evidence corpus"
        action={<Workflow size={19} className="section-icon" />}
      >
        <form className="form-body workflow-form" onSubmit={submit}>
          <label>
            Research question
            <textarea
              rows={2}
              required
              maxLength={12000}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
          <div>
            <PolicyField value={policy} change={setPolicy} />
            <button disabled={busy || !query.trim()} className="button primary">
              {busy ? (
                <LoaderCircle size={16} className="spin" />
              ) : (
                <Play size={15} />
              )}{' '}
              {busy ? 'Running stages…' : 'Run workflow'}
            </button>
          </div>
          <details className="form-details workflow-constraints">
            <summary>
              <SlidersHorizontal size={15} />
              Workflow constraints
              <ChevronDown size={15} />
            </summary>
            <div className="fields">
              <label>
                Allocation
                <select
                  value={allocation}
                  onChange={(e) => setAllocation(e.target.value)}
                >
                  {allocations.map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </label>
              <label>
                Workflow deadline (ms)
                <input
                  type="number"
                  min="1"
                  max="86400000"
                  value={deadline}
                  onChange={(e) => setDeadline(e.target.value)}
                  placeholder="Gateway default"
                />
              </label>
              <BudgetFields value={budget} onChange={setBudget} />
            </div>
          </details>
          {error && <ErrorBox message={error} />}
        </form>
      </Section>
      <Section
        title="Execution report"
        subtitle={
          result
            ? label(result.workflow_id)
            : 'Stage outcomes, usage, and supporting evidence'
        }
      >
        {result ? (
          <div className="form-body">
            <div className="report-summary">
              <Status value={result.success ? 'Completed' : 'Failed'} />
              <span>{count(stages.length)} stages</span>
              <span>{duration(result.latency_ms)}</span>
              <a className="midlink" href="#resources">
                Workflow budgets
                <ArrowRight size={14} />
              </a>
            </div>
            {result.failure != null && (
              <ErrorBox
                message={
                  label(record(result.failure).stage) +
                  ' · ' +
                  label(record(result.failure).error)
                }
              />
            )}
            <div className="stage-list">
              {stages.map((s, i) => (
                <details key={i}>
                  <summary>
                    <span className="stage-num">
                      {String(i + 1).padStart(2, '0')}
                    </span>
                    <b>{label(s.stage)}</b>
                    <span>{label(s.model)}</span>
                    <small>{duration(s.latency_ms)}</small>
                    <ChevronDown size={14} />
                  </summary>
                  <p className="completion-text">
                    {label(s.content, 'No response text returned.')}
                  </p>
                  <Raw value={s.usage} title="Stage usage" />
                </details>
              ))}
            </div>
            <h3>Final report</h3>
            <p className="completion-text">{label(result.report)}</p>
            {rows(result.evidence).length > 0 && (
              <div>
                <h3>Evidence</h3>
                {rows(result.evidence).map((r, i) => (
                  <details className="raw" key={i}>
                    <summary>{label(r.title, label(r.id))}</summary>
                    <p>{label(r.text)}</p>
                  </details>
                ))}
              </div>
            )}
            <Raw title="Workflow usage" value={result.usage} />
          </div>
        ) : (
          <Empty
            icon={Workflow}
            title={
              busy ? 'Workflow in progress' : 'No workflow run in this session'
            }
          >
            {busy
              ? 'Stage traces are available in the request log as they complete.'
              : 'Run a question to see model choices and evidence for each stage.'}
          </Empty>
        )}
      </Section>
    </>
  )
}
