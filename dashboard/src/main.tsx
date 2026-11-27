import { useCallback, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity,
  ArrowUpRight,
  Boxes,
  ChartNoAxesCombined,
  Check,
  ChevronDown,
  ChevronRight,
  Clock3,
  Database,
  FlaskConical,
  GitBranch,
  LayoutDashboard,
  Menu,
  Network,
  PanelTop,
  Play,
  Radio,
  RotateCw,
  Settings2,
  SquareTerminal,
  Waypoints,
  X,
  type LucideIcon,
} from 'lucide-react'
import '@fontsource/inter/latin-400.css'
import '@fontsource/inter/latin-500.css'
import '@fontsource/inter/latin-600.css'
import '@fontsource/inter/latin-700.css'
import '@fontsource/ibm-plex-mono/latin-400.css'
import './styles.css'
import {
  modeLabel,
  parseOverview,
  policies,
  request,
  visibleTraces,
  type Overview,
  type Trace,
} from './data'
import { ErrorBox, Playground, PolicyField, Workflows } from './Execution'
import { ModelsPage } from './Models'
import { Evaluation, Resources, SystemHealth } from './Monitoring'
import { OverviewPage, TraceDetail, TracesPage } from './Overview'
import { Logo, Modal } from './ui'

type Page =
  | 'overview'
  | 'playground'
  | 'workflows'
  | 'models'
  | 'traces'
  | 'resources'
  | 'evaluation'
  | 'health'
type PageInfo = {
  id: Page
  nav: string
  title: string
  description: string
  icon: LucideIcon
}
const pages: PageInfo[] = [
  {
    id: 'overview',
    nav: 'Overview',
    title: 'Gateway overview',
    description:
      'Monitor inference traffic, routing decisions, and service performance.',
    icon: LayoutDashboard,
  },
  {
    id: 'playground',
    nav: 'Playground',
    title: 'Inference playground',
    description:
      'Test a prompt against routing policies and workflow constraints.',
    icon: SquareTerminal,
  },
  {
    id: 'workflows',
    nav: 'Workflows',
    title: 'Agent workflows',
    description:
      'Inspect the path from decomposition to a verified final report.',
    icon: GitBranch,
  },
  {
    id: 'models',
    nav: 'Models',
    title: 'Model comparison',
    description:
      'Compare available models and the trade-offs behind each routing decision.',
    icon: Boxes,
  },
  {
    id: 'traces',
    nav: 'Request traces',
    title: 'Request traces',
    description: 'Follow individual requests from selection through execution.',
    icon: Waypoints,
  },
  {
    id: 'resources',
    nav: 'Cache & budgets',
    title: 'Cache & budgets',
    description: 'Track cache reuse, workflow spend, and remaining resources.',
    icon: Database,
  },
  {
    id: 'evaluation',
    nav: 'Evaluation',
    title: 'Evaluation',
    description: 'Compare measured outcomes across inference policies.',
    icon: FlaskConical,
  },
  {
    id: 'health',
    nav: 'System health',
    title: 'System health',
    description: 'Inspect gateway readiness and provider availability.',
    icon: Activity,
  },
]
function currentPage() {
  return pages.find((p) => p.id === window.location.hash.slice(1)) ?? pages[0]
}
type Preferences = { interval: number; policy: string }
function loadPrefs(): Preferences {
  try {
    const prefs = JSON.parse(
      localStorage.getItem('inferopt.console.preferences') ?? '{}',
    )
    return {
      interval: [0, 5, 15, 30].includes(prefs.interval) ? prefs.interval : 5,
      policy: policies.includes(prefs.policy) ? prefs.policy : 'pareto',
    }
  } catch {
    return { interval: 5, policy: 'pareto' }
  }
}
function PreferencesDialog({
  token,
  prefs,
  onSave,
  onClose,
}: {
  token: string
  prefs: Preferences
  onSave: (token: string, prefs: Preferences) => void
  onClose: () => void
}) {
  const [key, setKey] = useState(token),
    [interval, setIntervalValue] = useState(prefs.interval),
    [policy, setPolicy] = useState(prefs.policy)
  return (
    <Modal title="Console settings" onClose={onClose}>
      <form
        className="form-body"
        onSubmit={(e) => {
          e.preventDefault()
          onSave(key.trim(), { interval, policy })
        }}
      >
        <label>
          Gateway access token
          <input
            type="password"
            autoComplete="off"
            placeholder="Optional for a local mock gateway"
            value={key}
            onChange={(e) => setKey(e.target.value)}
          />
          <small>
            Held in memory for this tab. Use a gateway-issued bearer token.
          </small>
        </label>
        <label>
          Refresh interval
          <select
            value={interval}
            onChange={(e) => setIntervalValue(Number(e.target.value))}
          >
            <option value={0}>Manual</option>
            {[5, 15, 30].map((s) => (
              <option value={s} key={s}>
                Every {s} seconds
              </option>
            ))}
          </select>
        </label>
        <PolicyField value={policy} change={setPolicy} />
        <div className="modal-actions">
          <button type="button" className="button secondary" onClick={onClose}>
            Cancel
          </button>
          <button className="button primary">
            <Check size={15} />
            Save settings
          </button>
        </div>
      </form>
    </Modal>
  )
}
function App() {
  const [page, setPage] = useState(currentPage),
    [mobileMenu, setMobileMenu] = useState(false),
    [settings, setSettings] = useState(false)
  const [token, setToken] = useState(''),
    [prefs, setPrefs] = useState(loadPrefs),
    [data, setData] = useState<Overview | null>(null),
    [error, setError] = useState('')
  const [last, setLast] = useState<Date | null>(null),
    [version, setVersion] = useState(0),
    [loading, setLoading] = useState(true),
    [period, setPeriod] = useState(24)
  const [activeTrace, setActiveTrace] = useState<Trace | null>(null),
    [traceId, setTraceId] = useState('')
  const refresh = useCallback(() => setVersion((v) => v + 1), [])
  useEffect(() => {
    const changed = () => {
      setPage(currentPage())
      setMobileMenu(false)
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', changed)
    return () => window.removeEventListener('hashchange', changed)
  }, [])
  useEffect(() => {
    document.title = 'InferOpt · ' + page.title
  }, [page])
  useEffect(() => {
    if (!mobileMenu) return
    const escaped = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMobileMenu(false)
    }
    window.addEventListener('keydown', escaped)
    return () => window.removeEventListener('keydown', escaped)
  }, [mobileMenu])
  useEffect(() => {
    const ctrl = new AbortController()
    let pending = false
    async function load() {
      if (pending) return
      pending = true
      setLoading(true)
      try {
        const next = parseOverview(
          await request('/api/overview', token, undefined, ctrl.signal),
        )
        if (!ctrl.signal.aborted) {
          setData(next)
          setLast(new Date())
          setError('')
        }
      } catch (err) {
        if (!ctrl.signal.aborted)
          setError(
            err instanceof Error
              ? err.message
              : 'Could not connect to the gateway.',
          )
      } finally {
        pending = false
        if (!ctrl.signal.aborted) setLoading(false)
      }
    }
    void load()
    const timer = prefs.interval
      ? window.setInterval(load, prefs.interval * 1000)
      : undefined
    return () => {
      ctrl.abort()
      window.clearInterval(timer)
    }
  }, [token, prefs.interval, version])
  const traces = visibleTraces(data?.traces ?? [], period)
  const connected = data && !error,
    status = error ? 'Connection issue' : data ? 'Connected' : 'Connecting'
  const nav = (items: PageInfo[]) =>
    items.map(({ id, nav, icon: Icon }) => (
      <a
        key={id}
        href={'#' + id}
        onClick={() => setMobileMenu(false)}
        aria-current={id === page.id ? 'page' : undefined}
        className={id === page.id ? 'nav-active' : ''}
      >
        <Icon size={18} />
        {nav}
      </a>
    ))
  return (
    <div className="shell">
      <a
        className="skip"
        href="#main"
        onClick={(e) => {
          e.preventDefault()
          document.getElementById('main')?.focus()
        }}
      >
        Skip to content
      </a>
      {mobileMenu && (
        <button
          aria-label="Close navigation"
          className="scrim"
          onClick={() => setMobileMenu(false)}
        />
      )}
      <aside
        className={'sidebar ' + (mobileMenu ? 'open' : '')}
        aria-label="Sidebar"
      >
        <div className="sidebar-brand">
          <a href="#overview" aria-label="InferOpt overview">
            <Logo />
          </a>
          <button
            className="mobile-close"
            aria-label="Close menu"
            onClick={() => setMobileMenu(false)}
          >
            <X size={19} />
          </button>
        </div>
        <div className="nav-body">
          <div className="nav-section">Workspace</div>
          <nav aria-label="Workspace">{nav(pages.slice(0, 4))}</nav>
          <div className="nav-section">Observability</div>
          <nav aria-label="Observability">{nav(pages.slice(4))}</nav>
        </div>
        <div className="sidebar-bottom">
          <button
            onClick={() => {
              setSettings(true)
              setMobileMenu(false)
            }}
          >
            <Settings2 size={17} />
            Settings
          </button>
          <div className="workspace-chip">
            <span className="workspace-symbol">
              <Network size={20} />
            </span>
            <div>
              <b>Inference gateway</b>
              <small>
                <i className={'dot ' + (connected ? 'online' : '')} />
                {modeLabel(data?.mode)}
              </small>
            </div>
          </div>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <div className="crumb">
            <button
              className="mobile-menu iconbtn"
              aria-label="Open navigation"
              onClick={() => setMobileMenu(true)}
            >
              <Menu size={20} />
            </button>
            <PanelTop size={16} />
            <span>Console</span>
            <ChevronRight size={12} />
            <b>{page.nav}</b>
          </div>
          <div className="connection">
            <span
              className={
                'mode-chip ' +
                (data?.mode.toLowerCase().includes('mock') ? 'mock' : '')
              }
            >
              <Network size={13} />
              {data ? modeLabel(data.mode) : 'Gateway'}
            </span>
            <span
              className={
                'connection-status ' +
                (connected ? 'online' : error ? 'error' : '')
              }
            >
              <i className="dot" />
              {status}
            </span>
          </div>
        </header>
        <main id="main" tabIndex={-1}>
          <div className="page-head">
            <div>
              <h1>{page.title}</h1>
              <p>{page.description}</p>
            </div>
            <div className="page-actions">
              {(page.id === 'overview' || page.id === 'traces') && (
                <label className="time-filter">
                  <Clock3 size={14} />
                  <select
                    aria-label="Trace time window"
                    value={period}
                    onChange={(e) => setPeriod(Number(e.target.value))}
                  >
                    <option value={1}>Last hour</option>
                    <option value={24}>Last 24 hours</option>
                    <option value={168}>Last 7 days</option>
                    <option value={0}>All available</option>
                  </select>
                  <ChevronDown size={13} />
                </label>
              )}
              {page.id === 'overview' && (
                <a href="#playground" className="button primary">
                  <Play size={14} />
                  Run inference
                </a>
              )}
            </div>
          </div>
          {error && (
            <div className="connection-error">
              <ErrorBox
                message={
                  (data
                    ? 'Refresh failed. Showing the last snapshot. '
                    : 'Gateway connection failed. ') + error
                }
              />
              <button className="midlink" onClick={() => setSettings(true)}>
                Connection settings
                <ArrowUpRight size={14} />
              </button>
            </div>
          )}
          <div className="page-content" key={token}>
            {page.id === 'overview' && (
              <OverviewPage
                data={data}
                traces={traces}
                onTrace={setActiveTrace}
              />
            )}
            {page.id === 'traces' && (
              <TracesPage traces={traces} onTrace={setActiveTrace} />
            )}
            {page.id === 'models' && (
              <ModelsPage
                models={data?.models ?? []}
                traces={data?.traces ?? []}
                traceId={traceId}
                setTraceId={setTraceId}
              />
            )}
            {page.id === 'playground' && (
              <Playground
                key={prefs.policy}
                models={data?.models ?? []}
                token={token}
                refresh={refresh}
                defaultPolicy={prefs.policy}
                onTrace={setActiveTrace}
              />
            )}
            {page.id === 'workflows' && (
              <Workflows
                key={prefs.policy}
                token={token}
                refresh={refresh}
                defaultPolicy={prefs.policy}
              />
            )}
            {page.id === 'resources' && <Resources data={data} />}
            {page.id === 'evaluation' && (
              <Evaluation evaluation={data?.evaluation ?? null} />
            )}
            {page.id === 'health' && <SystemHealth token={token} data={data} />}
          </div>
          <footer>
            <span>
              <Radio size={13} />
              {prefs.interval
                ? 'Auto-refresh every ' + prefs.interval + 's'
                : 'Manual refresh'}
              {last ? ' · Updated ' + last.toLocaleTimeString() : ''}
            </span>
            <button
              onClick={refresh}
              aria-label="Refresh overview"
              disabled={loading}
            >
              <RotateCw size={13} className={loading ? 'spin' : ''} />
              Refresh
            </button>
          </footer>
        </main>
      </div>
      {settings && (
        <PreferencesDialog
          token={token}
          prefs={prefs}
          onClose={() => setSettings(false)}
          onSave={(next, newPrefs) => {
            if (next !== token) {
              setData(null)
              setError('')
              setLast(null)
              setActiveTrace(null)
              setTraceId('')
              setToken(next)
            }
            setPrefs(newPrefs)
            try {
              localStorage.setItem(
                'inferopt.console.preferences',
                JSON.stringify(newPrefs),
              )
            } catch {
              /* Preferences still apply in memory. */
            }
            setSettings(false)
            refresh()
          }}
        />
      )}
      {activeTrace && (
        <TraceDetail
          trace={activeTrace}
          onClose={() => setActiveTrace(null)}
          onCompare={(id) => {
            setTraceId(id)
            setActiveTrace(null)
            location.hash = 'models'
          }}
        />
      )}
    </div>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
