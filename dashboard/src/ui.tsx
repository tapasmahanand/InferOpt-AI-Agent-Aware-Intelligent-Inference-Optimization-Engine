import { useEffect, useRef, type ReactNode } from 'react'
import {
  ArrowUpRight,
  Box,
  ChevronRight,
  X,
  Waypoints,
  type LucideIcon,
} from 'lucide-react'

export function Logo() {
  return (
    <span className="logo">
      <svg viewBox="0 0 38 38" fill="none" aria-hidden="true">
        <path fill="currentColor" d="M2 27 14 6h7L9 27zm12 5L26 11h7L21 32z" />
      </svg>
      <strong>
        InferOpt<span> AI</span>
      </strong>
    </span>
  )
}
export function Empty({
  title,
  children,
  icon: Icon = Box,
  action,
}: {
  title: string
  children?: ReactNode
  icon?: LucideIcon
  action?: ReactNode
}) {
  return (
    <div className="empty">
      <span className="empty-icon">
        <Icon size={21} />
      </span>
      <strong>{title}</strong>
      {children && <p>{children}</p>}
      {action}
    </div>
  )
}
export function Section({
  title,
  subtitle,
  action,
  children,
  className = '',
}: {
  title: string
  subtitle?: ReactNode
  action?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <section className={'panel ' + className}>
      <div className="panel-head">
        <div>
          <h2>{title}</h2>
          {subtitle && <p>{subtitle}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  )
}
export function Midlink({ children, to }: { children: ReactNode; to: string }) {
  return (
    <a className="midlink" href={'#' + to}>
      {children}
      <ArrowUpRight size={14} />
    </a>
  )
}
export function Pill({
  children,
  tone = 'neutral',
}: {
  children: ReactNode
  tone?: string
}) {
  return <span className={'pill ' + tone}>{children}</span>
}
export function Status({ value }: { value: unknown }) {
  const status = typeof value === 'string' ? value : 'Unknown'
  const ok =
    /^(ok|healthy|up|ready|closed|available|active|success|completed|exact|semantic|hit)$/i.test(
      status,
    )
  const bad = /(unavailable|error|fail|down|open|degraded|timeout)/i.test(
    status,
  )
  return (
    <Pill tone={ok ? 'good' : bad ? 'bad' : 'neutral'}>
      <i className="dot" />
      {status.replaceAll('_', ' ')}
    </Pill>
  )
}
export function Metric({
  label,
  value,
  detail,
  icon: Icon,
  tone,
}: {
  label: string
  value: string
  detail: string
  icon: LucideIcon
  tone: string
}) {
  return (
    <article className="metric">
      <div className="metric-top">
        <span>{label}</span>
        <span className={'metric-icon ' + tone}>
          <Icon size={17} strokeWidth={1.8} />
        </span>
      </div>
      <strong>{value}</strong>
      <small>{detail}</small>
    </article>
  )
}
export function Modal({
  title,
  children,
  onClose,
  wide = false,
}: {
  title: string
  children: ReactNode
  onClose: () => void
  wide?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const el = ref.current
    el?.showModal()
    return () => el?.close()
  }, [])
  return (
    <dialog
      className={'modal ' + (wide ? 'wide' : '')}
      ref={ref}
      onCancel={(e) => {
        e.preventDefault()
        onClose()
      }}
      onClick={(e) => {
        if (e.target === ref.current) onClose()
      }}
    >
      <div className="modal-head">
        <h2>{title}</h2>
        <button className="iconbtn" aria-label="Close dialog" onClick={onClose}>
          <X size={19} />
        </button>
      </div>
      {children}
    </dialog>
  )
}
export function Raw({
  value,
  title = 'View JSON',
}: {
  value: unknown
  title?: string
}) {
  return (
    <details className="raw">
      <summary>
        {title}
        <ChevronRight size={14} />
      </summary>
      <pre>{JSON.stringify(value, null, 2)}</pre>
    </details>
  )
}
export function Definition({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="defs">
      {items.map(([name, value]) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  )
}
export function RunLink() {
  return (
    <a href="#playground" className="midlink">
      Open playground
      <ArrowUpRight size={14} />
    </a>
  )
}
export function BlankDecision() {
  return (
    <Empty
      title="No routing decision yet"
      icon={Waypoints}
      action={<RunLink />}
    >
      Run an inference to inspect its candidate estimates.
    </Empty>
  )
}
