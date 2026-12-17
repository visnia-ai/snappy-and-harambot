// The robot's background programs ([[studio.services]] in robot.toml), e.g. Harambot's AI bridge: running or not, and
// each one's panel: its lines, a pairing QR code, a copy button and its actions (studio/services.py).
import { useEffect, useState } from 'react'
import { api } from '../api'
import { Section } from '../components/ui'
import type { ServiceInfo, ServicePanel } from '../types'

function useServices(rid: string) {
  const [services, setServices] = useState<ServiceInfo[] | null>(null)
  const [tick, setTick] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    let timer: number
    const poll = async () => {
      try {
        const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(160_000)])
        const list = await api.services(rid, signal)
        if (!controller.signal.aborted) setServices(list)
      } catch {
        /* keep the last answer */
      }
      if (!controller.signal.aborted) timer = window.setTimeout(poll, 5000)
    }
    poll()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [rid, tick])
  return [services, () => setTick((t) => t + 1)] as const
}

/** A QR code from its modules ("1" dark), with the standard four-module quiet zone, black on white for any scanner. */
function QrCode({ modules, label }: { modules: string[]; label: string }) {
  const n = modules.length
  const size = n + 8
  const path = modules
    .flatMap((row, y) => [...row].map((bit, x) => (bit === '1' ? `M${x + 4} ${y + 4}h1v1h-1z` : '')))
    .join('')
  return (
    <svg className="service-qr" viewBox={`0 0 ${size} ${size}`} role="img" aria-label={label} shapeRendering="crispEdges">
      <rect width={size} height={size} fill="#fff" />
      <path d={path} fill="#000" />
    </svg>
  )
}

function Panel({ rid, service, panel, refresh }: { rid: string; service: ServiceInfo; panel: ServicePanel; refresh: () => void }) {
  const [shown, setShown] = useState(true)
  const [busy, setBusy] = useState<string | null>(null)
  const [message, setMessage] = useState('')
  const [copied, setCopied] = useState(false)
  const act = async (id: string) => {
    setBusy(id)
    setMessage('')
    try {
      const result = await api.serviceAction(rid, service.index, id)
      setMessage(result.output || (result.running ? 'Started. Finish it in the browser window that opened.' : 'Done.'))
    } catch (e) {
      setMessage(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
      refresh()
    }
  }
  const copy = async () => {
    if (!panel.copy) return
    try {
      await navigator.clipboard.writeText(panel.copy.text)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 2000)
    } catch {
      setMessage('The browser refused the clipboard.')
    }
  }
  if (panel.error) return <p className="hardware-detail" role="status">{panel.error}</p>
  return (
    <>
      {panel.lines?.map((line) => <p key={line} className="hardware-detail">{line}</p>)}
      {panel.qr && (
        <div className="service-pairing">
          {shown ? (
            <>
              <QrCode modules={panel.qr.modules} label={panel.qr.caption ?? 'Pairing code'} />
              {panel.qr.caption && <p className="muted">{panel.qr.caption}</p>}
            </>
          ) : (
            <p className="muted">Pairing code hidden.</p>
          )}
          <div className="service-actions">
            <button type="button" className={shown ? '' : 'primary'} onClick={() => setShown(!shown)}>
              {shown ? 'Hide pairing code' : 'Show pairing code'}
            </button>
            {shown && panel.copy && <button type="button" onClick={copy}>{copied ? 'Copied' : panel.copy.label}</button>}
          </div>
        </div>
      )}
      {!!panel.actions?.length && (
        <div className="service-actions">
          {panel.actions.map((a) => (
            <button key={a.id} type="button" disabled={busy !== null} onClick={() => act(a.id)}>
              {busy === a.id ? 'Starting…' : a.label}
            </button>
          ))}
        </div>
      )}
      {message && <pre className="service-output" role="status">{message}</pre>}
    </>
  )
}

export function HardwareServices({ rid }: { rid: string }) {
  const [services, refresh] = useServices(rid)
  if (!services?.length) return null
  return (
    <>
      {services.map((service) => (
        <Section key={service.index} title={service.panel?.title ?? service.name} right={service.running !== null && (
          <span className={`hardware-status ${service.running ? 'online' : 'disconnected'}`}>
            {service.running ? 'Running' : 'Not running'}
          </span>
        )}>
          {service.panel ? <Panel rid={rid} service={service} panel={service.panel} refresh={refresh} />
            : <p className="hardware-detail muted">Open Studio on this Mac (127.0.0.1) to pair a phone.</p>}
        </Section>
      ))}
    </>
  )
}
