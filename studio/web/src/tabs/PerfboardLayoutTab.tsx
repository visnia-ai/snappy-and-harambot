import { useEffect, useRef, useState, type ReactNode } from 'react'
import { api } from '../api'
import { layoutPiece, mountPerfboardLayout } from '../three/perfboardLayout'
import type { PerfboardDoc } from '../types'
import './perfboard.css'

/** A robot's hub perfboard in 3D, from its Perfboard Planner layout (electronics.json's `perfboard`, read fresh). */
export default function PerfboardLayoutTab({ rid, switcher }: { rid: string; switcher?: ReactNode }) {
  const root = useRef<HTMLDivElement>(null)
  const [doc, setDoc] = useState<PerfboardDoc | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let alive = true
    setDoc(null)
    setError(null)
    api.perfboard(rid).then(
      (d) => alive && setDoc(d),
      (e) => alive && setError(e instanceof Error ? e.message : String(e)),
    )
    return () => {
      alive = false
    }
  }, [rid])

  useEffect(() => {
    if (!root.current || !doc) return
    try {
      return mountPerfboardLayout(root.current, doc)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause))
    }
  }, [doc])

  const size = doc ? layoutPiece(doc) : null
  return (
    <div className="perfboard-tab" ref={root}>
      <div className="hp-toolbar">
        <span className="hp-title">
          {doc?.name ?? 'Hub'}
          {size && <span className="muted">{size.w.toFixed(0)} × {size.h.toFixed(0)} mm</span>}
          {switcher}
        </span>
        <div className="hp-actions">
          <div className="hp-sides" role="group" aria-label="Board side">
            <button type="button" data-side="top" aria-pressed="true">Top</button>
            <button type="button" data-side="bottom" aria-pressed="false">Underside</button>
          </div>
          <label className="hp-sr-only" htmlFor="perfboard-layout-inspect">Inspect a part, wire, net or solder joint</label>
          <select id="perfboard-layout-inspect" className="hp-inspect" defaultValue="all">
            <option value="all">All wiring</option>
          </select>
        </div>
      </div>
      <div className="hp-stage">
        <div className="hp-side" aria-hidden="true" />
        <div className="hp-labels" aria-hidden="true" />
        <div className="hp-loading muted">{doc ? 'Preparing the board…' : 'Loading the layout…'}</div>
        {error && <div className="hp-error" role="alert">3D view unavailable: {error}</div>}
        <div className="hp-hint" aria-hidden="true">Drag to rotate · Scroll to zoom · Right-drag to pan</div>
      </div>
      <div className="hp-detail" aria-live="polite" aria-atomic="true">
        <span className="hp-detail-name">{doc?.name ?? ''}</span>
        <span className="hp-detail-text muted">Select a part, wire or silver joint, or a net in the menu, to see what it is and what it joins.</span>
      </div>
      <div className="hp-foot muted">
        {doc?.status ?? 'Drawn from the Perfboard Planner layout (tools/perfboard.html)'} · heights from the parts' sizes,
        wire diameters estimated
      </div>
    </div>
  )
}
