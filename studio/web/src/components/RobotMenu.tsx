// The "<Robot> Studio" title with a chevron: a menu of every robot of the repository (/api/robots). One studio serves
// them all, so picking one switches the page to it (no reload, no other process).

import { useEffect, useRef, useState } from 'react'
import type { RobotEntry } from '../types'

function Chevron({ open }: { open: boolean }) {
  return (
    <svg className={`chevron ${open ? 'open' : ''}`} width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
      <path d="M2.5 4.5 6 8l3.5-3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

// What each robot can do in the studio, by how it is connected (its robot.toml's [studio] adapter): a short badge
// and the tooltip that explains it.
const KIND: Record<string, [string, string]> = {
  robogym: ['robogym training', "Trained with the repository's shared trainer (robogym): every tab, Training and Policies included."],
  design: ['no training yet', 'CAD, build sheet, electronics and checks; no gym manifest yet, so no Training or Policies tab.'],
}
const CONCEPT = 'No CAD model yet: its Electronics (wiring, board assembly, parts), Build and Checks tabs only.'
const OWN: [string, string] = ['own training', "Brings its own Studio code and training scripts (Mico: SB3 on the CPU, Brax on a GPU), not robogym."]

export function RobotMenu({
  name,
  current,
  robots,
  error,
  onOpen,
  onPick,
}: {
  name: string
  current: string | null
  robots: RobotEntry[] | null
  error: string | null
  onOpen: () => void
  onPick: (id: string) => void
}) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    onOpen() // loaded / failed states change while the studio runs
    const outside = (e: MouseEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false)
    }
    const key = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    window.addEventListener('mousedown', outside)
    window.addEventListener('keydown', key)
    return () => {
      window.removeEventListener('mousedown', outside)
      window.removeEventListener('keydown', key)
    }
  }, [open, onOpen])

  return (
    <div className="robot-menu" ref={box}>
      <button className="brand" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)} title="Switch robot">
        {name} <span>Studio</span>
        <Chevron open={open} />
      </button>
      {open && (
        <div className="robot-menu-list" role="menu">
          <div className="robot-menu-title">Robots</div>
          {error && <div className="error small">{error}</div>}
          {!robots && !error && <div className="muted small robot-menu-empty">Looking for robots…</div>}
          {robots?.map((r) => {
            const here = r.id === current
            return (
              <button
                key={r.id}
                role="menuitemradio"
                aria-checked={here}
                className={`robot-menu-item ${here ? 'current' : ''}`}
                title={r.error ?? undefined}
                onClick={() => {
                  setOpen(false)
                  if (!here) onPick(r.id)
                }}
              >
                <span className="check">{here ? '✓' : ''}</span>
                <span className="grow">
                  <span className="robot-name">{r.name}</span>
                  <span className="muted small">{r.design ?? r.project}</span>
                </span>
                {r.error && /no model yet/.test(r.error) ? (
                  <span className="badge" title={CONCEPT}>
                    concept
                  </span>
                ) : r.error ? (
                  <span className="badge bad" title={r.error}>
                    {/not built yet/.test(r.error) ? 'model not built' : 'model failed'}
                  </span>
                ) : (
                  <span className={`badge ${r.loaded ? 'live' : ''}`} title={(KIND[r.adapter] ?? OWN)[1]}>
                    {(KIND[r.adapter] ?? OWN)[0]}
                  </span>
                )}
              </button>
            )
          })}
        </div>
      )}
    </div>
  )
}
