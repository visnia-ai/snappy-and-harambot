// Every robot uses its own planner layout in the shared hub view. Keep the legacy Harambot drawing only as a
// fallback for checkouts without its layout; migrate remembered legacy picks to the robot's current diagram.

import { useEffect, useState } from 'react'
import { api } from '../api'
import type { PerfboardRef } from '../types'
import PerfboardLayoutTab from './PerfboardLayoutTab'
import PerfboardTab from './PerfboardTab'

const HARAMBOT = 'harambot-v1.1'
const HARAMBOT_VIEW = 'harambot-v1.1:wiring' // its hand-drawn view, beside any layout of its own

export default function HubBoards({ rid }: { rid: string }) {
  const [refs, setRefs] = useState<PerfboardRef[] | null>(null)
  const memory = `hub-board:${rid}`
  const [pick, setPick] = useState<string | null>(() => {
    try {
      return localStorage.getItem(memory)
    } catch {
      return null
    }
  })
  useEffect(() => {
    api.perfboards().then(setRefs, () => setRefs([]))
  }, [])
  if (!refs) return <div className="overlay center muted">Loading wiring…</div>

  const harambotLayout = refs.some((r) => r.rid === HARAMBOT)
  const boards = [
    ...refs.map((r) => ({ id: r.rid, label: `${r.label} · ${r.robot}` })),
    ...(!harambotLayout ? [{ id: HARAMBOT_VIEW, label: 'Harambot · hub and boards' }] : []),
  ]
  const own = boards.find((b) => b.id === rid)?.id ?? (rid === HARAMBOT ? HARAMBOT_VIEW : undefined)
  const currentPick = pick === HARAMBOT_VIEW && harambotLayout ? HARAMBOT : pick
  const chosen = boards.find((b) => b.id === currentPick)?.id ?? own ?? boards[0].id
  const switcher = (
    <select
      className="hp-board"
      aria-label="Board"
      value={chosen}
      onChange={(e) => {
        setPick(e.target.value)
        try {
          localStorage.setItem(memory, e.target.value)
        } catch {
          /* private mode: not remembered */
        }
        e.currentTarget.blur()
      }}
    >
      {boards.map((b) => (
        <option key={b.id} value={b.id}>
          {b.label}
        </option>
      ))}
    </select>
  )
  return chosen === HARAMBOT_VIEW ? (
    <PerfboardTab key={chosen} switcher={switcher} />
  ) : (
    <PerfboardLayoutTab key={chosen} rid={chosen} switcher={switcher} />
  )
}
