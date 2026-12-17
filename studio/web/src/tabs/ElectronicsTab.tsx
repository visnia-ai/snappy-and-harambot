// Electronics tab: the robot's wiring as a left-to-right diagram (power sources on the left, what they feed to the
// right) and the parts list with shop links. Everything comes from the robot's electronics.json (beside its
// robot.toml, or [studio] electronics there, or the adapter's Robot.electronics); it needs no model, so a robot still
// at the concept stage has one too.
// Clicking a block shows what it is, what it connects to and the parts it is made of; clicking a wire shows the wires,
// plugs and leads it is made of. Every part to buy belongs to a block or a wire: one that belongs to neither is flagged.
// When electronics.json names a `bench`, a second view shows the board assembly: the boards and every wire in 3D, and
// the bench's pictures (BenchView). When it names a `perfboard` (a tools/perfboard.html layout), a third shows the hub
// in 3D (HubBoards, which can also show the other robots' hubs). Harambot's tab is its hub view alone.

import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { Section, Segmented, Toggle } from '../components/ui'
import type { Electronics } from '../types'
import { BenchView } from './BenchView'

const HubBoards = lazy(() => import('./HubBoards'))

type Component = Electronics['components'][number]
type Connection = Electronics['connections'][number]

const BOX_W = 176
const BOX_H = 52
const COL_GAP = 64
const ROW_GAP = 12
const MIN_SCALE = 0.6 // below this the diagram scrolls sideways instead of shrinking
const PAD = 24

/** Wire kinds: colour and legend label. */
const WIRES: Record<string, { color: string; label: string }> = {
  charge: { color: '#ffb703', label: 'Charging' },
  battery: { color: '#ff5f6d', label: 'Battery power (7.4 V)' },
  power5v: { color: '#ff9f43', label: '5 V power' },
  bus: { color: '#3ddc84', label: 'Servo bus (power + data)' },
  data: { color: '#4f8cff', label: 'Data / signal' },
  audio: { color: '#c77dff', label: 'Audio' },
}
const wire = (kind: string) => WIRES[kind] ?? { color: '#8592a3', label: kind }

/** Block kinds: the coloured strip on the left of each block. */
const KINDS: Record<string, string> = {
  power: '#ff5f6d',
  control: '#4f8cff',
  actuator: '#3ddc84',
  sensor: '#2ec4d6',
  display: '#f72585',
  audio: '#c77dff',
}

/** Column of each block: the longest chain of connections leading to it. */
function columns(comps: Component[], conns: Connection[]): Map<string, number> {
  const col = new Map(comps.map((c) => [c.id, 0]))
  for (let pass = 0; pass < comps.length; pass++) {
    let changed = false
    for (const e of conns) {
      const d = (col.get(e.from) ?? 0) + 1
      if (col.has(e.to) && d > col.get(e.to)!) {
        col.set(e.to, d)
        changed = true
      }
    }
    if (!changed) break
  }
  // Blocks nothing feeds (a battery, a memory card) sit just left of what they feed, not at the far left.
  for (const c of comps) {
    if (conns.some((e) => e.to === c.id)) continue
    const targets = conns.filter((e) => e.from === c.id).map((e) => col.get(e.to) ?? 1)
    if (targets.length) col.set(c.id, Math.max(0, Math.min(...targets) - 1))
  }
  return col
}

function layout(data: Electronics) {
  const col = columns(data.components, data.connections)
  const byCol: Component[][] = []
  for (const c of data.components) (byCol[col.get(c.id)!] ??= []).push(c)
  const tallest = Math.max(...byCol.map((cs) => cs?.length ?? 0))
  const height = PAD * 2 + tallest * BOX_H + (tallest - 1) * ROW_GAP
  const pos = new Map<string, { x: number; y: number }>()
  // Order each column by where its blocks' sources sit, so wires cross as little as possible.
  const row = new Map<string, number>()
  byCol.forEach((cs, k) => {
    if (!cs) return
    if (k > 0) {
      const key = (c: Component) => {
        const src = data.connections.filter((e) => e.to === c.id && row.has(e.from)).map((e) => row.get(e.from)!)
        return src.length ? src.reduce((a, b) => a + b, 0) / src.length : 0
      }
      cs.sort((a, b) => key(a) - key(b))
    }
    cs.forEach((c, i) => row.set(c.id, (i + 0.5) / cs.length))
  })
  byCol.forEach((cs, k) => {
    if (!cs) return
    const h = cs.length * BOX_H + (cs.length - 1) * ROW_GAP
    cs.forEach((c, i) => pos.set(c.id, { x: PAD + k * (BOX_W + COL_GAP), y: (height - h) / 2 + i * (BOX_H + ROW_GAP) }))
  })
  return { pos, width: PAD * 2 + byCol.length * BOX_W + (byCol.length - 1) * COL_GAP, height }
}

const euro = (v: number) => `€${v.toFixed(2)}`

export function ElectronicsTab({ rid, name }: { rid: string; name: string }) {
  if (rid === 'harambot-v1.1') {
    return <Suspense fallback={<div className="overlay center muted">Loading wiring…</div>}><HubBoards rid={rid} /></Suspense>
  }
  return <ElectronicsDiagram rid={rid} name={name} />
}

function ElectronicsDiagram({ rid, name }: { rid: string; name: string }) {
  const [data, setData] = useState<Electronics | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [hoverWire, setHoverWire] = useState<number | null>(null)
  const [showOptional, setShowOptional] = useState(true)
  const [view, setView] = useState<'diagram' | 'bench' | 'hub'>('diagram')
  const [benchPart, setBenchPart] = useState<string | null>(null)
  const [selWire, setSelWire] = useState<number | null>(null)
  const variantKey = `electronics-variant:${rid}`
  const [variant, setVariantState] = useState<string | null>(() => {
    try {
      return localStorage.getItem(variantKey)
    } catch {
      return null
    }
  })
  const setVariant = (v: string) => {
    setVariantState(v)
    setSelected(null)
    setSelWire(null)
    try {
      localStorage.setItem(variantKey, v)
    } catch {
      /* private mode: not remembered */
    }
  }
  const pick = (id: string | null) => {
    setSelected(id)
    setSelWire(null)
  }
  const pickWire = (i: number | null) => {
    setSelWire(i)
    setSelected(null)
  }
  const box = useRef<HTMLDivElement>(null)
  const [boxWidth, setBoxWidth] = useState(0)
  useEffect(() => {
    const el = box.current
    if (!el) return
    const ro = new ResizeObserver(() => setBoxWidth(el.clientWidth))
    ro.observe(el)
    return () => ro.disconnect()
  })

  useEffect(() => {
    api.electronics().then(setData, (e) => setError(String(e)))
  }, [rid])

  // Keep what belongs to the chosen variant; with optional parts hidden, also drop their blocks, wires and parts.
  const active = data?.variants?.some((v) => v.id === variant) ? variant : data?.variants?.[0]?.id ?? null
  const shown = useMemo(() => {
    if (!data) return data
    const inVariant = (x: { variants?: string[] }) => !x.variants || active == null || x.variants.includes(active)
    const keep = (x: { variants?: string[]; optional?: boolean }) => inVariant(x) && (showOptional || !x.optional)
    const comps = data.components.filter(keep)
    const ids = new Set(comps.map((c) => c.id))
    return {
      ...data,
      components: comps,
      connections: data.connections.filter((e) => inVariant(e) && ids.has(e.from) && ids.has(e.to)),
      parts: data.parts.filter(keep),
      notes: data.notes?.filter((n) => typeof n === 'string' || inVariant(n)),
    }
  }, [data, showOptional, active])
  const geo = useMemo(() => (shown ? layout(shown) : null), [shown])

  if (error)
    return (
      <div className="overlay center muted">
        {/* one block: the overlay is a flex box, which would lay each text run and code tag out as a column */}
        <p style={{ maxWidth: '36em', textAlign: 'center', lineHeight: 1.6 }}>
          {error.startsWith('Error: no electronics description') ? (
            <>
              No electronics for {name} yet: write <code>electronics.json</code> beside its <code>robot.toml</code>.
              The format is in <code>studio/README.md</code> (electronics); <code>robots/harambot-v1.1/electronics.json</code>{' '}
              is an example.
            </>
          ) : (
            <>Could not read the electronics of {name}: {error}</>
          )}
        </p>
      </div>
    )
  if (!data || !shown || !geo) return <div className="overlay center muted">Loading electronics…</div>

  const scale = boxWidth ? Math.min(1, Math.max(MIN_SCALE, (boxWidth - 2) / geo.width)) : 1
  const comp = new Map(shown.components.map((c) => [c.id, c]))
  const part = new Map(shown.parts.map((p) => [p.id, p]))
  const sel = selected ? comp.get(selected) ?? null : null
  const wireSel = selWire != null ? shown.connections[selWire] ?? null : null
  const selParts = new Set(sel?.parts ?? wireSel?.parts ?? [])
  const touches = (e: Connection) =>
    (selected != null && (e.from === selected || e.to === selected)) || (wireSel != null && e === wireSel)
  const wireName = (e: Connection) => `${comp.get(e.from)?.label} → ${comp.get(e.to)?.label}`
  const kindsUsed = [...new Set(shown.connections.map((e) => e.kind))]
  const priced = shown.parts.filter((p) => p.price != null)
  const cost = (ps: typeof priced) => ps.reduce((s, p) => s + p.qty * p.price!, 0)
  const total = cost(priced.filter((p) => !p.optional))
  const optionalTotal = cost(priced.filter((p) => p.optional))
  const hasOptional = data.components.some((c) => c.optional)
  const usedBy = (pid: string) => shown.components.filter((c) => c.parts?.includes(pid))
  const hasDelivery = shown.parts.some((p) => p.delivery)
  const wiresUsing = (pid: string) => shown.connections.flatMap((e, i) => (e.parts?.includes(pid) ? [i] : []))
  const unplaced = shown.parts.filter((p) => !usedBy(p.id).length && !wiresUsing(p.id).length)
  const partLink = (pid: string) => {
    const p = part.get(pid)
    return p ? (
      <li key={pid}>
        <a href={p.url} target="_blank" rel="noreferrer">
          {p.item}
        </a>
        <span className="muted">
          {' '}
          · {p.shop}
          {p.price != null ? ` · ${euro(p.price)}` : ''}
        </span>
      </li>
    ) : null
  }

  return (
    <div className="tab-layout electronics">
      <div className="elec-main">
        {shown.summary && <p className="elec-summary">{shown.summary}</p>}
        {(data.bench || data.perfboard) && (
          <div className="elec-views">
            <Segmented
              value={view}
              options={[
                { value: 'diagram' as const, label: 'Wiring diagram' },
                ...(data.bench ? [{ value: 'bench' as const, label: 'Board assembly' }] : []),
                ...(data.perfboard ? [{ value: 'hub' as const, label: 'Hub (3D)' }] : []),
              ]}
              onChange={setView}
            />
          </div>
        )}
        {view === 'bench' && <BenchView onHover={setBenchPart} />}
        {view === 'hub' && (
          <div className="elec-hub">
            <Suspense fallback={<div className="muted">Loading the hub…</div>}>
              <HubBoards rid={rid} />
            </Suspense>
          </div>
        )}
        {view === 'diagram' && data.variants && data.variants.length > 1 && (
          <div className="elec-variants">
            <Segmented
              value={active ?? ''}
              options={data.variants.map((v) => ({ value: v.id, label: v.label }))}
              onChange={setVariant}
            />
            <span className="muted">{data.variants.find((v) => v.id === active)?.detail}</span>
          </div>
        )}
        <div className="elec-legend" hidden={view !== 'diagram'}>
          {hasOptional && <Toggle label="Show optional parts" checked={showOptional} onChange={setShowOptional} />}
          {kindsUsed.map((k) => (
            <span key={k}>
              <i style={{ background: wire(k).color }} /> {wire(k).label}
            </span>
          ))}
        </div>
        <div className="elec-diagram" ref={box} hidden={view !== 'diagram'}>
          <svg
            width={geo.width * scale}
            height={geo.height * scale}
            viewBox={`0 0 ${geo.width} ${geo.height}`}
            onClick={() => pick(null)}
          >
            {shown.connections.map((e, i) => {
              const a = geo.pos.get(e.from)
              const b = geo.pos.get(e.to)
              if (!a || !b) return null
              const forward = b.x > a.x
              const x1 = forward ? a.x + BOX_W : a.x
              const x2 = forward ? b.x : b.x + BOX_W
              const y1 = a.y + BOX_H / 2
              const y2 = b.y + BOX_H / 2
              const dx = Math.max(40, Math.abs(x2 - x1) / 2) * (forward ? 1 : -1)
              const lit = touches(e) || hoverWire === i
              const dim = (selected != null && !touches(e)) || (hoverWire != null && hoverWire !== i)
              return (
                <g
                  key={i}
                  className="elec-wire"
                  onMouseEnter={() => setHoverWire(i)}
                  onMouseLeave={() => setHoverWire(null)}
                  onClick={(ev) => {
                    ev.stopPropagation()
                    pickWire(selWire === i ? null : i)
                  }}
                >
                  <path
                    d={`M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`}
                    fill="none"
                    stroke={wire(e.kind).color}
                    strokeWidth={lit ? 3.5 : 2}
                    strokeDasharray={comp.get(e.to)?.optional || comp.get(e.from)?.optional ? '5 4' : undefined}
                    opacity={dim ? 0.15 : 0.9}
                  />
                  {/* wide invisible stroke: easier to hover */}
                  <path d={`M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`} fill="none" stroke="transparent" strokeWidth={12} />
                  {/* a dot on wires that carry parts to buy (leads, wire, plugs) */}
                  {e.parts && e.parts.length > 0 && (
                    <circle cx={(x1 + x2) / 2} cy={(y1 + y2) / 2} r={lit ? 5 : 3.5} fill={wire(e.kind).color} opacity={dim ? 0.2 : 1} />
                  )}
                  {(hoverWire === i || selWire === i) && e.label && (
                    <text x={(x1 + x2) / 2} y={(y1 + y2) / 2 - 7} className="elec-wire-label" textAnchor="middle">
                      {e.label}
                    </text>
                  )}
                </g>
              )
            })}
            {shown.components.map((c) => {
              const p = geo.pos.get(c.id)!
              const on = c.id === selected
              const dim = selected != null && !on && !shown.connections.some((e) => touches(e) && (e.from === c.id || e.to === c.id))
              return (
                <g
                  key={c.id}
                  transform={`translate(${p.x},${p.y})`}
                  className={`elec-block ${on ? 'on' : ''} ${c.optional ? 'optional' : ''}`}
                  opacity={dim ? 0.35 : c.optional ? 0.6 : 1}
                  onClick={(ev) => {
                    ev.stopPropagation()
                    pick(on ? null : c.id)
                  }}
                >
                  <rect width={BOX_W} height={BOX_H} rx={8} className="elec-box" />
                  <rect width={5} height={BOX_H} rx={2} fill={KINDS[c.kind] ?? '#8592a3'} />
                  <text x={14} y={23} className="elec-label">
                    {c.label}
                    {c.qty && c.qty > 1 ? ` ×${c.qty}` : ''}
                  </text>
                  {c.where && (
                    <text x={14} y={42} className="elec-where">
                      {c.where}
                      {c.optional ? ' · optional' : ''}
                    </text>
                  )}
                </g>
              )
            })}
          </svg>
        </div>

        <Section
          title="Parts to buy"
          right={
            <span className="muted">
              {euro(total)}
              {optionalTotal > 0 ? ` + ${euro(optionalTotal)} optional` : ''}
              {priced.length < shown.parts.length ? ` + ${shown.parts.length - priced.length} unpriced` : ''}
              {unplaced.length > 0 && <span className="elec-warn"> · {unplaced.length} not in the graph</span>}
            </span>
          }
        >
          <table className="elec-parts">
            <thead>
              <tr>
                <th>Item</th>
                <th>For</th>
                <th className="num">Qty</th>
                <th className="num">Unit</th>
                <th className="num">Total</th>
                <th>Shop</th>
                {hasDelivery && <th title={data.delivery_checked ? `As quoted on ${data.delivery_checked}` : undefined}>Delivered by</th>}
              </tr>
            </thead>
            <tbody>
              {shown.parts.map((p) => (
                <tr key={p.id} className={`${selParts.has(p.id) ? 'on' : ''} ${p.optional ? 'optional' : ''}`}>
                  <td>
                    <a href={p.url} target="_blank" rel="noreferrer">
                      {p.item}
                    </a>
                    {p.optional && <span className="elec-tag">optional</span>}
                    {unplaced.includes(p) && <span className="elec-tag warn">not in the graph</span>}
                  </td>
                  <td>
                    {usedBy(p.id).map((c) => (
                      <button key={c.id} className="link" onClick={() => pick(c.id)}>
                        {c.label}
                      </button>
                    ))}
                    {wiresUsing(p.id).map((i) => (
                      <button key={`w${i}`} className="link wire" onClick={() => pickWire(i)}>
                        {wireName(shown.connections[i])}
                      </button>
                    ))}
                  </td>
                  <td className="num">{p.qty}</td>
                  <td className="num">{p.price == null ? '–' : euro(p.price)}</td>
                  <td className="num">{p.price == null ? '–' : euro(p.qty * p.price)}</td>
                  <td className="muted">{p.shop}</td>
                  {hasDelivery && <td className="elec-delivery">{p.delivery ?? '–'}</td>}
                </tr>
              ))}
            </tbody>
          </table>
          {hasDelivery && data.delivery_checked && (
            <p className="muted elec-delivery-note">Delivery dates as the shops quoted them: {data.delivery_checked}.</p>
          )}
        </Section>
      </div>

      <aside className="panel right">
        {view === 'bench' ? (
          <Section title="How to read it">
            <p className="muted">
              Every board laid out flat with every wire, coloured by what it carries. Drag to turn it, scroll to zoom,
              right-drag to pan; hover a part or a wire to name it. The pictures below are labelled; click one to open
              it full size.
            </p>
            {benchPart && <p className="bench-part">{benchPart}</p>}
          </Section>
        ) : view === 'hub' ? (
          <Section title="How to read it">
            <p className="muted">
              The hub's perfboard as its layout draws it ({typeof data.perfboard === 'string' ? data.perfboard : data.perfboard?.layout},
              saved from tools/perfboard.html), with the boards round it when the layout names them: the top
              with the headers, jumpers and leads, the underside with the bare rails. Drag to turn it, scroll to zoom;
              click a part, a wire or a silver joint, or pick one or a net in the menu, to see what it joins. The menu
              by the title shows the other robots' hubs.
            </p>
          </Section>
        ) : sel ? (
          <Section title={sel.label} right={<button className="link" onClick={() => pick(null)}>✕</button>}>
            {sel.detail && <p>{sel.detail}</p>}
            {sel.optional && <p className="muted">Optional: not needed for a first build.</p>}
            <dl className="props">
              {sel.where && (
                <>
                  <dt>Where</dt>
                  <dd>{sel.where}</dd>
                </>
              )}
              {sel.qty && (
                <>
                  <dt>Count</dt>
                  <dd>{sel.qty}</dd>
                </>
              )}
            </dl>
            <h4 className="elec-h4">Connections</h4>
            <ul className="elec-list">
              {shown.connections.filter(touches).map((e, i) => {
                const other = comp.get(e.from === sel.id ? e.to : e.from)
                return (
                  <li key={i}>
                    <i style={{ background: wire(e.kind).color }} />
                    {e.from === sel.id ? 'to ' : 'from '}
                    <button className="link" onClick={() => pick(other?.id ?? null)}>
                      {other?.label}
                    </button>
                    {e.label && <span className="muted"> · {e.label}</span>}
                    {e.parts && e.parts.length > 0 && <ul className="elec-list sub">{e.parts.map(partLink)}</ul>}
                  </li>
                )
              })}
            </ul>
            {sel.parts && sel.parts.length > 0 && (
              <>
                <h4 className="elec-h4">Parts</h4>
                <ul className="elec-list">{sel.parts.map(partLink)}</ul>
              </>
            )}
          </Section>
        ) : wireSel ? (
          <Section title={wireName(wireSel)} right={<button className="link" onClick={() => pickWire(null)}>✕</button>}>
            <p>
              <i className="elec-swatch" style={{ background: wire(wireSel.kind).color }} />
              {wire(wireSel.kind).label}
            </p>
            {wireSel.label && <p>{wireSel.label}</p>}
            <h4 className="elec-h4">Parts</h4>
            {wireSel.parts && wireSel.parts.length > 0 ? (
              <ul className="elec-list">{wireSel.parts.map(partLink)}</ul>
            ) : (
              <p className="muted">Nothing to buy: the parts at either end provide it.</p>
            )}
          </Section>
        ) : (
          <Section title="How to read it">
            <p className="muted">
              Power starts on the left and flows right. Click a block or a wire to see what it is and what to buy
              for it. A dot on a wire means it has its own parts (leads, wire, plugs).
            </p>
          </Section>
        )}
        {shown.notes && shown.notes.length > 0 && (
          <Section title="Before you wire">
            <ul className="elec-notes">
              {shown.notes.map((n, i) => (
                <li key={i}>{typeof n === 'string' ? n : n.text}</li>
              ))}
            </ul>
          </Section>
        )}
      </aside>
    </div>
  )
}
