// Build: what crab-bot's static viewer page showed, for every robot. The bill of materials (the priced one when the
// robot has it, and the bought and printed parts counted from the CAD with where each model comes from), the link
// tree, and the robot's documents (README, spec, docs/*.md) rendered with their pictures.

import { marked } from 'marked'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { Section, Stat } from '../components/ui'
import type { Robot } from '../robot'
import type { BomInfo, DocInfo, PricedItem } from '../types'

type View = { kind: 'bom' } | { kind: 'links' } | { kind: 'doc'; path: string }

const eur = (v: number | null | undefined) => (v == null ? '-' : `€${Number(v).toFixed(2).replace(/\.00$/, '')}`)
const AVAIL: Record<string, [string, string]> = {
  ok: ['good', 'EU stock'],
  ship: ['good', 'ships to EU'],
  import: ['warn', 'import (China)'],
  check: ['warn', 'check stock'],
  pending: ['warn', 'pending'],
  no: ['bad', 'not sold'],
}
const SOURCE: Record<string, [string, string]> = {
  'maker-step': ['good', "maker's STEP"],
  'third-party-step': ['good', 'third-party STEP'],
  standard: ['good', 'standard part'],
  drawing: ['warn', 'drawn from a drawing'],
  placeholder: ['bad', 'placeholder'],
}

/** `rel` (a link in a document at `base`) as a path relative to the robot's folder; null if it leaves it or is a URL. */
function resolve(base: string, rel: string): string | null {
  if (/^[a-z]+:/i.test(rel) || rel.startsWith('//') || rel.startsWith('#')) return null
  const parts = rel.startsWith('/') ? [] : base.split('/').slice(0, -1)
  for (const p of rel.split('#')[0].split('?')[0].split('/')) {
    if (!p || p === '.') continue
    if (p === '..') {
      if (!parts.length) return null
      parts.pop()
    } else parts.push(decodeURIComponent(p))
  }
  return parts.join('/')
}

function Markdown({ path, onOpen }: { path: string; onOpen: (path: string) => void }) {
  const [text, setText] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    setText(null)
    setError(null)
    api.doc(path).then(
      (d) => setText(d.text),
      (e) => setError(String(e)),
    )
  }, [path])
  const html = useMemo(() => (text == null ? '' : (marked.parse(text, { async: false }) as string)), [text])
  useEffect(() => {
    const el = box.current
    if (!el) return
    el.querySelectorAll('script, iframe').forEach((n) => n.remove())
    el.querySelectorAll('img').forEach((img) => {
      const src = img.getAttribute('src') ?? ''
      const local = resolve(path, src)
      if (local != null) img.src = api.buildFile(local)
      img.loading = 'lazy'
    })
    el.querySelectorAll('a').forEach((a) => {
      const href = a.getAttribute('href') ?? ''
      const local = resolve(path, href)
      if (local != null && local.toLowerCase().endsWith('.md')) {
        a.onclick = (e) => {
          e.preventDefault()
          onOpen(local)
        }
      } else if (local != null && /\.(png|jpe?g|svg|gif|webp|pdf)$/i.test(local)) {
        a.href = api.buildFile(local)
        a.target = '_blank'
      } else if (!href.startsWith('#')) {
        a.target = '_blank'
        a.rel = 'noopener'
      }
    })
  }, [html, path, onOpen])
  if (error) return <div className="error">{error}</div>
  if (text == null) return <div className="muted">Loading {path}…</div>
  return <div className="markdown" ref={box} dangerouslySetInnerHTML={{ __html: html }} />
}

function PricedTable({ bom }: { bom: BomInfo }) {
  const priced = bom.priced!
  const inCad = new Map(bom.lines.map((l) => [l.key, l.qty]))
  return (
    <>
      <div className="table-wrap">
        <table className="data">
          <thead>
            <tr>
              <th>Part</th>
              <th className="num">Qty</th>
              <th className="num" title="How many the CAD has (parts export)">In CAD</th>
              <th className="num">Unit</th>
              <th className="num">Line</th>
              <th>Availability</th>
              <th>Where</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            {priced.categories.map((cat) => (
              <PricedCategory key={cat.name} name={cat.name} subtotal={cat.subtotal} items={cat.items} inCad={inCad} />
            ))}
            <tr className="total">
              <td colSpan={4}>Total</td>
              <td className="num">{eur(priced.total_eur)}</td>
              <td colSpan={3} className="muted">
                {priced.total_note}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      {priced.footnote && <p className="muted small">{priced.footnote}</p>}
    </>
  )
}

function PricedCategory({ name, subtotal, items, inCad }: { name: string; subtotal: number; items: PricedItem[]; inCad: Map<string, number> }) {
  return (
    <>
      <tr className="cat">
        <td colSpan={8}>
          {name} · {eur(subtotal)}
        </td>
      </tr>
      {items.map((it, i) => {
        const a = AVAIL[it.availability] ?? ['warn', it.availability]
        const cad = it.key ? inCad.get(it.key) : undefined
        return (
          <tr key={i}>
            <td>{it.name}</td>
            <td className="num">{it.qty}</td>
            <td className={`num ${cad != null && cad !== it.qty ? 'warn' : 'muted'}`} title={cad != null && cad !== it.qty ? 'the CAD has another number' : ''}>
              {cad ?? ''}
            </td>
            <td className="num">{eur(it.unit_eur)}</td>
            <td className="num">{eur(it.line_eur)}</td>
            <td>
              <span className={`badge ${a[0]}`}>{a[1]}</span>
              {it.verified === false && <span className="muted"> est.</span>}
            </td>
            <td>{it.url ? <a href={it.url} target="_blank" rel="noopener">{it.shop}</a> : it.shop}</td>
            <td className="notes">{it.notes}</td>
          </tr>
        )
      })}
    </>
  )
}

function CadLines({ bom }: { bom: BomInfo }) {
  return (
    <div className="table-wrap">
      <table className="data">
        <thead>
          <tr>
            <th>BOM line</th>
            <th className="num">Qty</th>
            <th>Kinds</th>
            <th>Model</th>
            <th className="num">Unit</th>
          </tr>
        </thead>
        <tbody>
          {bom.lines.map((l) => {
            const s = l.source ? (SOURCE[l.source.kind] ?? ['warn', l.source.kind]) : null
            const extra = Object.entries(l.kinds).filter(([k]) => k === 'horn')
            return (
              <tr key={l.key}>
                <td title={l.parts.join('\n')}>{l.priced?.name ?? l.key}</td>
                <td className="num">
                  {l.qty}
                  {extra.map(([k, n]) => (
                    <span key={k} className="muted"> +{n} {k}</span>
                  ))}
                </td>
                <td className="muted">{Object.keys(l.kinds).filter((k) => k !== 'horn').join(', ')}</td>
                <td title={[l.source?.note, l.source?.file, l.source?.searched].filter(Boolean).join('\n')}>
                  {s ? <span className={`badge ${s[0]}`}>{s[1]}</span> : <span className="badge bad">not recorded</span>}
                  {l.source?.url && (
                    <a className="small-inline" href={l.source.url} target="_blank" rel="noopener">
                      {' '}
                      source
                    </a>
                  )}
                  {l.source?.standard && <span className="muted small-inline"> {l.source.standard}</span>}
                </td>
                <td className="num">{l.priced ? eur(l.priced.unit_eur) : ''}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function Bom({ bom }: { bom: BomInfo | null }) {
  if (!bom) return <div className="muted">Loading the bill of materials…</div>
  const printedByLink = new Map<string, string[]>()
  for (const p of bom.printed) printedByLink.set(p.link, [...(printedByLink.get(p.link) ?? []), p.name])
  return (
    <>
      {bom.priced && (
        <Section title="Parts and cost" right={<span className="muted">{bom.priced_file}</span>}>
          <PricedTable bom={bom} />
        </Section>
      )}
      {bom.priced_error && <div className="error">{bom.priced_error}</div>}
      <Section
        title="Bought parts in the CAD"
        right={<span className="muted">{bom.parts_file ?? 'no parts export'}{bom.sources_file ? ` · models: ${bom.sources_file}` : ''}</span>}
      >
        {bom.has_parts ? (
          <CadLines bom={bom} />
        ) : (
          <div className="muted">No parts export yet: .venv/bin/python -m tools.export_parts {'<design>'} (Harambot v1.1: robots/harambot-v1.1/export_parts.py).</div>
        )}
        {bom.sources_not_in_cad.length > 0 && (
          <div className="muted small">Model sources recorded for lines the CAD does not have: {bom.sources_not_in_cad.join(', ')}</div>
        )}
      </Section>
      {bom.printed.length > 0 && (
        <Section title={`Printed parts (${bom.printed.length}, PLA Basic on the P1S)`}>
          <div className="printed">
            {[...printedByLink.entries()].map(([link, names]) => (
              <div key={link} className="printed-link">
                <div className="muted">{link}</div>
                <div className="chips">
                  {names.map((n) => (
                    <span key={n} className="chip">
                      {n}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </Section>
      )}
    </>
  )
}

function LinkTree({ robot }: { robot: Robot | null }) {
  if (!robot) return <div className="muted">The link tree needs the robot's model, which is not loaded.</div>
  const m = robot.model
  const joint = (b: number) => m.joints.filter((j) => j.body === b && j.type !== 0).map((j) => j.name).join(', ')
  return (
    <Section title={`Links (${m.nbody - 1}), ${(m.total_mass * 1000).toFixed(0)} g`}>
      <table className="data">
        <thead>
          <tr>
            <th>Link</th>
            <th>Joint</th>
            <th className="num">Mass</th>
            <th className="num">Parts</th>
          </tr>
        </thead>
        <tbody>
          {m.bodies.slice(1).map((b) => (
            <tr key={b.id}>
              <td style={{ paddingLeft: 6 + (robot.bodyDepth[b.id] - 1) * 14 }}>{b.name}</td>
              <td className="muted">{joint(b.id)}</td>
              <td className="num">{(b.mass * 1000).toFixed(1)} g</td>
              <td className="num">{robot.parts ? robot.parts.info.filter((p) => p.body === b.id).length : (b.cad?.parts.length ?? '')}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  )
}

export function BuildTab({ rid, robot }: { rid: string; robot: Robot | null }) {
  const [docs, setDocs] = useState<DocInfo[] | null>(null)
  const [bom, setBom] = useState<BomInfo | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [view, setView] = useState<View>({ kind: 'bom' })
  useEffect(() => {
    api.docs().then(setDocs, (e) => setError(String(e)))
    api.bom().then(setBom, (e) => setError(String(e)))
  }, [rid])

  const s = bom?.summary
  const stance = (s?.stance ?? {}) as Record<string, number | string>
  const servo = s?.servo ?? {}
  const rated = servo.rated_nm || servo.stall_nm
  const bought = bom?.lines.reduce((a, l) => a + l.qty, 0) ?? 0
  const open = useCallback((path: string) => setView({ kind: 'doc', path }), [])
  const page = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (page.current) page.current.scrollTop = 0
  }, [view])

  return (
    <div className="tab-layout">
      <aside className="panel left">
        <Section title="Build">
          <ul className="list">
            <li className={view.kind === 'bom' ? 'selected' : ''} onClick={() => setView({ kind: 'bom' })}>
              Bill of materials
            </li>
            <li className={view.kind === 'links' ? 'selected' : ''} onClick={() => setView({ kind: 'links' })}>
              Link tree
            </li>
          </ul>
        </Section>
        <Section title="Documents">
          {error && <div className="error">{error}</div>}
          {!docs && !error && <div className="muted">Loading…</div>}
          {docs?.length === 0 && <div className="muted">No documents.</div>}
          <ul className="list">
            {docs?.map((d) => (
              <li key={d.path} className={view.kind === 'doc' && view.path === d.path ? 'selected' : ''} onClick={() => open(d.path)}>
                <div className="list-main">
                  <span className="grow">{d.title}</span>
                </div>
                <div className="muted small-inline">{d.path}</div>
              </li>
            ))}
          </ul>
        </Section>
      </aside>
      <div className="viewport scroll" ref={page}>
        <div className="page">
          {view.kind === 'bom' && <Bom bom={bom} />}
          {view.kind === 'links' && <LinkTree robot={robot} />}
          {view.kind === 'doc' && <Markdown path={view.path} onOpen={open} />}
        </div>
      </div>
      <aside className="panel right">
        <Section title="At a glance">
          <div className="stats-grid">
            {bom?.priced && <Stat label="parts cost" value={eur(bom.priced.total_eur)} />}
            {robot && <Stat label="mass (model)" value={`${(robot.model.total_mass * 1000).toFixed(0)} g`} />}
            {s?.total_g != null && <Stat label="mass (CAD)" value={`${Math.round(s.total_g)} g`} />}
            {bom?.has_parts && <Stat label="bought parts" value={bought} />}
            {bom?.has_parts && <Stat label="printed parts" value={bom.printed.length} />}
            {robot && <Stat label="joints" value={robot.model.joints.filter((j) => j.type !== 0).length} />}
          </div>
          {bom?.priced?.range_note && <div className="muted small">{bom.priced.range_note}</div>}
        </Section>
        {s?.stance && (
          <Section title="Standing test (MuJoCo, summary.json)">
            <dl className="props">
              {stance.base_height_mm != null && (
                <>
                  <dt>Body height</dt>
                  <dd>{String(stance.base_height_mm)} mm</dd>
                </>
              )}
              {stance.tilt_deg != null && (
                <>
                  <dt>Tilt</dt>
                  <dd>{String(stance.tilt_deg)}°</dd>
                </>
              )}
              {stance.max_torque_nm != null && (
                <>
                  <dt>Max joint torque</dt>
                  <dd>
                    {String(stance.max_torque_nm)} N·m{rated ? ` (${Math.round((100 * Number(stance.max_torque_nm)) / rated)}% of ${servo.rated_nm ? 'rated' : 'stall'})` : ''}
                  </dd>
                </>
              )}
              {stance.worst_joint != null && (
                <>
                  <dt>Worst joint</dt>
                  <dd>{String(stance.worst_joint)}</dd>
                </>
              )}
              {Array.isArray(s.issues) && (
                <>
                  <dt>Self-collisions at rest</dt>
                  <dd>{s.issues.length || 'none'}</dd>
                </>
              )}
            </dl>
          </Section>
        )}
      </aside>
    </div>
  )
}
