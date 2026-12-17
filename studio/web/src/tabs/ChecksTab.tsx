// Checks: the robot's latest design-check report (checks.run's report.json): every check with its status and time,
// the findings grouped by check or by part and filtered by severity, each located on the robot in 3D (its parts
// marked, the rest faded, and a marker where the check says), the checks' pictures, and re-run buttons that start
// `checks.run <design> --quick [--only <check>]` in the background with its output live.

import { useFrame } from '@react-three/fiber'
import { useEffect, useMemo, useRef, useState, type MutableRefObject } from 'react'
import * as THREE from 'three'
import { api } from '../api'
import { bodyToWorld, centreOf, checksPose, findingPoint, locate, partIndex, SEVERITIES, type Located } from '../checks'
import { Section, Segmented, Toggle } from '../components/ui'
import { usePoll } from '../hooks'
import { forwardKinematics, newPoses } from '../kinematics'
import type { Robot } from '../robot'
import { RobotModel } from '../three/RobotModel'
import { SectionControls, useSection } from '../three/section'
import { FocusOn, Stage } from '../three/Stage'
import type { CheckResult, ChecksState, Finding } from '../types'

const SEV_LABEL: Record<string, string> = { fail: 'fail', warn: 'warn', info: 'info' }

/** report.json names some results with spaces ("centre of mass"), checks.run --only with dashes. */
const dashed = (name: string) => name.replace(/ /g, '-')

interface Row {
  name: string // as checks.run --only takes it
  result: CheckResult | null
  earlier: boolean // from an earlier run (this report did not run it)
  notRun: string | null
  seconds: number | null
}

function rows(state: ChecksState): Row[] {
  const report = state.report
  const results = new Map<string, CheckResult>()
  for (const [k, r] of Object.entries(report?.results ?? {})) results.set(dashed(k), r)
  const earlier = new Map<string, CheckResult>()
  for (const [k, r] of Object.entries(state.earlier ?? {})) earlier.set(dashed(k), r)
  const timing = new Map(Object.entries(report?.timing_s ?? {}).map(([k, v]) => [dashed(k), v]))
  const names = [...state.names]
  for (const k of [...results.keys(), ...earlier.keys()]) if (!names.includes(k)) names.push(k)
  return names.map((name) => {
    const now = results.get(name)
    const old = !now ? earlier.get(name) : undefined
    return {
      name,
      result: now ?? old ?? null,
      earlier: !!old,
      notRun: now ? null : (report?.not_run?.[name] ?? null),
      seconds: now ? (timing.get(name) ?? null) : (old?.seconds ?? null),
    }
  })
}

function counts(findings: Finding[]) {
  const c: Record<string, number> = { fail: 0, warn: 0, info: 0 }
  for (const f of findings) c[f.severity] = (c[f.severity] ?? 0) + 1
  return c
}

function ago(t: number) {
  const s = Date.now() / 1000 - t
  return s < 90 ? `${s.toFixed(0)} s` : `${(s / 60).toFixed(0)} min`
}

// ---------------------------------------------------------------------------------------------- 3D
function Marker({ poses, point }: { poses: MutableRefObject<Float64Array[]>; point: { body: number; local: THREE.Vector3 } | null }) {
  const objs = useMemo(() => {
    const group = new THREE.Group()
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.0035, 20, 14), new THREE.MeshBasicMaterial({ color: '#ffd23f', depthTest: false }))
    const halo = new THREE.Mesh(
      new THREE.SphereGeometry(0.009, 24, 16),
      new THREE.MeshBasicMaterial({ color: '#ffd23f', transparent: true, opacity: 0.28, depthTest: false, depthWrite: false }),
    )
    dot.renderOrder = halo.renderOrder = 20
    group.add(dot, halo)
    return { group, halo }
  }, [])
  const w = useMemo(() => new THREE.Vector3(), [])
  useFrame(({ clock, camera }) => {
    objs.group.visible = !!point
    if (!point || !poses.current[0]) return
    objs.group.position.copy(bodyToWorld(poses.current[0], point.body, point.local, w))
    // the same size on screen at any distance: about 1/80 of the view's height
    objs.group.scale.setScalar(Math.max(0.2, camera.position.distanceTo(objs.group.position) / 0.35))
    objs.halo.scale.setScalar(1 + 0.35 * Math.sin(clock.elapsedTime * 5))
  })
  return <primitive object={objs.group} />
}

function Viewport({
  robot,
  where,
  point,
  focus,
}: {
  robot: Robot
  where: Located | null
  point: { body: number; local: THREE.Vector3 } | null
  focus: number
}) {
  const poses = useRef<Float64Array[]>([newPoses(robot.model)])
  useMemo(() => forwardKinematics(robot.model, checksPose(robot), poses.current[0]), [robot])
  const section = useSection(robot, poses)
  const highlight = useMemo(() => (where?.parts.length ? new Set(where.parts) : null), [where])
  const bodies = useMemo(() => (where?.body != null && !where.parts.length ? new Set([where.body]) : null), [where])
  const target = useMemo(() => {
    const P = poses.current[0]
    if (point) return bodyToWorld(P, point.body, point.local, new THREE.Vector3())
    return where ? centreOf(robot, P, where, new THREE.Vector3()) : null
  }, [robot, where, point])
  return (
    <>
      <Stage gizmo>
        <RobotModel robot={robot} poses={poses} highlight={highlight} highlightBodies={bodies} ghost clipping={section.planes} />
        <Marker poses={poses} point={point} />
        <FocusOn point={target} request={focus} distance={0.45} />
      </Stage>
      <div className="viewport-tools">
        <SectionControls s={section} compact />
      </div>
    </>
  )
}

// ---------------------------------------------------------------------------------------------- tab
export function ChecksTab({ rid, robot, robotError }: { rid: string; robot: Robot | null; robotError: string | null }) {
  const [state, setState] = useState<ChecksState | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [sev, setSev] = useState<Set<string>>(() => new Set(['fail', 'warn']))
  const [query, setQuery] = useState('')
  const [only, setOnly] = useState<string | null>(null) // show this check's findings only
  const [groupBy, setGroupBy] = useState<'check' | 'part'>('check')
  const [showEarlier, setShowEarlier] = useState(true)
  const [selected, setSelected] = useState<Finding | null>(null)
  const [focus, setFocus] = useState(0)
  const [zoom, setZoom] = useState<string | null>(null) // a picture shown large
  const logRef = useRef<HTMLPreElement>(null)

  const running = !!state?.job?.running
  usePoll(
    async () => {
      try {
        setState(await api.checks())
        setError(null)
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e))
      }
    },
    running ? 1500 : 8000,
    [rid, running],
  )
  useEffect(() => {
    const el = logRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [state?.job?.log])

  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true)
    setError(null)
    try {
      await fn()
      setState(await api.checks())
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }
  const rerun = (names: string[] | null) => act(() => api.checksRun(names))

  const idx = useMemo(() => (robot ? partIndex(robot) : null), [robot])
  const table = useMemo(() => (state ? rows(state) : []), [state])
  const all = useMemo(() => {
    const out: { f: Finding; earlier: boolean; time?: string }[] = []
    for (const r of table) {
      if (!r.result || (r.earlier && !showEarlier)) continue
      for (const f of r.result.findings ?? []) out.push({ f, earlier: r.earlier, time: r.result.time })
    }
    return out
  }, [table, showEarlier])
  const sevCounts = useMemo(() => counts(all.filter((x) => !only || dashed(x.f.check) === only).map((x) => x.f)), [all, only])
  const q = query.trim().toLowerCase()
  const shown = useMemo(
    () =>
      all.filter(
        ({ f }) =>
          sev.has(f.severity) &&
          (!only || dashed(f.check) === only) &&
          (!q || `${f.part} ${f.message} ${f.check} ${f.link ?? ''}`.toLowerCase().includes(q)),
      ),
    [all, sev, only, q],
  )
  const groups = useMemo(() => {
    const by = new Map<string, typeof shown>()
    for (const x of shown) {
      const k = groupBy === 'check' ? dashed(x.f.check) : x.f.link ? `${x.f.link}/${x.f.part}` : x.f.part || '(no part)'
      const list = by.get(k)
      if (list) list.push(x)
      else by.set(k, [x])
    }
    return [...by.entries()].sort((a, b) => counts(b[1].map((x) => x.f)).fail - counts(a[1].map((x) => x.f)).fail)
  }, [shown, groupBy])

  const where = useMemo(() => (selected && robot && idx ? locate(selected, robot, idx) : null), [selected, robot, idx])
  const point = useMemo(() => (selected && robot && idx && where ? findingPoint(selected, robot, idx, where) : null), [selected, robot, idx, where])
  const pick = (f: Finding) => {
    setSelected(selected?.id === f.id ? null : f)
    setFocus((n) => n + 1)
  }

  const pictures = state?.pictures ?? []
  const version = state?.mtime ?? undefined
  const partPicture = useMemo(() => {
    if (!selected) return null
    const keys = [selected.link ? `${selected.link}/${selected.part}` : selected.part]
    if (robot && where?.parts.length) for (const i of where.parts) keys.push(robot.parts!.info[i].name)
    for (const k of keys) {
      const file = `parts/${k.replace('/', '__')}.png`
      if (pictures.some((p) => p.path === file)) return file
    }
    return null
  }, [selected, where, robot, pictures])

  const report = state?.report
  const job = state?.job
  const selftestFailed = Object.entries(report?.selftest ?? {}).filter(([, v]) => !v.ok)

  return (
    <div className="tab-layout">
      <aside className="panel left">
        <Section
          title="Checks"
          right={
            running ? (
              <button className="danger" disabled={busy} onClick={() => act(() => api.checksStop())}>
                Stop
              </button>
            ) : (
              <button
                className="primary"
                disabled={busy || !state?.available}
                title="checks.run <design> --quick: every check but the pictures"
                onClick={() => rerun(null)}
              >
                Run all
              </button>
            )
          }
        >
          {!state && !error && <div className="muted">Loading…</div>}
          {state && !state.available && <div className="muted">This robot names no design folder with a checks_config.py.</div>}
          {state?.available && (
            <div className="muted small checks-meta">
              <div>{state.design}</div>
              {report ? (
                <div>
                  report of {report.time} · {report.timing_s?.total?.toFixed(0) ?? '?'} s · {state.dir}
                </div>
              ) : (
                <div>No report yet{state.dir ? ` in ${state.dir}` : ''}: run the checks.</div>
              )}
              {report?.printer && <div>{report.printer}</div>}
            </div>
          )}
          {state?.error && <div className="error">{state.error}</div>}
          <ul className="list checks-list">
            {table.map((r) => {
              const c = r.result ? (r.result.counts ?? counts(r.result.findings ?? [])) : null
              const status = r.result ? (r.result.passed ? 'pass' : 'fail') : 'none'
              return (
                <li
                  key={r.name}
                  className={`${only === r.name ? 'selected' : ''} ${r.earlier ? 'earlier' : ''} ${r.result ? '' : 'unrun'}`}
                  onClick={() => setOnly(only === r.name ? null : r.name)}
                  title={r.earlier ? `from the run of ${r.result?.time} (the latest report did not run it)` : (r.notRun ?? '')}
                >
                  <div className="list-main">
                    <span className={`dot ${status}`} />
                    <span className="grow">{r.name}</span>
                    {c && c.fail > 0 && <span className="badge bad">{c.fail}</span>}
                    {c && c.warn > 0 && <span className="badge warn">{c.warn}</span>}
                    {r.seconds != null && <span className="muted small-inline">{r.seconds.toFixed(r.seconds < 10 ? 1 : 0)} s</span>}
                    <button
                      className="link rerun"
                      disabled={running || busy || !state?.available}
                      title={`Re-run: checks.run ${r.name === 'pictures' ? '' : '--quick '}--only ${r.name}`}
                      onClick={(e) => {
                        e.stopPropagation()
                        rerun([r.name])
                      }}
                    >
                      ↻
                    </button>
                  </div>
                  {r.earlier && <div className="muted small-inline">earlier run, {r.result?.time}</div>}
                  {!r.result && r.notRun && <div className="muted small-inline">not run: {r.notRun}</div>}
                </li>
              )
            })}
          </ul>
          {selftestFailed.length > 0 && (
            <div className="error small">
              Not run, the checker missed its known error: {selftestFailed.map(([k]) => k).join(', ')}
            </div>
          )}
        </Section>
        {(job || error) && (
          <Section
            title="Run"
            right={
              job && (
                <span className={`badge ${job.running ? 'live' : job.outcome === 'error' ? 'bad' : job.outcome === 'failures' ? 'warn' : ''}`}>
                  {job.running ? `running ${ago(job.started)}` : job.outcome === 'passed' ? 'passed' : job.outcome === 'failures' ? 'done, failures' : `exit ${job.returncode}`}
                </span>
              )
            }
          >
            {error && <div className="error">{error}</div>}
            {job && (
              <>
                <div className="muted small">{job.command}</div>
                <pre className="log" ref={logRef}>
                  {job.log.split('\n').slice(-120).join('\n')}
                </pre>
              </>
            )}
          </Section>
        )}
      </aside>

      <div className="viewport">
        {robot ? (
          <Viewport robot={robot} where={where} point={point} focus={focus} />
        ) : (
          <div className="overlay center muted">{robotError ? `No 3D model: ${robotError}` : 'Loading the model…'}</div>
        )}
        <div className="overlay top-left">
          {selected ? (
            <span className="finding-pill">
              <span className={`dot ${selected.severity}`} />
              {selected.part} · {where?.how === 'part' ? `${where.parts.length} part${where.parts.length > 1 ? 's' : ''}` : where?.how === 'link' ? 'its link' : 'not on the model'}
              {point ? ' · marked' : selected.point ? ' · point not placed' : ''}
            </span>
          ) : (
            report && <span>Click a finding to see it on the robot</span>
          )}
        </div>
      </div>

      <aside className="panel right wide">
        <Section
          title={`Findings${only ? `: ${only}` : ''}`}
          right={only ? <button className="link" onClick={() => setOnly(null)}>all checks</button> : undefined}
        >
          <div className="chips">
            {SEVERITIES.map((s) => (
              <button
                key={s}
                className={`chip sev-${s} ${sev.has(s) ? 'active' : ''}`}
                onClick={() =>
                  setSev((x) => {
                    const n = new Set(x)
                    if (n.has(s)) n.delete(s)
                    else n.add(s)
                    return n
                  })
                }
              >
                {SEV_LABEL[s]} {sevCounts[s] ?? 0}
              </button>
            ))}
            <input className="grow-input" placeholder="filter: part, message…" value={query} onChange={(e) => setQuery(e.target.value)} />
          </div>
          <div className="row-between">
            <Segmented
              value={groupBy}
              onChange={setGroupBy}
              options={[
                { value: 'check', label: 'By check' },
                { value: 'part', label: 'By part' },
              ]}
            />
            <Toggle label="earlier runs" checked={showEarlier} onChange={setShowEarlier} />
          </div>
          {report && !shown.length && <div className="empty">No findings match.</div>}
          <div className="findings">
            {groups.map(([g, items]) => (
              <details key={g} open={groups.length <= 6 || g === (groupBy === 'check' ? dashed(selected?.check ?? '') : '')}>
                <summary>
                  <span className="grow">{g}</span>
                  <span className="muted">{items.length}</span>
                </summary>
                {items.slice(0, 400).map(({ f, earlier, time }) => (
                  <div
                    key={f.id}
                    className={`finding ${selected?.id === f.id ? 'selected' : ''} ${earlier ? 'earlier' : ''}`}
                    onClick={() => pick(f)}
                    title={earlier ? `from the run of ${time}` : undefined}
                  >
                    <span className={`dot ${f.severity}`} />
                    <div className="grow-wrap">
                      <div>
                        <b>{groupBy === 'check' ? f.part : f.check}</b>
                        {f.point && <span className="badge point" title={`${f.frame === 'world' ? 'world' : (f.link ?? 'link')} frame: ${f.point.map((x) => x.toFixed(1)).join(', ')} mm`}>point</span>}
                        {f.value != null && <span className="muted"> · {typeof f.value === 'number' ? +f.value.toFixed(3) : String(f.value)}</span>}
                      </div>
                      <div className="muted">{f.message}</div>
                    </div>
                  </div>
                ))}
                {items.length > 400 && <div className="muted small">{items.length - 400} more: narrow the filter</div>}
              </details>
            ))}
          </div>
        </Section>
        {pictures.length > 0 && (
          <Section title={`Pictures (${pictures.length})`}>
            <div className="pictures">
              {partPicture && (
                <figure className="picture wide" onClick={() => setZoom(partPicture)}>
                  <img src={api.checkPicture(partPicture, version)} alt={partPicture} />
                  <figcaption>{partPicture}</figcaption>
                </figure>
              )}
              {pictures
                .filter((p) => !p.path.startsWith('parts/') || p.path === partPicture)
                .filter((p) => p.path !== partPicture)
                .map((p) => (
                  <figure key={p.path} className="picture" onClick={() => setZoom(p.path)}>
                    <img src={api.checkPicture(p.path, version)} alt={p.path} loading="lazy" />
                    <figcaption>{p.path}</figcaption>
                  </figure>
                ))}
            </div>
            <details className="joint-group">
              <summary>Every part's sheet ({pictures.filter((p) => p.path.startsWith('parts/')).length})</summary>
              <div className="pictures">
                {pictures
                  .filter((p) => p.path.startsWith('parts/'))
                  .map((p) => (
                    <figure key={p.path} className="picture" onClick={() => setZoom(p.path)}>
                      <img src={api.checkPicture(p.path, version)} alt={p.path} loading="lazy" />
                      <figcaption>{p.path.slice(6)}</figcaption>
                    </figure>
                  ))}
              </div>
            </details>
          </Section>
        )}
      </aside>
      {zoom && (
        <div className="lightbox" onClick={() => setZoom(null)}>
          <img src={api.checkPicture(zoom, version)} alt={zoom} />
          <div className="muted">{zoom} · click to close</div>
        </div>
      )}
    </div>
  )
}
