// Tab 2: training. Start/stop a training script (the robot's training targets), watch every training env live (runs/<name>/stream.bin),
// and the TensorBoard curves of the run. By default the envs are shown in real time (or slow motion): a clip of
// every env step is recorded (the stream is polled fast) and replayed while the next clip is recorded. The
// "fast" view draws the latest snapshot instead, which skips steps since training outruns real time.

import { VettingPanel } from '../components/VettingPanel'
import { useFrame } from '@react-three/fiber'
import { useCallback, useEffect, useMemo, useRef, useState, type MutableRefObject } from 'react'
import * as THREE from 'three'
import type uPlot from 'uplot'
import { api, robotWs } from '../api'
import { Chart, formatSteps } from '../components/Chart'
import { Section, Stat, Toggle } from '../components/ui'
import { PALETTE, usePoll, useRuns } from '../hooks'
import { forwardKinematics, headingYaw, lerpQpos, newPoses, POSE } from '../kinematics'
import type { Robot } from '../robot'
import { RobotView } from '../three/RobotView'
import { Stage } from '../three/Stage'
import type { Metrics, RemoteStatus, RobotManifest, RunInfo, TrainStatus } from '../types'

const SPACING = 0.7
const LIVE_HZ = 30
const SLOWMO_HZ = 1000 // stream polling while recording a clip, so (nearly) every env step is caught
const SLOWMO_SPEEDS = [0.05, 0.1, 0.25, 0.5, 1]
const CLIP_SECONDS = [5, 10, 20]

interface StreamMeta {
  n_envs: number
  nq: number
  row_size: number
}

interface StreamStatus {
  waiting: boolean
  live: boolean
  training: boolean
}

function useTrainingStream(run: string | null) {
  const [meta, setMeta] = useState<StreamMeta | null>(null)
  const [status, setStatus] = useState<StreamStatus | null>(null)
  const [connected, setConnected] = useState(false)
  const data = useRef<Float64Array | null>(null)
  const metaRef = useRef<StreamMeta | null>(null)
  /** Called with every snapshot received (a message can batch several when polled fast). */
  const sink = useRef<((snapshot: Float64Array) => void) | null>(null)
  const socket = useRef<WebSocket | null>(null)
  const sampleHz = useRef(LIVE_HZ)
  const setSampleHz = useCallback((hz: number) => {
    if (hz === sampleHz.current) return
    sampleHz.current = hz
    if (socket.current?.readyState === WebSocket.OPEN) socket.current.send(JSON.stringify({ type: 'sample', hz }))
  }, [])
  useEffect(() => {
    setMeta(null)
    setStatus(null)
    data.current = null
    metaRef.current = null
    if (!run) return
    let ws: WebSocket | null = null
    let closed = false
    let retry: ReturnType<typeof setTimeout>
    const connect = () => {
      ws = socket.current = new WebSocket(robotWs(`/stream/${encodeURIComponent(run)}`))
      ws.binaryType = 'arraybuffer'
      ws.onopen = () => {
        setConnected(true)
        if (sampleHz.current !== LIVE_HZ) ws!.send(JSON.stringify({ type: 'sample', hz: sampleHz.current }))
      }
      ws.onmessage = (ev) => {
        if (typeof ev.data === 'string') {
          const msg = JSON.parse(ev.data)
          if (msg.type === 'meta') {
            metaRef.current = { n_envs: msg.n_envs, nq: msg.nq, row_size: msg.row_size }
            setMeta(metaRef.current)
          } else if (msg.type === 'status') setStatus(msg)
        } else {
          const all = new Float64Array(ev.data)
          const mt = metaRef.current
          const size = mt ? mt.n_envs * mt.row_size : 0
          if (!size || all.length % size) {
            data.current = all
            return
          }
          for (let o = 0; o < all.length; o += size) sink.current?.(all.subarray(o, o + size))
          data.current = all.subarray(all.length - size)
        }
      }
      ws.onclose = () => {
        setConnected(false)
        if (!closed) retry = setTimeout(connect, 1500)
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(retry)
      ws?.close()
    }
  }, [run])
  return { meta, status, connected, data, sink, setSampleHz }
}

/** A stream row holds a pose once its env has published (all zeros before) and isn't torn mid-write. */
function validRow(r: ArrayLike<number>, nq: number) {
  let ok = false
  for (let k = 0; k < nq; k++) {
    if (!Number.isFinite(r[k])) return false
    if (r[k] !== 0) ok = true
  }
  return ok
}

interface ClipFrame {
  t: number // clip time (s of simulation)
  q: Float64Array
  cmd0: number
  cmd1: number
  reset: boolean // first frame of a new episode: not interpolated from the previous one
}

interface Clip {
  frames: ClipFrame[][] // per env, sorted by t
  falls: number[][] // per env, clip times of falls
  duration: number
}

/** Collects every distinct step of every env from stream snapshots until each env has `duration` s. */
class ClipRecorder {
  private frames: ClipFrame[][]
  private falls: number[][]
  private last: ({ ep: number; fallT: number; t: number } | null)[]

  constructor(
    private meta: StreamMeta,
    readonly duration: number,
    private dt: number, // env control step
  ) {
    this.frames = Array.from({ length: meta.n_envs }, () => [])
    this.falls = Array.from({ length: meta.n_envs }, () => [])
    this.last = Array(meta.n_envs).fill(null)
  }

  push = (d: Float64Array) => {
    const { n_envs: n, nq, row_size: row } = this.meta
    if (d.length < n * row) return
    for (let i = 0; i < n; i++) {
      const r = d.subarray(i * row, i * row + row)
      if (!validRow(r, nq)) continue
      const ep = r[nq + 3], fallT = r[nq + 4], prev = this.last[i]
      if (prev && (prev.t >= this.duration || (ep === prev.ep && fallT === prev.fallT))) continue
      // Episode time restarts on reset (the env auto-resets inside the step that ended the episode).
      const reset = !!prev && ep < prev.ep
      const t = !prev ? 0 : reset ? prev.t + this.dt : prev.t + ep - prev.ep
      if (prev && fallT > prev.fallT) this.falls[i].push(t)
      this.frames[i].push({ t, q: r.slice(0, nq), cmd0: r[nq], cmd1: r[nq + 1], reset })
      this.last[i] = { ep, fallT, t }
    }
  }

  progress() {
    let p = 1
    for (const l of this.last) p = Math.min(p, l ? l.t / this.duration : 0)
    return p
  }

  clip(): Clip {
    return { frames: this.frames, falls: this.falls, duration: this.duration }
  }
}

interface Replay {
  clip: Clip
  time: MutableRefObject<number>
  playing: boolean
  speed: number
  loop: boolean
}

const wrap = (x: number, cell: number) => ((((x + cell / 2) % cell) + cell) % cell) - cell / 2

interface CrowdStats {
  fallTimes: number[]
  seen: Float64Array
  episodeTimes: Float64Array
}

/** Turns stream rows into poses + grid offsets, and draws command arrows and fall flashes. */
function Crowd({
  robot,
  meta,
  data,
  stats,
  replay,
}: {
  robot: Robot
  meta: StreamMeta
  data: MutableRefObject<Float64Array | null>
  stats: MutableRefObject<CrowdStats>
  replay: Replay | null
}) {
  const m = robot.model
  const n = meta.n_envs
  const poses = useRef<Float64Array[]>([])
  const offsets = useRef<Float32Array | null>(null)
  const layout = useMemo(() => {
    const cols = Math.ceil(Math.sqrt(n))
    const rows = Math.ceil(n / cols)
    const centers = Array.from({ length: n }, (_, i) => {
      const r = Math.floor(i / cols), c = i % cols
      return [(c - (cols - 1) / 2) * SPACING, ((rows - 1) / 2 - r) * SPACING] as const
    })
    poses.current = Array.from({ length: n }, () => newPoses(m))
    offsets.current = new Float32Array(n * 3)
    return { centers }
  }, [n, m])

  const marks = useMemo(() => {
    const group = new THREE.Group()
    const arrows = Array.from({ length: n }, () => {
      const a = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.1, 0x3ddc84, 0.03, 0.02)
      group.add(a)
      return a
    })
    const sphereGeo = new THREE.SphereGeometry(0.02, 16, 12)
    const sphereMat = new THREE.MeshBasicMaterial({ color: '#ff3b30' })
    const flashes = Array.from({ length: n }, () => {
      const s = new THREE.Mesh(sphereGeo, sphereMat)
      group.add(s)
      return s
    })
    const cells = new THREE.Group()
    const cellMat = new THREE.LineBasicMaterial({ color: '#1e2a38' })
    for (const [cx, cy] of layout.centers) {
      const h = (SPACING * 0.95) / 2
      const pts = [[-h, -h], [h, -h], [h, h], [-h, h], [-h, -h]].map(([x, y]) => new THREE.Vector3(cx + x, cy + y, 0.001))
      cells.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), cellMat))
    }
    group.add(cells)
    return { group, arrows, flashes }
  }, [n, layout])

  const fwd = useMemo(() => new THREE.Vector3(), [])
  const dir = useMemo(() => new THREE.Vector3(), [])
  const scratch = useMemo(() => new Float64Array(m.nq), [m])
  const { forward_axis: forward, label_height: above } = robot.info

  useFrame((_, delta) => {
    let T = 0
    if (replay) {
      const dur = replay.clip.duration
      if (replay.playing) {
        T = replay.time.current + Math.min(delta, 0.1) * replay.speed
        replay.time.current = T >= dur ? (replay.loop ? T % dur : dur) : T
      }
      T = replay.time.current
    }
    const d = data.current
    const row = meta.row_size, nq = meta.nq
    const cell = SPACING * 0.95
    const now = Date.now() / 1000
    const st = stats.current
    if (st.seen.length !== n) {
      st.seen = new Float64Array(n)
      st.episodeTimes = new Float64Array(n)
    }
    for (let i = 0; i < n; i++) {
      let q: ArrayLike<number> = robot.defaultQpos
      let cmd0 = 0, cmd1 = 0, epTime = 0, fallT = 0, falling = false
      if (replay) {
        const fr = replay.clip.frames[i]
        if (fr.length) {
          let lo = 0, hi = fr.length - 1 // last frame at or before T
          while (lo < hi) {
            const mid = (lo + hi + 1) >> 1
            if (fr[mid].t <= T) lo = mid
            else hi = mid - 1
          }
          const a = fr[lo], b = fr[lo + 1]
          q = b && !b.reset && T > a.t ? lerpQpos(m, a.q, b.q, (T - a.t) / (b.t - a.t), scratch) : a.q
          cmd0 = a.cmd0; cmd1 = a.cmd1
          falling = replay.clip.falls[i].some((f) => T >= f && T < f + 0.5)
        }
      } else if (d && d.length >= (i + 1) * row) {
        const r = d.subarray(i * row, i * row + row)
        if (validRow(r, nq)) q = r.subarray(0, nq)
        cmd0 = r[nq]; cmd1 = r[nq + 1]; epTime = r[nq + 3]; fallT = r[nq + 4]
        falling = now - fallT < 1.0
      }
      const P = forwardKinematics(m, q, poses.current[i])
      const [cx, cy] = layout.centers[i]
      const x = q[0], y = q[1]
      const ox = cx + wrap(x, cell) - x, oy = cy + wrap(y, cell) - y
      offsets.current![i * 3] = ox
      offsets.current![i * 3 + 1] = oy

      // Command arrow above the root body, in its heading frame.
      const t = POSE
      const yaw = headingYaw(P[t + 3], P[t + 4], P[t + 5], P[t + 6], forward)
      fwd.set(Math.cos(yaw) * cmd0 - Math.sin(yaw) * cmd1, Math.sin(yaw) * cmd0 + Math.cos(yaw) * cmd1, 0).multiplyScalar(1.2)
      const len = fwd.length()
      const arrow = marks.arrows[i]
      arrow.visible = len > 0.01
      if (arrow.visible) {
        arrow.position.set(P[t] + ox, P[t + 1] + oy, P[t + 2] + above)
        arrow.setDirection(dir.copy(fwd).normalize())
        arrow.setLength(len, Math.min(0.03, len * 0.5), 0.02)
      }
      const flash = marks.flashes[i]
      flash.visible = falling
      if (flash.visible) flash.position.set(P[t] + ox, P[t + 1] + oy, P[t + 2] + above + 0.05)
      if (replay) continue
      if (fallT > st.seen[i]) {
        if (st.seen[i] > 0) st.fallTimes.push(now)
        st.seen[i] = fallT
      }
      st.episodeTimes[i] = epTime
    }
  })

  return (
    <>
      <RobotView robot={robot} count={n} poses={poses} offsets={offsets} />
      <primitive object={marks.group} />
    </>
  )
}

function alignSeries(metrics: Metrics, tags: string[]): uPlot.AlignedData {
  const present = tags.filter((t) => metrics[t])
  if (!present.length) return [[]]
  const xs = metrics[present[0]][0]
  return [
    xs,
    ...tags.map((t) => {
      const s = metrics[t]
      if (!s) return xs.map(() => null)
      const map = new Map<number, number>()
      s[0].forEach((x, i) => map.set(x, s[1][i]))
      return xs.map((x) => map.get(x) ?? null)
    }),
  ] as uPlot.AlignedData
}

function MetricsPanel({ info, run, live }: { info: RobotManifest; run: RunInfo; live: boolean }) {
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [terms, setTerms] = useState<string[]>(info.default_reward_terms)
  const [trainTag, setTrainTag] = useState('train/approx_kl')

  usePoll(
    async () => {
      if (!run.has_metrics) {
        setMetrics(null)
        return
      }
      try {
        setMetrics(await api.metrics(run.name))
        setError(null)
      } catch (e) {
        setError(String(e))
      }
    },
    live ? 10000 : 600000,
    [run.name, live, run.has_metrics],
  )

  const allTerms = useMemo(
    () => Object.keys(metrics ?? {}).filter((t) => t.startsWith('reward_terms/')).map((t) => t.slice(13)),
    [metrics],
  )
  const trainTags = useMemo(() => Object.keys(metrics ?? {}).filter((t) => t.startsWith('train/')), [metrics])
  useEffect(() => {
    // the trainer's own name for it (SB3 approx_kl, Brax kl_mean, robogym approx_kl): fall back to what exists
    if (trainTags.length && !trainTags.includes(trainTag)) setTrainTag(trainTags.find((t) => t.includes('kl')) ?? trainTags[0])
  }, [trainTags, trainTag])

  if (!run.has_metrics) return <div className="empty">No metrics for this run yet.</div>
  if (error) return <div className="error">{error}</div>
  if (!metrics) return <div className="empty">Loading metrics…</div>

  const last = (tag: string) => {
    const s = metrics[tag]
    return s ? s[1][s[1].length - 1] : undefined
  }
  const steps = metrics['rollout/ep_rew_mean']?.[0]
  const fps = last('time/fps')

  return (
    <>
      <div className="stats-row">
        <Stat label="timesteps" value={steps ? formatSteps(steps[steps.length - 1]) : '-'} />
        <Stat label="ep reward" value={last('rollout/ep_rew_mean')?.toFixed(0) ?? '-'} />
        <Stat label="ep length" value={last('rollout/ep_len_mean') != null ? `${(last('rollout/ep_len_mean')! * info.control_dt).toFixed(1)} s` : '-'} />
        <Stat label="steps/s" value={fps != null ? fps.toFixed(0) : '-'} />
      </div>
      <Chart
        title="Episode reward (mean)"
        data={alignSeries(metrics, ['rollout/ep_rew_mean'])}
        series={[{ label: 'reward', color: PALETTE[0] }]}
        xLabel="steps"
        xFormat={formatSteps}
      />
      <Chart
        title={`Episode length (steps of ${(info.control_dt * 1000).toFixed(0)} ms)`}
        data={alignSeries(metrics, ['rollout/ep_len_mean'])}
        series={[{ label: 'length', color: PALETTE[2] }]}
        xLabel="steps"
        xFormat={formatSteps}
      />
      <div className="chart-title">Reward terms (per episode, weighted)</div>
      <div className="chips">
        {allTerms.map((t) => (
          <button
            key={t}
            className={terms.includes(t) ? 'chip active' : 'chip'}
            onClick={() => setTerms((s) => (s.includes(t) ? s.filter((x) => x !== t) : [...s, t]))}
          >
            {t}
          </button>
        ))}
      </div>
      <Chart
        data={alignSeries(metrics, terms.map((t) => `reward_terms/${t}`))}
        series={terms.map((t, i) => ({ label: t, color: PALETTE[i % PALETTE.length] }))}
        xLabel="steps"
        xFormat={formatSteps}
        height={200}
      />
      <div className="chart-title">
        Optimisation{' '}
        <select value={trainTag} onChange={(e) => setTrainTag(e.target.value)}>
          {trainTags.map((t) => (
            <option key={t} value={t}>
              {t.slice(6)}
            </option>
          ))}
        </select>
      </div>
      <Chart
        data={alignSeries(metrics, [trainTag])}
        series={[{ label: trainTag.slice(6), color: PALETTE[4] }]}
        xLabel="steps"
        xFormat={formatSteps}
      />
    </>
  )
}

function TrainingControls({
  info,
  runs,
  selected,
  onStarted,
}: {
  info: RobotManifest
  runs: RunInfo[]
  selected: RunInfo | null
  onStarted: (name: string) => void
}) {
  const [status, setStatus] = useState<TrainStatus | null>(null)
  const runName = (task: string) => {
    const d = new Date()
    const p = (n: number) => String(n).padStart(2, '0')
    return `${task}_${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}`
  }
  const [task, setTask] = useState(info.tasks[0].id)
  const [name, setName] = useState(() => runName(info.tasks[0].id))
  // Where to train (e.g. this machine or a remote GPU): the robot's training targets.
  const initial = info.targets.find((t) => t.id === info.default_target) ?? info.targets[0]
  const [targetId, setTargetId] = useState(initial?.id ?? '')
  const target = info.targets.find((t) => t.id === targetId)
  const [millions, setMillions] = useState((initial?.default_steps ?? 50e6) / 1e6)
  const [nEnvs, setNEnvs] = useState(initial?.default_envs ?? 64)
  const setTarget = (id: string) => {
    const t = info.targets.find((x) => x.id === id)!
    setTargetId(id)
    setMillions(t.default_steps / 1e6)
    setNEnvs(t.default_envs)
  }
  const [seed, setSeed] = useState(0)
  const [dryRun, setDryRun] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const logRef = useRef<HTMLPreElement>(null)

  usePoll(async () => setStatus(await api.trainStatus()), 2000, [])
  useEffect(() => {
    const el = logRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [status?.log])

  const act = async (fn: () => Promise<TrainStatus>) => {
    setBusy(true)
    setError(null)
    try {
      setStatus(await fn())
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }
  const exists = runs.some((r) => r.name === name)
  const running = !!status?.running
  const canResume = selected && !running && selected.resumable.includes(targetId)

  return (
    <Section
      title="Training"
      right={
        running ? (
          <span className="badge live">
            ● {status!.name}
            {status!.remote ? ` · ${status!.remote}` : ''}
          </span>
        ) : status?.returncode != null ? (
          <span className="badge">exit {status.returncode}</span>
        ) : null
      }
    >
      {!running && (
        <div className="form">
          <label>
            Run name
            <input value={name} onChange={(e) => setName(e.target.value.replace(/[^A-Za-z0-9_.-]/g, '_'))} />
          </label>
          <label>
            Task
            <select
              value={task}
              onChange={(e) => {
                setTask(e.target.value)
                setName(runName(e.target.value))
              }}
            >
              {info.tasks.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.description || t.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            Train on
            <select value={targetId} onChange={(e) => setTarget(e.target.value)}>
              {info.targets.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.label}
                </option>
              ))}
            </select>
          </label>
          <div className="form-row">
            <label>
              Steps (M)
              <input type="number" min={1} value={millions} onChange={(e) => setMillions(+e.target.value)} />
            </label>
            <label>
              Envs
              <input type="number" min={1} max={target?.max_envs} value={nEnvs} onChange={(e) => setNEnvs(+e.target.value)} />
            </label>
            <label>
              Seed
              <input type="number" value={seed} onChange={(e) => setSeed(+e.target.value)} />
            </label>
          </div>
          {target?.dry_run_flag && (
            <Toggle label="Dry run: show the plan, touch nothing on the server" checked={dryRun} onChange={setDryRun} />
          )}
          <div className="button-row">
            <button
              className="primary"
              disabled={busy || exists || !name || !target}
              title={exists ? 'A run with this name exists' : ''}
              onClick={() =>
                act(async () => {
                  const dry = !!target?.dry_run_flag && dryRun
                  const s = await api.trainStart({ name, target: targetId, task, total_steps: millions * 1e6, n_envs: nEnvs, resume: false, seed, dry_run: dry })
                  if (!dry) onStarted(name)
                  return s
                })
              }
            >
              {target?.dry_run_flag && dryRun ? 'Dry run' : 'Start new run'}
            </button>
            <button
              disabled={busy || !canResume}
              title={
                canResume
                  ? `Continue ${selected!.name} for ${millions}M more steps`
                  : target?.remote
                    ? `Select a run with a ${target.resume_file} (trained on ${target.label})`
                    : `Select a run with a ${target?.resume_file ?? 'final model'} trained on the current env`
              }
              onClick={() =>
                act(async () => {
                  const s = await api.trainStart({ name: selected!.name, target: targetId, task: selected!.task, total_steps: millions * 1e6, n_envs: nEnvs, resume: true, seed })
                  onStarted(selected!.name)
                  return s
                })
              }
            >
              Resume selected
            </button>
          </div>
        </div>
      )}
      {running && (
        <div className="button-row">
          <button disabled={busy} onClick={() => act(() => api.trainStop(false))} title="Ctrl-C: saves model.zip and vecnormalize.pkl (a remote run copies them here)">
            Stop &amp; save
          </button>
          <button className="danger" disabled={busy} onClick={() => act(() => api.trainStop(true))} title="Kill immediately, nothing saved">
            Kill
          </button>
          <span className="muted">
            pid {status!.pid} · {status!.started ? `${((Date.now() / 1000 - status!.started) / 60).toFixed(0)} min` : ''}
            {status!.external ? ' · started outside the studio' : ''}
          </span>
        </div>
      )}
      {error && <div className="error">{error}</div>}
      {status?.dry_run && !running && <div className="muted small">Dry run of {status.name}: nothing was started. Its plan:</div>}
      {status?.log && <pre className="log" ref={logRef}>{status.log.split('\n').slice(-80).join('\n')}</pre>}
      {target?.status && (
        <RemotePanel
          target={target.id}
          where={target.where}
          following={running ? status!.name : null}
          onFollow={(run) =>
            act(async () => {
              const s = await api.trainFollow(run, target.id)
              onStarted(run)
              return s
            })
          }
        />
      )}
    </Section>
  )
}

/** A remote GPU target's state (Robot.remote_status): its GPUs in your profile and the runs started there, with Follow for a
 * run of this robot that is going on and not mirrored here (e.g. after the studio restarted). */
function RemotePanel({
  target,
  where,
  following,
  onFollow,
}: {
  target: string
  where: string | null
  following: string | null
  onFollow: (run: string) => void
}) {
  const [status, setStatus] = useState<RemoteStatus | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const look = async () => {
    setLoading(true)
    setError(null)
    try {
      setStatus(await api.remoteStatus(target))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setLoading(false)
    }
  }
  useEffect(() => {
    setStatus(null)
    setError(null)
  }, [target])
  const mine = status?.runs.filter((r) => r.mine) ?? []
  return (
    <div className="remote-panel">
      <div className="row-between">
        <span className="muted">{where ?? target}</span>
        <button className="link" disabled={loading} onClick={look} title="ssh to the server: nvidia-smi on your GPUs, and the runs robogym remote started">
          {loading ? 'asking…' : status ? 'refresh' : 'Show GPUs and runs'}
        </button>
      </div>
      {error && <div className="error small">{error}</div>}
      {status && (
        <>
          <div className="vet-bars">
            {status.gpus.map((g) => (
              <div key={g.index} className="vet-bar" title={`${g.name}: ${(g.used / 1024).toFixed(1)} of ${(g.total / 1024).toFixed(0)} GiB, ${g.util}% busy`}>
                <span className="vet-name">GPU {g.index}</span>
                <span className="vet-track">
                  <span className="vet-fill" style={{ width: `${(100 * g.used) / Math.max(1, g.total)}%` }} />
                </span>
                <span className="vet-value">{g.util}%</span>
              </div>
            ))}
          </div>
          {!mine.length && <div className="muted small">No runs of this robot there.</div>}
          {mine.map((r) => (
            <div key={r.run_dir} className="remote-run">
              <span className={`dot ${r.alive ? 'pass' : 'none'}`} />
              <span className="grow" title={`${r.run_dir}, pid ${r.pid}, by ${r.user}, since ${r.start}`}>
                {r.name} <span className="muted">GPU {r.gpu}</span>
              </span>
              {r.alive && following !== r.name && (
                <button className="link" disabled={!!following} onClick={() => onFollow(r.name)} title="Mirror it into this machine's runs">
                  Follow
                </button>
              )}
              {following === r.name && <span className="badge live">following</span>}
              {!r.alive && <span className="muted small-inline">ended{r.here ? ', here' : ''}</span>}
            </div>
          ))}
        </>
      )}
    </div>
  )
}

/** Real time / slow motion: record a clip of every env step, replay it, and record the next one meanwhile. A run
 * training on another machine is only copied here every few seconds, so its steps can't be recorded: `serverRun`
 * then replays the clip its trainer keeps (the last 10 s of every env, rewritten every 20 s: robogym/stream.py). */
function useSlowMo(stream: ReturnType<typeof useTrainingStream>, usable: boolean, dt: number, serverRun: string | null) {
  const { meta, status, sink, setSampleHz } = stream
  const [wanted, setWanted] = useState(true) // the default view; off once the user picks the fast view
  const [on, setOn] = useState(false)
  const [clip, setClip] = useState<Clip | null>(null)
  const [playing, setPlaying] = useState(true)
  const [speed, setSpeed] = useState(1)
  const [loop, setLoop] = useState(false)
  const [seconds, setSeconds] = useState(10)
  const [progress, setProgress] = useState(0) // of the clip being recorded
  const [uiTime, setUiTime] = useState(0)
  const time = useRef(0)
  const recorder = useRef<ClipRecorder | null>(null)

  const record = useCallback(
    (m: StreamMeta, secs: number) => {
      if (serverRun) {
        // the next clip comes from the server (the polling below)
        recorder.current = null
        sink.current = null
        setProgress(0)
        return
      }
      const rec = new ClipRecorder(m, secs, dt)
      recorder.current = rec
      sink.current = rec.push
      setSampleHz(SLOWMO_HZ)
      setProgress(0)
    },
    [sink, setSampleHz, dt, serverRun],
  )
  const stop = useCallback(() => {
    setOn(false)
    setClip(null)
    recorder.current = null
    sink.current = null
    setSampleHz(LIVE_HZ)
  }, [sink, setSampleHz])
  const begin = useCallback(
    (m: StreamMeta, secs: number) => {
      setOn(true)
      setPlaying(true)
      record(m, secs)
    },
    [record],
  )
  const start = () => setWanted(true)
  const fast = () => {
    setWanted(false)
    stop()
  }
  /** Swap in the recorded clip and start recording the one after it. */
  const next = useCallback(() => {
    const rec = recorder.current
    if (!rec || rec.progress() < 1 || !meta) return
    setClip(rec.clip())
    time.current = 0
    setUiTime(0)
    record(meta, rec.duration)
  }, [meta, record])
  const changeSeconds = (secs: number) => {
    setSeconds(secs)
    if (on && meta) record(meta, secs)
  }

  useEffect(() => {
    if (!usable) stop()
  }, [usable, stop])
  useEffect(() => stop, [meta, stop]) // new run or stream layout: recorded frames no longer apply
  const live = !!status?.live
  useEffect(() => {
    if (wanted && usable && (live || serverRun) && !on && meta) begin(meta, seconds)
  }, [wanted, usable, live, serverRun, on, meta, seconds, begin])

  // a remote run: poll its trainer's clip, and rebuild each new one as if it had been recorded here
  useEffect(() => {
    if (!serverRun || !on || !meta) return
    let alive = true
    let last = 0
    const poll = async () => {
      try {
        const m = await api.clipMeta(serverRun)
        if (!alive || m.written_at === last || m.n_envs !== meta.n_envs || m.row_size !== meta.row_size) return
        const f32 = new Float32Array(await api.clipData(serverRun))
        if (!alive) return
        last = m.written_at
        // (one step short of its span: its float32 episode times sum to a hair under (steps - 1) dt)
        const rec = new ClipRecorder(meta, (m.steps - 2) * m.dt, dt)
        const n = m.n_envs * m.row_size
        for (let k = 0; k < m.steps; k++) rec.push(Float64Array.from(f32.subarray(k * n, (k + 1) * n)))
        recorder.current = rec
        setProgress(rec.progress())
      } catch {
        // no clip yet (the trainer writes its first after 20 s): try again
      }
    }
    poll()
    const id = setInterval(poll, 5000)
    return () => {
      alive = false
      clearInterval(id)
    }
  }, [serverRun, on, meta, dt])

  useEffect(() => {
    if (!on) return
    const id = setInterval(() => {
      const rec = recorder.current
      const p = rec ? rec.progress() : 0
      setProgress(p)
      if (p >= 1) setSampleHz(LIVE_HZ) // the next clip is ready: no need to poll fast until it's used
      setUiTime(time.current)
      const ended = !clip || time.current >= clip.duration
      if (p >= 1 && ended && !(clip && loop)) next()
    }, 100)
    return () => clearInterval(id)
  }, [on, clip, loop, next, setSampleHz])

  const replay: Replay | null = on && clip ? { clip, time, playing, speed, loop } : null
  return {
    on, clip, replay, playing, setPlaying, speed, setSpeed, loop, setLoop, seconds, changeSeconds,
    progress, uiTime, setUiTime, time, start, fast, next, server: !!serverRun,
  }
}

function SlowMoBar({ s }: { s: ReturnType<typeof useSlowMo> }) {
  const recording = s.progress < 1 ? `recording next clip ${(s.progress * 100).toFixed(0)}%` : 'next clip ready'
  return (
    <div className="timeline">
      {s.clip ? (
        <>
          <button
            className="play"
            onClick={() => {
              if (!s.playing && s.time.current >= s.clip!.duration) s.time.current = 0
              s.setPlaying(!s.playing)
            }}
          >
            {s.playing ? '❚❚' : '▶'}
          </button>
          <input
            type="range"
            min={0}
            max={s.clip.duration}
            step={0.001}
            value={Math.min(s.uiTime, s.clip.duration)}
            onChange={(e) => {
              s.time.current = parseFloat(e.target.value)
              s.setUiTime(s.time.current)
            }}
          />
          <span className="time">
            {s.uiTime.toFixed(2)} / {s.clip.duration.toFixed(0)} s
          </span>
        </>
      ) : (
        <span className="grow">
          {s.server
            ? 'Waiting for the server’s clip of every env (its trainer writes the last 10 s every 20 s)…'
            : `Recording a ${s.seconds} s clip of every env… ${(s.progress * 100).toFixed(0)}%`}
        </span>
      )}
      <select value={s.speed} onChange={(e) => s.setSpeed(+e.target.value)} title="Playback speed (1× = real time)">
        {SLOWMO_SPEEDS.map((v) => (
          <option key={v} value={v}>
            {v}×
          </option>
        ))}
      </select>
      <select value={s.seconds} onChange={(e) => s.changeSeconds(+e.target.value)} title="Clip length (simulated seconds)">
        {CLIP_SECONDS.map((v) => (
          <option key={v} value={v}>
            {v} s clips
          </option>
        ))}
      </select>
      {s.clip && (
        <>
          <Toggle label="loop" checked={s.loop} onChange={s.setLoop} />
          <button disabled={s.progress < 1} onClick={s.next} title={recording}>
            {s.progress < 1 ? `next ${(s.progress * 100).toFixed(0)}%` : 'Next clip'}
          </button>
        </>
      )}
      <button onClick={s.fast} title="Latest snapshot of every env: no delay, but faster than real time and skipping steps">
        Fast
      </button>
    </div>
  )
}

export function TrainingTab({ robot }: { robot: Robot }) {
  const { runs, refresh } = useRuns()
  const [selectedName, setSelectedName] = useState<string | null>(null)
  useEffect(() => {
    if (selectedName || !runs.length) return
    setSelectedName((runs.find((r) => r.training) ?? runs[0]).name)
  }, [runs, selectedName])
  const selected = runs.find((r) => r.name === selectedName) ?? null
  const stream = useTrainingStream(selected?.has_stream || selected?.training ? selected.name : null)
  const { meta, status, data } = stream
  const stats = useRef<CrowdStats>({ fallTimes: [], seen: new Float64Array(0), episodeTimes: new Float64Array(0) })
  const [crowd, setCrowd] = useState({ falls: 0, meanEp: 0 })

  useEffect(() => {
    stats.current = { fallTimes: [], seen: new Float64Array(0), episodeTimes: new Float64Array(0) }
  }, [selectedName])
  useEffect(() => {
    const id = setInterval(() => {
      const st = stats.current
      const now = Date.now() / 1000
      st.fallTimes = st.fallTimes.filter((t) => now - t < 60)
      const ep = st.episodeTimes
      setCrowd({ falls: st.fallTimes.length, meanEp: ep.length ? ep.reduce((a, b) => a + b, 0) / ep.length : 0 })
    }, 1000)
    return () => clearInterval(id)
  }, [])

  const mismatch = meta && meta.nq !== robot.model.nq
  const slow = useSlowMo(stream, !!meta && !mismatch, robot.info.control_dt,
    selected?.remote && selected.has_clip ? selected.name : null)
  const taskLabel = (id: string) => robot.info.tasks.find((t) => t.id === id)?.label ?? id
  const cols = meta ? Math.ceil(Math.sqrt(meta.n_envs)) : 4
  const camDist = SPACING * cols * 1.5 + 0.8

  return (
    <div className="tab-layout">
      <aside className="panel left">
        <Section title="Runs">
          <ul className="list">
            {runs.map((r) => (
              <li key={r.name} className={r.name === selectedName ? 'selected' : ''} onClick={() => setSelectedName(r.name)}>
                <div className="list-main">
                  <span>{r.name}</span>
                  <span className="badge">{taskLabel(r.task)}</span>
                  {r.training && <span className="badge live">training</span>}
                  {r.remote && <span className="badge" title="Trained on a remote GPU, mirrored here">GPU</span>}
                  {!r.compatible && r.checkpoints > 0 && (
                    <span className="badge warn" title="Trained on an older version of the env">
                      old env
                    </span>
                  )}
                </div>
                <div className="muted">
                  {r.latest_steps ? formatSteps(r.latest_steps) : 'no checkpoint'} · {r.checkpoints} ckpt{r.has_final ? ' · final' : ''}
                </div>
              </li>
            ))}
            {!runs.length && <li className="muted">No runs in runs/ yet.</li>}
          </ul>
        </Section>
        <TrainingControls
          info={robot.info}
          runs={runs}
          selected={selected}
          onStarted={(name) => {
            setSelectedName(name)
            setTimeout(refresh, 1500)
          }}
        />
      </aside>

      <div className="viewport">
        <Stage key={cols} camera={[camDist * 0.55, -camDist * 0.8, camDist * 0.6]} target={[0, 0, 0.1]}>
          {meta && !mismatch && <Crowd robot={robot} meta={meta} data={data} stats={stats} replay={slow.replay} />}
        </Stage>
        <div className="overlay top-left">
          {!selected && 'Select a run'}
          {selected && !meta && (selected.has_stream ? 'Connecting…' : 'This run has no live stream (started with --no-stream?)')}
          {meta && slow.replay && (
            <>
              <span className="badge live">{slow.speed === 1 ? 'real time' : `slow motion ${slow.speed}×`}</span>
              <span>{meta.n_envs} envs</span>
              <span>falls in clip: {slow.replay.clip.falls.reduce((a, f) => a + f.length, 0)}</span>
            </>
          )}
          {meta && !slow.replay && (
            <>
              <span className={`badge ${status?.live ? 'live' : ''}`}>{status?.live ? '● live (fast)' : 'idle (last frame)'}</span>
              <span>{meta.n_envs} envs</span>
              {!mismatch && (
                <>
                  <span>falls/min: {crowd.falls}</span>
                  <span>mean episode: {crowd.meanEp.toFixed(1)} s</span>
                </>
              )}
            </>
          )}
        </div>
        {mismatch && (
          <div className="overlay center error">
            This stream was written by an older model (nq {meta!.nq}, current {robot.model.nq}); it can't be drawn.
          </div>
        )}
        <div className="overlay bottom-left muted" style={slow.on ? { bottom: 64 } : undefined}>
          green arrow: velocity command · red dot: fall / episode reset
        </div>
        {meta && !mismatch && !slow.on && (
          <button
            className="overlay-button bottom-right"
            disabled={!status?.live}
            title={status?.live ? 'Record every env step and replay it in real time or slow motion' : 'Needs a live training run'}
            onClick={slow.start}
          >
            Real time
          </button>
        )}
        {slow.on && <SlowMoBar s={slow} />}
      </div>

      <aside className="panel right wide">
        {selected && selected.has_report && <VettingPanel run={selected.name} live={!!status?.live || selected.training} />}
        {selected ? <MetricsPanel info={robot.info} run={selected} live={!!status?.live || selected.training} /> : <div className="empty">Select a run</div>}
      </aside>
    </div>
  )
}
