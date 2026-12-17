// Camera tab: the robot's live camera (robot.toml [camera], studio/studio/camera.py) with its chip temperature
// drawn over the picture. The backend paces the stills by that temperature (slower near the limit, paused just
// under it), so this page only shows what arrives: binary messages are JPEG stills, text messages the temperature.

import { useEffect, useRef, useState } from 'react'
import { robotWs } from '../api'
import type { CameraConfig } from '../types'

interface CamStatus {
  state: 'live' | 'cooling' | 'offline' | 'starting'
  error: string | null
  chip_c: number | null
  limit_c: number
  stop_c: number
  slow_c: number
  resume_c: number
  interval_s: number
  fps: number
  frames: number
  battery_v: number | null
  rssi_dbm: number | null
  url: string
}
type Point = [number, number] // unix seconds, °C

const WINDOW_S = 10 * 60 // the graph shows the last ten minutes
const ORIENT: Record<string, string> = {
  none: 'none', vflip: 'scaleY(-1)', hflip: 'scaleX(-1)', rot180: 'rotate(180deg)', rot90: 'rotate(90deg)',
  rot270: 'rotate(270deg)',
}

export function CameraTab({ name, camera }: { name: string; camera: CameraConfig }) {
  const [src, setSrc] = useState<string | null>(null)
  const [status, setStatus] = useState<CamStatus | null>(null)
  const [points, setPoints] = useState<Point[]>([])
  const [closed, setClosed] = useState<string | null>(null)
  const [now, setNow] = useState(() => Date.now() / 1000)
  const lastFrame = useRef(0)
  const url = useRef<string | null>(null)

  useEffect(() => {
    let ws: WebSocket | null = null
    let retry: number | undefined
    let stop = false
    const open = () => {
      ws = new WebSocket(robotWs('/camera'))
      ws.binaryType = 'blob'
      ws.onopen = () => setClosed(null)
      ws.onmessage = (ev) => {
        if (typeof ev.data !== 'string') {
          const u = URL.createObjectURL(ev.data as Blob)
          if (url.current) URL.revokeObjectURL(url.current)
          url.current = u
          lastFrame.current = Date.now() / 1000
          setSrc(u)
          return
        }
        const m = JSON.parse(ev.data)
        if (m.type === 'error') {
          setClosed(m.message)
          stop = true
          return
        }
        setStatus(m)
        if (m.type === 'history') setPoints(m.points)
        else if (m.point) setPoints((p) => [...p.slice(-719), m.point])
      }
      ws.onclose = () => {
        if (stop) return
        setClosed('connection to the studio lost: reconnecting')
        retry = window.setTimeout(open, 2000)
      }
    }
    open()
    const tick = window.setInterval(() => setNow(Date.now() / 1000), 1000)
    return () => {
      stop = true
      window.clearTimeout(retry)
      window.clearInterval(tick)
      ws?.close()
      if (url.current) URL.revokeObjectURL(url.current)
    }
  }, [])

  const s = status
  const age = lastFrame.current ? now - lastFrame.current : null
  const banner =
    closed ??
    (s?.state === 'cooling'
      ? `Paused to cool: the chip reached ${s.stop_c.toFixed(0)} °C; resumes at ${s.resume_c.toFixed(0)} °C`
      : s?.state === 'offline'
        ? `Camera not answering (${s.url}): retrying`
        : !src
          ? 'Waiting for the first picture…'
          : null)

  return (
    <div className="camera-tab">
      <div className="camera-stage">
        {src && <img className="camera-img" src={src} style={{ transform: ORIENT[camera.orient] ?? 'none' }} alt={`${name} camera`} />}
        {banner && <div className={`camera-banner ${s?.state ?? ''}`}>{banner}</div>}
        <div className="camera-hud">
          <div className="camera-readout">
            <span className={`camera-temp ${tone(s)}`}>{s?.chip_c != null ? `${s.chip_c.toFixed(1)} °C` : '– °C'}</span>
            <span className="muted small">
              chip · limit {s?.limit_c ?? camera.limit_c} °C
            </span>
          </div>
          <TempGraph points={points} now={now} s={s} limit={camera.limit_c} />
          <div className="camera-meta small muted">
            {s?.state === 'live' && <>one still every {s.interval_s} s · {s.fps.toFixed(1)} fps</>}
            {s?.state === 'cooling' && <>paused</>}
            {age != null && <> · last picture {age < 1.5 ? 'now' : `${age.toFixed(0)} s ago`}</>}
            {s?.rssi_dbm != null && <> · Wi-Fi {s.rssi_dbm} dBm</>}
            {s?.battery_v != null && s.battery_v > 2.5 && <> · battery {s.battery_v.toFixed(2)} V</>}
          </div>
        </div>
      </div>
      <div className="muted small camera-note">
        Chip temperature from the board's own sensor (the skin side of the frame runs cooler; not measured). The feed is
        720p stills, never video: video at 5 fps reached 56 °C on the bench.
      </div>
    </div>
  )
}

function tone(s: CamStatus | null) {
  if (!s || s.chip_c == null) return ''
  if (s.chip_c >= s.stop_c) return 'bad'
  if (s.chip_c >= s.slow_c) return 'warn'
  return 'good'
}

function TempGraph({ points, now, s, limit }: { points: Point[]; now: number; s: CamStatus | null; limit: number }) {
  const W = 320
  const H = 120
  const P = { l: 30, r: 6, t: 8, b: 16 }
  const shown = points.filter(([t]) => t >= now - WINDOW_S)
  const temps = shown.map(([, c]) => c)
  const lo = Math.floor(Math.min(30, ...temps) / 5) * 5
  const hi = Math.max(limit + 2, ...temps)
  const x = (t: number) => P.l + ((t - (now - WINDOW_S)) / WINDOW_S) * (W - P.l - P.r)
  const y = (c: number) => P.t + (1 - (c - lo) / (hi - lo)) * (H - P.t - P.b)
  const path = shown.map(([t, c], i) => `${i ? 'L' : 'M'}${x(t).toFixed(1)},${y(c).toFixed(1)}`).join('')
  const ticks = [lo, ...[35, 40, 45, 50, 55, 60].filter((v) => v > lo && v < hi)]
  const line = (c: number, color: string, dash: string, label: string) => (
    <g>
      <line x1={P.l} x2={W - P.r} y1={y(c)} y2={y(c)} stroke={color} strokeDasharray={dash} strokeWidth={1} />
      <text x={W - P.r - 2} y={y(c) - 3} fill={color} fontSize={9} textAnchor="end">
        {label}
      </text>
    </g>
  )
  return (
    <svg className="camera-graph" viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="chip temperature, last 10 minutes">
      {ticks.map((v) => (
        <g key={v}>
          <line x1={P.l} x2={W - P.r} y1={y(v)} y2={y(v)} stroke="rgba(255,255,255,0.08)" />
          <text x={P.l - 4} y={y(v) + 3} fill="#9aa6b5" fontSize={9} textAnchor="end">
            {v}
          </text>
        </g>
      ))}
      {line(limit, '#ff5f6d', '4 3', `limit ${limit} °C`)}
      {s && line(s.slow_c, '#ffb703', '2 3', 'slows')}
      {path && <path d={path} fill="none" stroke="#4fd1ff" strokeWidth={1.8} strokeLinejoin="round" />}
      {shown.length > 0 && (
        <circle cx={x(shown[shown.length - 1][0])} cy={y(shown[shown.length - 1][1])} r={2.5} fill="#4fd1ff" />
      )}
      <text x={P.l} y={H - 3} fill="#9aa6b5" fontSize={9}>
        −10 min
      </text>
      <text x={W - P.r} y={H - 3} fill="#9aa6b5" fontSize={9} textAnchor="end">
        now
      </text>
    </svg>
  )
}
