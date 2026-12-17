// The backend's REST API (studio/studio/server.py). Robot-scoped routes live under /api/r/<robot>/: `robotId` is the
// robot the page shows (App sets it before mounting the tabs, which are keyed by robot, so a request always goes to
// the robot of the tab that made it).

import type {
  BomInfo,
  Checkpoint,
  ChecksState,
  ChecksJob,
  Bench,
  DocInfo,
  Electronics,
  HardwareSnapshot,
  Metrics,
  PerfboardDoc,
  PerfboardRef,
  RemoteStatus,
  RobotEntry,
  RobotManifest,
  RunInfo,
  ServerClipMeta,
  ServiceActionResult,
  ServiceInfo,
  TrainStatus,
  VettingReport,
} from './types'

let robotId = ''

export function setRobotId(id: string) {
  robotId = id
}

export function currentRobotId() {
  return robotId
}

/** /api/r/<robot><path> for the current robot (or `rid`). */
export function rpath(path: string, rid = robotId) {
  return `/api/r/${encodeURIComponent(rid)}${path}`
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* not JSON */
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

const post = <T>(url: string, body?: unknown) =>
  request<T>(url, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })

const run = (name: string) => `/runs/${encodeURIComponent(name)}`

export const api = {
  robots: () => request<RobotEntry[]>('/api/robots'),
  runs: () => request<RunInfo[]>(rpath('/runs')),
  robot: () => request<RobotManifest>(rpath('/robot')),
  hardware: (rid: string, signal: AbortSignal) => request<HardwareSnapshot>(rpath('/hardware', rid), { signal }),
  shutdownPi: (rid: string) => post<{ state: 'scheduled' }>(rpath('/hardware/shutdown', rid)),
  services: (rid: string, signal: AbortSignal) => request<ServiceInfo[]>(rpath('/services', rid), { signal }),
  serviceAction: (rid: string, index: number, action: string) =>
    post<ServiceActionResult>(rpath(`/services/${index}/actions/${encodeURIComponent(action)}`, rid)),
  checkpoints: (name: string) => request<Checkpoint[]>(rpath(`${run(name)}/checkpoints`)),
  metrics: (name: string) => request<Metrics>(rpath(`${run(name)}/metrics`)),
  report: (name: string) => request<VettingReport>(rpath(`${run(name)}/report`)),
  clipMeta: (name: string) => request<ServerClipMeta>(rpath(`${run(name)}/clip.json`)),
  clipData: async (name: string) => {
    const res = await fetch(rpath(`${run(name)}/clip.bin`))
    if (!res.ok) throw new Error(`clip.bin: ${res.status}`)
    return res.arrayBuffer()
  },
  trainStatus: () => request<TrainStatus>(rpath('/train')),
  trainStart: (body: {
    name: string
    target: string
    task: string
    total_steps: number
    n_envs: number
    resume: boolean
    seed: number
    dry_run?: boolean
  }) => post<TrainStatus>(rpath('/train/start'), body),
  trainStop: (force = false) => post<TrainStatus>(rpath(`/train/stop?force=${force}`)),
  trainFollow: (name: string, target: string) => post<TrainStatus>(rpath('/train/follow'), { name, target }),
  remoteStatus: (target: string) => request<RemoteStatus>(rpath(`/remote/${encodeURIComponent(target)}`)),
  checks: () => request<ChecksState>(rpath('/checks')),
  checksRun: (only: string[] | null) => post<ChecksJob>(rpath('/checks/run'), { only }),
  checksStop: () => post<ChecksJob | null>(rpath('/checks/stop')),
  checkPicture: (path: string, version?: number) =>
    rpath(`/checks/pictures/${path.split('/').map(encodeURIComponent).join('/')}`) + (version ? `?v=${version}` : ''),
  docs: () => request<DocInfo[]>(rpath('/build/docs')),
  doc: (path: string) => request<{ path: string; text: string }>(rpath(`/build/doc?path=${encodeURIComponent(path)}`)),
  buildFile: (path: string) => rpath(`/build/file?path=${encodeURIComponent(path)}`),
  bom: () => request<BomInfo>(rpath('/build/bom')),
  electronics: () => request<Electronics>(rpath('/electronics')),
  bench: () => request<Bench>(rpath('/electronics/bench')),
  benchFile: (path: string) => rpath(`/electronics/file?path=${encodeURIComponent(path)}`),
  perfboard: (rid?: string) => request<PerfboardDoc>(rpath('/electronics/perfboard', rid)),
  perfboards: () => request<PerfboardRef[]>('/api/perfboards'),
}

export function wsUrl(path: string): string {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${location.host}${path}`
}

/** /ws/r/<robot><path> for the current robot. */
export function robotWs(path: string, rid = robotId): string {
  return wsUrl(`/ws/r/${encodeURIComponent(rid)}${path}`)
}
