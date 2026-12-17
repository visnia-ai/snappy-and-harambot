import { useCallback, useEffect, useRef, useState } from 'react'
import { api, robotWs, setRobotId } from './api'
import { RobotMenu } from './components/RobotMenu'
import { loadRobot, type Robot } from './robot'
import { AssemblyTab } from './tabs/AssemblyTab'
import { BuildTab } from './tabs/BuildTab'
import { CameraTab } from './tabs/CameraTab'
import { ChecksTab } from './tabs/ChecksTab'
import { ElectronicsTab } from './tabs/ElectronicsTab'
import { HardwareTab } from './tabs/HardwareTab'
import { PolicyTab } from './tabs/PolicyTab'
import { TrainingTab } from './tabs/TrainingTab'
import type { RobotEntry } from './types'

type Tab = 'assembly' | 'hardware' | 'build' | 'electronics' | 'camera' | 'checks' | 'training' | 'policies'
const TABS: { id: Tab; label: string }[] = [
  { id: 'assembly', label: 'Assembly' },
  { id: 'hardware', label: 'Hardware' },
  { id: 'build', label: 'Build' },
  { id: 'electronics', label: 'Electronics' },
  { id: 'camera', label: 'Camera' },
  { id: 'checks', label: 'Checks' },
  { id: 'training', label: 'Training' },
  { id: 'policies', label: 'Policies' },
]

// The URL says which robot and tab: /?robot=<id>#<tab>
function urlTab(): Tab {
  const h = location.hash.slice(1)
  return TABS.some((t) => t.id === h) ? (h as Tab) : 'assembly'
}
const urlRobot = () => new URLSearchParams(location.search).get('robot')

/** The robot `rid`, loaded (model, meshes, parts), reloaded whenever the server rebuilds its model. */
function useRobot(rid: string | null) {
  const [robot, setRobot] = useState<Robot | null>(null)
  const [progress, setProgress] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [modelError, setModelError] = useState<string | null>(null)
  const [version, setVersion] = useState<string | null>(null)

  useEffect(() => {
    setRobot(null)
    setError(null)
    setModelError(null)
    setProgress(0)
    if (!rid) return
    let alive = true
    loadRobot(rid, (f) => alive && setProgress(f)).then(
      (r) => alive && setRobot(r),
      (e) => alive && setError(e instanceof Error ? e.message : String(e)),
    )
    // Reload the model when the server rebuilds it (studio/model_watch.py); reconnect if the server restarts.
    let ws: WebSocket | null = null
    let retry = 0
    let loaded: string | null = null
    const connect = () => {
      ws = new WebSocket(robotWs('/model', rid))
      ws.onmessage = (e) => {
        const msg: { type: string; version?: string; error: string | null; message?: string } = JSON.parse(e.data)
        if (msg.type === 'error') return // the robot can't be loaded: loadRobot reports why
        setModelError(msg.error)
        if (loaded === null) loaded = msg.version ?? null
        if (msg.version === loaded) return
        loaded = msg.version ?? null
        loadRobot(rid, undefined, true).then(
          (r) => {
            if (!alive || loaded !== msg.version) return // a newer version is on its way
            console.info(`${rid}: model reloaded (${msg.version})`)
            setRobot(r)
            setVersion(msg.version ?? null)
          },
          (err) => alive && setModelError(`model reload failed: ${err}`),
        )
      }
      ws.onclose = (e) => {
        if (alive && e.code !== 4404 && e.code !== 4503) retry = window.setTimeout(connect, 1500)
      }
    }
    connect()
    return () => {
      alive = false
      clearTimeout(retry)
      ws?.close()
    }
  }, [rid])
  return { robot, progress, error, modelError, version }
}

export function App() {
  const [tab, setTab] = useState<Tab>(urlTab)
  const [robots, setRobots] = useState<RobotEntry[] | null>(null)
  const [listError, setListError] = useState<string | null>(null)
  const [rid, setRid] = useState<string | null>(urlRobot)

  const refreshRobots = useCallback(async () => {
    try {
      const list = await api.robots()
      setRobots(list)
      setListError(null)
      return list
    } catch (e) {
      setListError(String(e))
      return null
    }
  }, [])
  useEffect(() => {
    refreshRobots().then((list) => {
      if (!list) return
      setRid((r) => (r && list.some((x) => x.id === r) ? r : (list.find((x) => x.initial) ?? list[0])?.id ?? null))
    })
  }, [refreshRobots])

  // the robot every API call of the tabs goes to (they are keyed by it, so they start over on a switch)
  if (rid) setRobotId(rid)
  const { robot: loaded, progress, error, modelError, version } = useRobot(rid)
  const robot = loaded && loaded.id === rid ? loaded : null
  const entry = robots?.find((r) => r.id === rid) ?? null

  useEffect(() => {
    if (robot) document.title = `${robot.info.name} Studio`
    else if (entry) document.title = `${entry.name} Studio`
  }, [robot, entry])
  const first = useRef(true)
  useEffect(() => {
    const url = `${location.pathname}${rid ? `?robot=${encodeURIComponent(rid)}` : ''}#${tab}`
    if (first.current) history.replaceState(null, '', url)
    else history.pushState(null, '', url)
    first.current = false
  }, [rid, tab])
  useEffect(() => {
    const back = () => {
      setTab(urlTab())
      const r = urlRobot()
      if (r) setRid(r)
    }
    window.addEventListener('popstate', back)
    return () => window.removeEventListener('popstate', back)
  }, [])

  const trains = !!robot && robot.info.targets.length > 0
  const drives = !!robot && robot.info.tasks.length > 0 && robot.info.controls.length > 0
  const enabled: Record<Tab, boolean> = {
    assembly: true, hardware: !!entry?.hardware_status, build: true, electronics: true, camera: !!entry?.camera,
    checks: true, training: trains, policies: drives,
  }
  // Camera and Hardware are known from the catalog. Training and Policies need the loaded adapter.
  const visible = TABS.filter((t) => enabled[t.id] || (!robot && (t.id === 'training' || t.id === 'policies')))
  const shown: Tab = enabled[tab] || !entry || (!robot && (tab === 'training' || tab === 'policies')) ? tab : 'assembly'
  const key = `${rid}:${version ?? ''}` // a robot switch or a reloaded model: the tab starts over

  const loading = (
    <div className="loading">
      <div>Loading {entry?.name ?? 'the robot'}…</div>
      <div className="bar">
        <div style={{ width: `${Math.round(progress * 100)}%` }} />
      </div>
    </div>
  )
  const failed = (what: string) => (
    <div className="overlay center error column">
      <div>
        {entry?.name ?? rid}: no {what}. {error}
      </div>
      <div className="muted small">The Build and Checks tabs work without it.</div>
    </div>
  )
  const needsRobot = (el: JSX.Element, what: string) => (robot ? el : error ? failed(what) : loading)

  return (
    <div className="app">
      <header className="topbar">
        <RobotMenu
          name={robot?.info.name ?? entry?.name ?? 'Robot'}
          current={rid}
          robots={robots}
          error={listError}
          onOpen={refreshRobots}
          onPick={(id) => setRid(id)}
        />
        <nav>
          {visible.map((t) => (
            <button key={t.id} className={t.id === shown ? 'active' : ''} aria-current={t.id === shown ? 'page' : undefined} onClick={() => setTab(t.id)}>
              {t.label}
            </button>
          ))}
        </nav>
      </header>
      <main>
        {!rid && !listError && robots?.length === 0 && <div className="overlay center">No robot.toml in this repository.</div>}
        {listError && <div className="overlay center error">Could not reach the studio: {listError}. Is the backend running?</div>}
        {rid && shown === 'assembly' && needsRobot(<AssemblyTab key={key} robot={robot!} />, 'model')}
        {rid && shown === 'hardware' && entry?.hardware_status && (
          <HardwareTab key={rid} rid={rid} robot={robot} modelError={error} />
        )}
        {rid && shown === 'build' && <BuildTab key={key} rid={rid} robot={robot} />}
        {rid && shown === 'electronics' && (
          <ElectronicsTab key={key} rid={rid} name={robot?.info.name ?? entry?.name ?? rid} />
        )}
        {rid && shown === 'camera' && entry?.camera && (
          <CameraTab key={rid} name={robot?.info.name ?? entry.name} camera={entry.camera} />
        )}
        {rid && shown === 'checks' && <ChecksTab key={key} rid={rid} robot={robot} robotError={error} />}
        {rid && shown === 'training' && needsRobot(<TrainingTab key={key} robot={robot!} />, 'training')}
        {rid && shown === 'policies' && needsRobot(<PolicyTab key={key} robot={robot!} />, 'policies')}
        {modelError && <pre className="model-error">{modelError}</pre>}
      </main>
    </div>
  )
}
