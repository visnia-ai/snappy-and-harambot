import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { Box3, Color } from 'three'
import { api } from '../api'
import { Section } from '../components/ui'
import { forwardKinematics, newPoses } from '../kinematics'
import type { Robot } from '../robot'
import { PartsView, partBox } from '../three/PartsView'
import { RobotView } from '../three/RobotView'
import { CameraFocus, Stage } from '../three/Stage'
import type { HardwareSnapshot, HardwareState, HardwareStatus, PartInfo } from '../types'
import { estimateHarambotBattery } from './harambotBattery'
import { HardwareCamera } from './HardwareCamera'
import { HardwareMotion } from './HardwareMotion'
import { HardwareServices } from './HardwareServices'
import './hardware.css'

const COMPONENTS = [
  { id: 'pi', label: 'Raspberry Pi 3 A+', part: 'Compute board Raspberry Pi' },
  { id: 'adapter', label: 'Waveshare servo adapter', part: 'Waveshare Bus Servo Adapter' },
  { id: 'imu', label: 'BNO085 IMU', part: 'IMU Adafruit BNO085' },
  { id: 'camera', label: 'Nose camera', part: 'Camera Raspberry Pi Camera Module' },
] as const

const STATES: Record<HardwareState, string> = {
  online: 'Online',
  disconnected: 'Disconnected',
  unavailable: 'Unavailable',
  busy: 'In use',
  fault: 'Fault',
  unverified: 'Unverified',
}
const COLORS: Record<HardwareState, Color> = {
  online: new Color('#3ddc84'),
  disconnected: new Color('#ff5f6d'),
  unavailable: new Color('#647183'),
  busy: new Color('#ffb703'),
  fault: new Color('#ffb703'),
  unverified: new Color('#ffb703'),
}
const UNAVAILABLE: HardwareStatus = { state: 'unavailable' }
const SERVO_PART = /^Servo (\d+) \S+ \(([^)]+)\)/
// Snappy's parts (crab-hd1910-hang): a servo by its joint (base_link/servo_LF_J0; the snapshot gives each bus ID its
// joint), the boards by their own names
const JOINT_PART = /(?:^|\/)servo_([LR][FMR]_J\d)$/
const PART_NAMES: Record<string, string> = { pi: 'pi', bus_adapter: 'adapter', imu: 'imu' }

interface Device {
  id: string
  label: string
  reading?: HardwareStatus
}

function statusLabel({ id, reading }: Device) {
  if (!reading) return 'Checking…'
  const { state, reason } = reading
  if (reason === 'corrupt_reply') return id === 'adapter' ? 'Corrupt replies' : 'Corrupt reply'
  if (id === 'adapter' && state === 'online') return 'Bus verified'
  if (state !== 'disconnected' || id === 'pi') return STATES[state]
  return id === 'camera' ? 'Not detected' : 'No reply'
}

function Status({ device }: { device: Device }) {
  const state = device.reading?.state
  return <span className={`hardware-status ${state ?? ''}`}>{statusLabel(device)}</span>
}

function useHardware(rid: string) {
  const [result, setResult] = useState<HardwareSnapshot | 'error' | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    let timer: number
    const poll = async () => {
      try {
        const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(14_000)])
        const snapshot = await api.hardware(rid, signal)
        if (!controller.signal.aborted) setResult(snapshot)
      } catch {
        if (!controller.signal.aborted) setResult('error')
      }
      if (!controller.signal.aborted) timer = window.setTimeout(poll, 2500)
    }
    void poll()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [rid])
  return result
}

function mapParts(parts: PartInfo[] | undefined) {
  const partIds = new Map<number, string>()
  const servos = new Map<string, string>()
  const jointParts = new Map<number, string>()
  parts?.forEach((part, index) => {
    if (part.kind === 'servo') {
      const match = SERVO_PART.exec(part.name)
      const joint = JOINT_PART.exec(part.name)
      if (match) {
        partIds.set(index, match[1])
        servos.set(match[1], match[2])
      } else if (joint) jointParts.set(index, joint[1])
    } else if (part.kind === 'component' && PART_NAMES[part.name.split('/').pop() ?? '']) {
      partIds.set(index, PART_NAMES[part.name.split('/').pop()!])
    } else if (part.kind === 'component') {
      const device = COMPONENTS.find(({ part: prefix }) => part.name.startsWith(prefix))
      if (device) partIds.set(index, device.id)
    }
  })
  return { partIds, servos, jointParts }
}

function HardwareModel({
  robot, partIds, states, selected, select,
}: {
  robot: Robot
  partIds: Map<number, string>
  states: Map<string, HardwareState | undefined>
  selected: string | null
  select: (id: string | null) => void
}) {
  const poses = useMemo(() => {
    const pose = forwardKinematics(robot.model, robot.defaultQpos, newPoses(robot.model))
    return { current: [pose] }
  }, [robot])
  const hiddenBodies = useMemo(() => {
    const names = new Set(robot.info.body_groups?.['Detached rollerblades'])
    return new Set(robot.model.bodies.filter((body) => names.has(body.name)).map((body) => body.id))
  }, [robot])
  const highlight = useMemo(() => new Set(partIds.keys()), [partIds])
  const colors = useMemo(() => {
    const colors = new Map<number, Color>()
    for (const [part, id] of partIds) colors.set(part, COLORS[states.get(id) ?? 'unavailable'])
    return colors
  }, [partIds, states])
  const focus = useMemo(() => {
    if (selected === null) return null
    const box = new Box3()
    for (const [part, id] of partIds) if (id === selected) box.union(partBox(robot, poses.current[0], part))
    return box.isEmpty() ? null : box.expandByScalar(0.012)
  }, [partIds, poses, robot, selected])

  return (
    <Stage gizmo onPointerMissed={() => select(null)}>
      {robot.parts ? (
        <PartsView
          robot={robot} poses={poses} hiddenBodies={hiddenBodies} ghost highlight={highlight} highlightColors={colors} pickHighlightedOnly
          onPick={(part) => select(part === null ? null : partIds.get(part) ?? null)}
        />
      ) : <RobotView robot={robot} poses={poses} count={1} hiddenBodies={hiddenBodies} />}
      <CameraFocus box={focus} />
    </Stage>
  )
}

const reading = (value: number | undefined, decimals: number, unit = '') =>
  value === undefined ? undefined : `${value.toFixed(decimals)}${unit}`
const vector = (value: number[], unit: string) => `${value.map((axis) => axis.toFixed(2)).join(' / ')} ${unit}`
const timeOf = (iso: string) => new Date(iso).toLocaleTimeString()

function uptime(seconds?: number) {
  if (seconds === undefined) return
  const minutes = Math.floor(seconds / 60)
  const hours = Math.floor(minutes / 60)
  return hours >= 24 ? `${Math.floor(hours / 24)}d ${hours % 24}h` : hours > 0 ? `${hours}h ${minutes % 60}m` : `${minutes}m`
}

function power(flags?: number) {
  if (flags === undefined) return
  if (flags & 1) return 'Undervoltage'
  if (flags & 4) return 'Throttled'
  if (flags & 8) return 'Temperature limit active'
  if (flags & 2) return 'Frequency capped'
  if (flags & 0x10000) return 'Undervoltage since boot'
  return 'Normal'
}

function PiShutdown({ rid, online }: { rid: string; online: boolean }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const title = useId()
  const [state, setState] = useState<'idle' | 'requesting' | 'scheduled'>('idle')
  const [error, setError] = useState<string | null>(null)

  const shutdown = async () => {
    dialog.current?.close()
    setState('requesting')
    setError(null)
    try {
      await api.shutdownPi(rid)
      setState('scheduled')
    } catch (error) {
      setState('idle')
      setError(error instanceof Error ? error.message : String(error))
    }
  }

  return (
    <div className="hardware-power">
      <button type="button" className="danger" disabled={!online || state !== 'idle'} onClick={() => dialog.current?.showModal()}>
        {state === 'requesting' ? 'Requesting shutdown…' : state === 'scheduled' ? 'Shutdown requested' : 'Shut down Pi'}
      </button>
      {error && <p className="hardware-detail error" role="alert">{error}</p>}
      <dialog ref={dialog} className="hardware-shutdown-dialog" aria-labelledby={title}>
        <p id={title}>Shut down the Raspberry Pi?</p>
        <form method="dialog">
          <button type="submit">Cancel</button>
          <button type="button" className="danger" onClick={() => void shutdown()}>Shut down</button>
        </form>
      </dialog>
    </div>
  )
}

function Detail({ rid, device, snapshot }: { rid: string; device: Device; snapshot: HardwareSnapshot | null }) {
  let fields: [string, string | undefined][] = []
  let detail = device.reading?.detail
  const { pi, adapter, imu, camera } = snapshot ?? {}
  if (device.id === 'pi') {
    fields = [
      ['Hostname', pi?.hostname], ['CPU temperature', reading(pi?.temperature_c, 1, ' °C')],
      ['Uptime', uptime(pi?.uptime_s)], ['Power', power(pi?.power_flags)], ['Robot program', pi?.runtime],
      ['Last seen', pi?.state !== 'online' && snapshot?.last_seen_at ? timeOf(snapshot.last_seen_at) : undefined],
    ]
  } else if (device.id === 'adapter') {
    fields = [
      ['UART', adapter?.port],
      ['Valid replies', adapter?.responding === undefined ? undefined : `${adapter.responding} / ${adapter.expected}`],
      ['Corrupt replies', adapter?.corrupt === undefined ? undefined : String(adapter.corrupt)],
    ]
    detail ??= adapter?.state === 'unverified' ? 'Waiting for a valid servo reply over UART.' : undefined
  } else if (device.id === 'imu') {
    fields = [
      ['Acceleration (X / Y / Z)', imu?.acceleration_ms2 ? vector(imu.acceleration_ms2, 'm/s²') : undefined],
      ['Gyroscope (X / Y / Z)', imu?.gyro_rad_s ? vector(imu.gyro_rad_s, 'rad/s') : undefined],
      ['Gravity in the body (X / Y / Z)', imu?.gravity ? vector(imu.gravity, 'g') : undefined],
      ['New readings', reading(imu?.rate_hz, 0, ' a second')],
    ]
  } else if (device.id === 'camera') {
    fields = [['Sensor', camera?.sensor]]
  } else {
    const servo = snapshot?.servos[device.id]
    fields = [
      ['Bus ID', device.id], ['Joint angle', reading(servo?.joint_deg, 1, '°')], ['Target', reading(servo?.target_deg, 1, '°')],
      ['Encoder angle', reading(servo?.angle_deg, 1, '°')], ['Current', reading(servo?.current_ma, 0, ' mA')],
      ['Position', reading(servo?.position_ticks, 0, ' ticks')], ['Load', reading(servo?.load_pct, 1, '%')],
      ['Supply', reading(servo?.voltage_v, 1, ' V')], ['Temperature', reading(servo?.temperature_c, 0, ' °C')],
      ['Status byte', servo?.status_byte ? `0x${servo.status_byte.toString(16).padStart(2, '0')}` : undefined],
    ]
  }
  const available = fields.filter(([, value]) => value !== undefined)
  return (
    <Section title={device.label} right={<Status device={device} />}>
      {available.length > 0 && (
        <dl className="hardware-readings">
          {available.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
        </dl>
      )}
      {detail && <p className="hardware-detail muted">{detail}</p>}
      {device.id === 'pi' && snapshot?.can_shutdown && (
        <PiShutdown key={pi?.state} rid={rid} online={pi?.state === 'online'} />
      )}
    </Section>
  )
}

function DeviceRow({ device, active, select }: { device: Device; active: boolean; select: (id: string) => void }) {
  return (
    <li>
      <button className="hardware-row" aria-pressed={active} onClick={() => select(device.id)}>
        <span>{device.label}</span>
        <Status device={device} />
      </button>
    </li>
  )
}

function HarambotPower({ snapshot }: { snapshot: HardwareSnapshot | null }) {
  const [source, setSource] = useState('')
  const online = snapshot?.pi.state === 'online'
  useEffect(() => {
    if (!online) setSource('')
  }, [online])
  const estimate = source === 'battery' ? estimateHarambotBattery(snapshot) : null
  const pausedAt = snapshot?.preparing_pose && estimate?.state === 'available' ? snapshot.checked_at : null

  return (
    <Section title="Power" right={pausedAt && (
      <time className="muted" dateTime={pausedAt}>Last idle reading · {timeOf(pausedAt)}</time>
    )}>
      <label className="hardware-power-source">
        <span>Power source</span>
        <select value={source} onChange={(event) => setSource(event.currentTarget.value)}>
          <option value="">Select source</option>
          <option value="battery">Battery</option>
          <option value="bench">Bench supply</option>
        </select>
      </label>
      {estimate?.state === 'available' && (
        <dl className="hardware-readings">
          <div>
            <dt>Estimated battery</dt>
            <dd><strong>≈{estimate.percent}%</strong> <span className="muted">· {estimate.volts.toFixed(1)} V</span></dd>
          </div>
        </dl>
      )}
      {estimate?.state === 'waiting' && <p className="hardware-detail muted" role="status">Waiting for idle servos.</p>}
      {estimate?.state === 'unavailable' && <p className="hardware-detail muted" role="status">Servo voltage unavailable.</p>}
    </Section>
  )
}

export function HardwareTab({ rid, robot, modelError }: { rid: string; robot: Robot | null; modelError: string | null }) {
  const result = useHardware(rid)
  const snapshot = result === 'error' ? null : result
  const [selected, select] = useState<string | null>(null)
  const [motionAllowed, setMotionAllowed] = useState(false)
  const [cameraAllowed, setCameraAllowed] = useState(false)
  useEffect(() => {
    if (!snapshot) return  // a missed poll must not end a motion session or a camera feed
    setMotionAllowed(snapshot.can_control)
    setCameraAllowed(snapshot.can_view_camera)
  }, [snapshot])
  const parts = robot?.parts?.info
  const mapped = useMemo(() => mapParts(parts), [parts])
  const { servos } = mapped
  const fallback = result === null ? undefined : UNAVAILABLE
  const components = COMPONENTS.filter(({ id }) => !(id === 'camera' && snapshot?.camera?.none))
    .map(({ id, label }) => ({ id, label, reading: snapshot?.[id] ?? fallback }))
  // servos found by their joint (Snappy): through the snapshot's labels, bus ID by joint
  const byJoint = new Map(Object.entries(snapshot?.servos ?? {}).flatMap(([id, st]) => st?.joint ? [[st.joint, id] as const] : []))
  const jointKey = [...byJoint].join(',')
  const partIds = useMemo(() => {
    const ids = new Map(mapped.partIds)
    for (const [part, joint] of mapped.jointParts) { const id = byJoint.get(joint); if (id) ids.set(part, id) }
    return ids
  }, [mapped, jointKey]) // eslint-disable-line react-hooks/exhaustive-deps
  const names = new Map(servos)
  for (const [id, status] of Object.entries(snapshot?.servos ?? {})) if (status) names.set(id, status.label)
  const servoFallback = snapshot?.adapter.state === 'busy' ? snapshot.adapter : fallback
  const joints = [...names.keys()].sort((a, b) => Number(a) - Number(b)).map((id) => ({
    id,
    label: names.get(id)!,
    reading: snapshot?.servos[id] ?? servoFallback,
  }))
  const devices = [...components, ...joints]
  const active = devices.find(({ id }) => id === selected) ?? components[0]
  const states = new Map(devices.map(({ id, reading }) => [id, reading?.state]))
  const responding = snapshot?.adapter.responding

  return (
    <div className="tab-layout no-right hardware-layout">
      <aside className="panel left" aria-label="Hardware components">
        {rid === 'harambot-v1.1' && <HarambotPower snapshot={snapshot} />}
        <HardwareServices rid={rid} />
        <div className="hardware-components">
          <Section title="Components" right={snapshot && <time dateTime={snapshot.checked_at} title="Last checked" className="muted">{timeOf(snapshot.checked_at)}</time>}>
            <ul className="hardware-list">
              {components.map((device) => <DeviceRow key={device.id} device={device} active={active.id === device.id} select={select} />)}
            </ul>
            {snapshot?.preparing_pose && <p className="hardware-detail">Diagnostics paused for pose preparation.</p>}
            {result === 'error' && <p className="hardware-detail" role="status">Studio connection lost. Retrying…</p>}
          </Section>
        </div>
        {joints.length > 0 && (
          <Section title="Servos" right={responding !== undefined && <span className="muted">{responding}/{snapshot?.adapter.expected} valid replies</span>}>
            <ul className="hardware-list hardware-servos">
              {joints.map((device) => <DeviceRow key={device.id} device={device} active={active.id === device.id} select={select} />)}
            </ul>
          </Section>
        )}
      </aside>
      <div className="viewport">
        {robot ? <HardwareModel robot={robot} partIds={partIds} states={states} selected={selected} select={select} />
          : <div className="overlay center muted">{modelError ? 'Assembly unavailable' : 'Loading assembly…'}</div>}
        {robot && selected !== null && <div className="isolation-bar"><button onClick={() => select(null)}>← Whole robot</button></div>}
        {motionAllowed && <HardwareMotion rid={rid} online={snapshot?.pi.state === 'online'}
          canHoldPose={snapshot?.can_hold_pose === true} previewPolicies={snapshot?.motion?.policies ?? []} />}
        <aside className="hardware-card" aria-label="Component readings">
          {cameraAllowed && <HardwareCamera rid={rid} online={snapshot?.pi.state === 'online'} />}
          <Detail rid={rid} device={active} snapshot={snapshot} />
        </aside>
      </div>
    </div>
  )
}
