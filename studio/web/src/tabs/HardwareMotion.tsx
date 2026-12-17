import { useCallback, useEffect, useRef, useState } from 'react'
import { robotWs } from '../api'
import { Section } from '../components/ui'

const DIRECTIONS = [
  ['forward', '↑', 'Forward'],
  ['left', '←', 'Left'],
  ['backward', '↓', 'Backward'],
  ['right', '→', 'Right'],
] as const

const POLICY_LABELS: Record<string, string> = {
  stand: 'Stand',
  wave: 'Wave',
  sit: 'Sit',
  fours: 'All fours',
  pushup: 'Push-ups',
  dance: 'Dance',
  kick: 'Kick',
  chest_beat: 'Chest beat',
  somersault: 'Somersault',
  reverse_somersault: 'Backward somersault',
  reverse_somersault_monkey: 'Backward Somersault Monkey',
}

type Direction = (typeof DIRECTIONS)[number][0]
type Hold = { direction: Direction; source: number | 'keyboard' }
type Phase = 'idle' | 'starting' | 'planning' | 'prepared' | 'frozen' | 'ramping' | 'ready' | 'stopping'
type MotionState = { state: string; can_walk: boolean; policies: string[] }
type Event =
  | { type: 'starting' | 'planning' | 'prepared' | 'frozen' }
  | { type: 'ramping'; seconds?: number }
  | ({ type: 'ready' | 'state' } & MotionState)
  | { type: 'policy'; policy: string; accepted: boolean; message?: string }
  | { type: 'blocked'; message: string }
  | { type: 'ended'; message: string; torque_off?: boolean }

export function HardwareMotion({ rid, online, canHoldPose, previewPolicies }:
  { rid: string; online: boolean; canHoldPose: boolean; previewPolicies: string[] }) {
  const socket = useRef<WebSocket | null>(null)
  const timer = useRef<number>()
  const hold = useRef<Hold | null>(null)
  const stopping = useRef(false)
  const motionRequested = useRef(false)
  const [prepareAgain, setPrepareAgain] = useState(0)
  const [held, setHeld] = useState<Direction | null>(null)
  const [speed, setSpeed] = useState(0.1)
  const speedRef = useRef(speed)
  const [phase, setPhase] = useState<Phase>('idle')
  const [rampSeconds, setRampSeconds] = useState<number>()
  const [motion, setMotion] = useState<MotionState | null>(null)
  const [selection, setSelection] = useState('')
  const [pending, setPending] = useState(false)
  const [feedback, setFeedback] = useState({ message: '', error: false })

  const send = useCallback((command: object) => {
    const ws = socket.current
    if (ws?.readyState !== WebSocket.OPEN || ws.bufferedAmount > 1024) return false
    ws.send(JSON.stringify(command))
    return true
  }, [])

  const heartbeat = useCallback(() => {
    if (!stopping.current) send({ type: 'heartbeat', direction: hold.current?.direction ?? null, speed: speedRef.current })
  }, [send])

  const release = useCallback((source?: Hold['source']) => {
    if (!hold.current || (source !== undefined && source !== hold.current.source)) return
    hold.current = null
    setHeld(null)
    heartbeat()
  }, [heartbeat])

  const stop = useCallback(() => {
    const ws = socket.current
    if (!ws || stopping.current) return
    stopping.current = true
    window.clearInterval(timer.current)
    release()
    if (ws.readyState === WebSocket.CONNECTING) {
      socket.current = null
      ws.close()
      setPhase('idle')
      setFeedback({ message: 'Motion startup cancelled.', error: false })
      return
    }
    setPhase('stopping')
    if (!send({ type: 'stop' })) ws.close()
  }, [release, send])

  useEffect(() => {
    const blur = () => release()
    const visibility = () => {
      // Hidden: let go of the arrows but keep the session; the server keeps the Pi's watchdog fed.
      if (document.hidden) release()
      else setPrepareAgain((n) => n + 1)
    }
    window.addEventListener('blur', blur)
    window.addEventListener('pagehide', stop)
    document.addEventListener('visibilitychange', visibility)
    return () => {
      window.removeEventListener('blur', blur)
      window.removeEventListener('pagehide', stop)
      document.removeEventListener('visibilitychange', visibility)
      window.clearInterval(timer.current)
      const ws = socket.current
      send({ type: 'stop' })
      socket.current = null
      ws?.close()
    }
  }, [release, send, stop])

  const connect = useCallback((mode: 'prepare' | 'arm') => {
    if (socket.current || !online) return
    const ws = new WebSocket(robotWs('/hardware', rid))
    socket.current = ws
    stopping.current = false
    motionRequested.current = mode === 'arm'
    setMotion(null)
    setRampSeconds(undefined)
    setFeedback({ message: '', error: false })
    setPhase('starting')
    let ended = false
    let armed = false
    let reprepare = false

    ws.onopen = () => {
      if (socket.current !== ws) return
      if (!send({ type: mode })) {
        ws.close()
        return
      }
      heartbeat()
      timer.current = window.setInterval(heartbeat, 150)
    }
    ws.onmessage = ({ data }) => {
      if (socket.current !== ws) return
      const event = JSON.parse(data) as Event
      if (event.type === 'ended') {
        ended = true
        reprepare = mode === 'prepare' && motionRequested.current && event.torque_off === true && stopping.current
        window.clearInterval(timer.current)
        setFeedback({
          message: armed && event.torque_off ? `Torque off. ${event.message}` : event.message,
          error: event.torque_off !== true,
        })
        setPhase('idle')
        setMotion(null)
        setPending(false)
      } else if (!stopping.current) {
        if (event.type === 'frozen') {
          // Torque is on from here: the joints hold where they are while the route is checked.
          armed = true
          setPhase('frozen')
        } else if (event.type === 'planning') {
          if (!armed) setPhase('planning')
        } else if (event.type === 'prepared' && !motionRequested.current) {
          setPhase('prepared')
        } else if (event.type === 'ramping') {
          armed = true
          setRampSeconds(event.seconds)
          setPhase('ramping')
        } else if (event.type === 'ready' || event.type === 'state') {
          armed = true
          setMotion(event)
          setPhase('ready')
          if (!event.can_walk) release()
        } else if (event.type === 'policy') {
          setPending(false)
          setFeedback({
            message: event.message ?? `${POLICY_LABELS[event.policy] ?? event.policy} accepted.`,
            error: !event.accepted,
          })
        } else if (event.type === 'blocked') {
          release()
          setPending(false)
          setFeedback({ message: event.message, error: true })
        }
      }
    }
    ws.onclose = () => {
      if (socket.current !== ws) return
      socket.current = null
      window.clearInterval(timer.current)
      release()
      setPhase('idle')
      setMotion(null)
      setPending(false)
      if (!ended) setFeedback({
        message: armed || motionRequested.current
          ? 'Studio disconnected. Torque release is unverified.'
          : 'Could not connect to motion control.',
        error: true,
      })
      if (reprepare && !document.hidden) setPrepareAgain((n) => n + 1)
    }
  }, [heartbeat, online, release, rid, send])

  useEffect(() => {
    if (canHoldPose && online && !document.hidden) connect('prepare')
  }, [canHoldPose, connect, online, prepareAgain])

  function enable() {
    if (phase === 'prepared') {
      if (!send({ type: 'hold' })) {
        socket.current?.close()
        return
      }
      motionRequested.current = true
      setPhase('starting')
    } else if (phase === 'idle') {
      connect(canHoldPose ? 'prepare' : 'arm')
    }
  }

  const canWalk = phase === 'ready' && motion?.can_walk === true && !pending
  const policies = motion?.policies ?? previewPolicies
  const selectedPolicy = policies.includes(selection) ? selection : policies[0] ?? ''

  function begin(direction: Direction, source: Hold['source']) {
    if (!canWalk || hold.current || stopping.current) return
    hold.current = { direction, source }
    setHeld(direction)
    setFeedback({ message: '', error: false })
    heartbeat()
  }

  function runPolicy() {
    if (phase !== 'ready' || hold.current || pending || !selectedPolicy) return
    if (send({ type: 'policy', policy: selectedPolicy })) {
      setPending(true)
      setFeedback({ message: '', error: false })
    }
  }

  const status = phase === 'ready' && motion ? (motion.state === 'hold' ? 'Holding default pose'
    : motion.state === 'wave' ? 'Waving' : POLICY_LABELS[motion.state] ?? motion.state.replaceAll('_', ' '))
    : { idle: online ? 'Idle' : 'Pi unavailable', starting: 'Connecting…', planning: 'Checking path…',
        prepared: 'Ready to position', frozen: 'Holding, checking path…', ramping: 'Positioning…',
        stopping: 'Releasing torque…', ready: 'Ready' }[phase]
  const prompt = motion?.state === 'hold' && selectedPolicy === 'wave'
    ? 'Keep the right arm clear and the torso supported.'
    : canHoldPose && (phase === 'starting' || phase === 'planning')
    ? 'Preparing with torque off.'
    : phase === 'frozen'
    ? 'Torque is on. Keep supporting the torso while the path is checked.'
    : phase === 'idle' || phase === 'prepared'
    ? (canHoldPose ? 'Support the torso with both feet clear before moving.'
      : 'Enabling torque moves Harambot into its standing pose.')
    : phase === 'ramping' && rampSeconds !== undefined
      ? `Moving slowly. About ${Math.ceil(rampSeconds)} seconds to the default pose.`
      : 'Hold an arrow to walk. Stop releases torque.'

  return (
    <aside className="hardware-motion" aria-label="Hardware motion controls">
      <Section title="Motion" right={<span className="hardware-motion-state muted">{status}</span>}>
        <div className="hardware-motion-power">
          <button type="button" className="primary" onClick={enable}
            disabled={!online || (phase !== 'idle' && phase !== 'prepared')}>
            {canHoldPose ? (phase === 'idle' ? 'Prepare Pose' : 'Hold Default Pose') : 'Enable torque'}
          </button>
          <button type="button" className="danger" onClick={stop} disabled={phase === 'idle' || phase === 'stopping'}>
            Stop
          </button>
        </div>
        <div className="hardware-dpad" role="group" aria-label="Hold to walk">
          {DIRECTIONS.map(([direction, icon, label]) => (
            <button
              key={direction} type="button" className={`hardware-direction-${direction}`}
              aria-label={label} title={label} disabled={!canWalk} data-held={held === direction}
              onPointerDown={(event) => {
                if (event.button !== 0 || !event.isPrimary || hold.current) return
                event.currentTarget.setPointerCapture(event.pointerId)
                begin(direction, event.pointerId)
              }}
              onPointerUp={(event) => release(event.pointerId)}
              onPointerCancel={(event) => release(event.pointerId)}
              onLostPointerCapture={(event) => release(event.pointerId)}
              onKeyDown={(event) => {
                if (event.key !== ' ' && event.key !== 'Enter') return
                event.preventDefault()
                if (!event.repeat) begin(direction, 'keyboard')
              }}
              onKeyUp={(event) => {
                if (event.key !== ' ' && event.key !== 'Enter') return
                event.preventDefault()
                release('keyboard')
              }}
              onBlur={() => release('keyboard')}
            >{icon}</button>
          ))}
        </div>
        <label className="hardware-motion-speed">
          <span>Speed</span>
          <input type="range" min={0.02} max={0.25} step={0.01} value={speed} aria-label="Walking speed"
            onChange={(event) => {
              const value = Number(event.target.value)
              speedRef.current = value
              setSpeed(value)
            }} />
          <output>{speed.toFixed(2)} m/s</output>
        </label>
        <div className="hardware-motion-policy">
          <select aria-label="Policy" disabled={!policies.length || phase === 'stopping'}
            value={selectedPolicy} onChange={(event) => setSelection(event.target.value)}>
            {!policies.length && <option value="">Policy</option>}
            {policies.map((policy) => <option key={policy} value={policy}>{POLICY_LABELS[policy] ?? policy}</option>)}
          </select>
          <button type="button" onClick={runPolicy} disabled={!selectedPolicy || phase !== 'ready' || !!held || pending}>
            Run
          </button>
        </div>
        <p className="hardware-motion-result" role="status" data-error={feedback.error}>
          {feedback.message || prompt}
        </p>
      </Section>
    </aside>
  )
}
