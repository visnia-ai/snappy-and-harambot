// Tab 3: learned policies, driven live. A robot with skill_tasks runs one policy per task together (by default the
// reviewed run, or newest compatible run of each, any can be swapped or left out; Settings' Policy mode picks one run
// instead); otherwise pick a run and checkpoint. Drive
// the robot with the keys its adapter binds (RobotManifest.controls, e.g. WASD to walk): held keys add to a command
// axis, pressed ones send an action (sit, somersault, push, reset). A key can serve several controls, each for the
// policies of some tasks (Control.tasks): it goes to the one that suits the policy running, and a key that suits none
// does nothing. The Controls legend greys the controls that don't suit the policy running (hiding a set of them whose
// keys other controls share), lights up with the keys held and can be clicked too. A task with terrain (robogym's
// walk-terrain, climb-step) is drawn under the robot; `status` (robogym: what the policy was trained for, its move or
// band) shows under the controls.

import { Grid } from '@react-three/drei'
import { useFrame } from '@react-three/fiber'
import { useCallback, useEffect, useMemo, useRef, useState, type MutableRefObject } from 'react'
import * as THREE from 'three'
import { api, robotWs } from '../api'
import { Section, Slider, Toggle } from '../components/ui'
import { useRuns } from '../hooks'
import { forwardKinematics, newPoses, POSE } from '../kinematics'
import type { Robot } from '../robot'
import { RobotModel } from '../three/RobotModel'
import { FollowCamera, Stage } from '../three/Stage'
import { Terrain } from '../three/Terrain'
import type { Checkpoint, LiveFrame, LiveItem, LiveTerrain, RobotManifest, RunInfo, TerrainView } from '../types'

type Control = RobotManifest['controls'][number]

const KEY_NAMES: Record<string, string> = {
  ' ': 'Space',
  arrowup: '↑',
  arrowdown: '↓',
  arrowleft: '←',
  arrowright: '→',
  escape: 'Esc',
  enter: '↵',
  shift: '⇧',
}
const keyName = (k: string) => KEY_NAMES[k] ?? k.toUpperCase()

// ---------------------------------------------------------------------------------------------- 3D
function LiveSpheres({ frame }: { frame: MutableRefObject<LiveFrame | null> }) {
  const mesh = useRef<THREE.InstancedMesh>(null)
  const matrix = useMemo(() => new THREE.Matrix4(), [])
  useFrame(() => {
    if (!mesh.current) return
    const spheres = frame.current?.spheres ?? []
    mesh.current.count = Math.min(spheres.length, 16)
    spheres.slice(0, 16).forEach(({ position, radius }, i) => {
      matrix.makeScale(radius, radius, radius).setPosition(...position)
      mesh.current!.setMatrixAt(i, matrix)
    })
    mesh.current.instanceMatrix.needsUpdate = true
  })
  return <instancedMesh ref={mesh} args={[undefined, undefined, 16]} frustumCulled={false} castShadow>
    <sphereGeometry args={[1, 24, 16]} />
    <meshStandardMaterial color="#f5f5f5" roughness={0.8} />
  </instancedMesh>
}

type ItemBoxes = { pos: number[]; quat: number[]; boxes: { half: number[]; pos: number[] }[] }

/** Poses `item`'s boxes from instance n of `mesh` on; returns the next free instance. Sets `body` to its pose. */
function poseBoxes(mesh: THREE.InstancedMesh, n: number, item: ItemBoxes, body: THREE.Matrix4, part: THREE.Matrix4) {
  const [w, x, y, z] = item.quat
  body.compose(new THREE.Vector3(...item.pos), new THREE.Quaternion(x, y, z, w), new THREE.Vector3(1, 1, 1))
  for (const box of item.boxes) {
    if (n >= 16) break
    part.makeScale(2 * box.half[0], 2 * box.half[1], 2 * box.half[2]).setPosition(box.pos[0], box.pos[1], box.pos[2])
    mesh.setMatrixAt(n++, part.premultiply(body))
  }
  return n
}

/** A task's items (LiveFrame.items: robogym's [item], the toy knife a person hands to a claw), each a set of boxes on
 * one body, posed every frame, in amber to stand out from the robot. While the person holds it (LiveFrame.item state
 * 'in_hand'), a marker for their fingers on its far end (the simulation's hand is a weld at the item's centre, with
 * nothing to collide with); for one held ahead of the crab, its outline where the next hand-over holds it (ghost),
 * while it waits or for a few seconds after the Item panel moved it (`ghostUntil`, ms). */
function LiveItems({ frame, ghostUntil }: { frame: MutableRefObject<LiveFrame | null>; ghostUntil: MutableRefObject<number> }) {
  const mesh = useRef<THREE.InstancedMesh>(null)
  const ghost = useRef<THREE.InstancedMesh>(null)
  const hand = useRef<THREE.Mesh>(null)
  const [body, part] = useMemo(() => [new THREE.Matrix4(), new THREE.Matrix4()], [])
  useFrame(() => {
    if (!mesh.current || !ghost.current || !hand.current) return
    const f = frame.current
    let n = 0
    hand.current.visible = false
    for (const item of f?.items ?? []) {
      n = poseBoxes(mesh.current, n, item, body, part)
      if (f?.item?.state === 'in_hand') {
        const end = Math.max(...item.boxes.map((b) => b.pos[0] + b.half[0]))
        hand.current.position.set(end + 0.012, 0, 0).applyMatrix4(body)
        hand.current.visible = true
      }
    }
    mesh.current.count = n
    mesh.current.instanceMatrix.needsUpdate = true
    const g = f?.item?.ghost
    const showGhost = !!g && (f?.item?.state === 'waiting' || performance.now() < ghostUntil.current)
    ghost.current.count = showGhost && g ? poseBoxes(ghost.current, 0, g, body, part) : 0
    ghost.current.instanceMatrix.needsUpdate = true
  })
  return <>
    <instancedMesh ref={mesh} args={[undefined, undefined, 16]} frustumCulled={false} castShadow>
      <boxGeometry args={[1, 1, 1]} />
      <meshStandardMaterial color="#ffb020" emissive="#6a3c00" roughness={0.45} metalness={0.1} />
    </instancedMesh>
    <instancedMesh ref={ghost} args={[undefined, undefined, 16]} frustumCulled={false}>
      <boxGeometry args={[1, 1, 1]} />
      <meshBasicMaterial color="#ffb020" transparent opacity={0.3} depthWrite={false} />
    </instancedMesh>
    <mesh ref={hand} visible={false}>
      <sphereGeometry args={[0.016, 20, 14]} />
      <meshStandardMaterial color="#e0b49a" transparent opacity={0.65} roughness={0.8} />
    </mesh>
  </>
}

/** A live session's terrain: robogym's height field (TerrainView, drawn by three/Terrain) or a Mico-family adapter's
 * named surface (LiveTerrain: flat, rough, soft mat, obstacles, a tiled floor with rugs). */
type AnyTerrain = TerrainView | LiveTerrain
const isLiveTerrain = (t: AnyTerrain | null | undefined): t is LiveTerrain => !!t && 'kind' in t

/** A surface's solids (LiveTerrain.shapes): boxes and spheres instanced (a tiled floor has hundreds), capsules one
 * by one, each in its own colour. */
function TerrainShapes({ shapes }: { shapes: NonNullable<LiveTerrain['shapes']> }) {
  const boxes = useMemo(() => shapes.filter((s) => s.type === 'box'), [shapes])
  const spheres = useMemo(() => shapes.filter((s) => s.type === 'sphere'), [shapes])
  const capsules = useMemo(() => shapes.filter((s) => s.type === 'capsule'), [shapes])
  const boxRef = useRef<THREE.InstancedMesh>(null)
  const sphereRef = useRef<THREE.InstancedMesh>(null)
  useEffect(() => {
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), s = new THREE.Vector3(), c = new THREE.Color()
    const fill = (mesh: THREE.InstancedMesh | null, list: typeof shapes, scale: (size: number[]) => [number, number, number]) => {
      if (!mesh) return
      list.forEach((shape, i) => {
        const [w, x, y, z] = shape.quat
        m.compose(p.set(...shape.position), q.set(x, y, z, w), s.set(...scale(shape.size)))
        mesh.setMatrixAt(i, m)
        mesh.setColorAt(i, c.set(shape.color))
      })
      mesh.instanceMatrix.needsUpdate = true
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true
      mesh.computeBoundingSphere()
    }
    fill(boxRef.current, boxes, (size) => [size[0], size[1], size[2]])
    fill(sphereRef.current, spheres, (size) => [size[0], size[0], size[0]])
  }, [boxes, spheres])
  return <group>
    {!!boxes.length && <instancedMesh key={`b${boxes.length}`} ref={boxRef} args={[undefined, undefined, boxes.length]} castShadow receiveShadow>
      <boxGeometry args={[1, 1, 1]} /><meshStandardMaterial roughness={0.6} />
    </instancedMesh>}
    {!!spheres.length && <instancedMesh key={`s${spheres.length}`} ref={sphereRef} args={[undefined, undefined, spheres.length]} receiveShadow>
      <sphereGeometry args={[1, 12, 8]} /><meshStandardMaterial roughness={0.8} />
    </instancedMesh>}
    {capsules.map(({ position, quat: [w, x, y, z], size: [radius, length], color }, i) =>
      <group key={i} position={position} quaternion={new THREE.Quaternion(x, y, z, w)}>
        {/* three's capsule runs along y, MuJoCo's along z */}
        <mesh rotation={[Math.PI / 2, 0, 0]} castShadow receiveShadow>
          <capsuleGeometry args={[radius, length, 4, 12]} /><meshStandardMaterial color={color} roughness={0.7} />
        </mesh>
      </group>)}
  </group>
}

function TerrainSurface({ terrain }: { terrain: LiveTerrain | null }) {
  const geometry = useMemo(() => {
    if (!terrain?.heights || !terrain.rows || !terrain.cols || !terrain.size) return null
    const { rows, cols, size, heights } = terrain
    const g = new THREE.BufferGeometry()
    const positions = new Float32Array(rows * cols * 3)
    const indices: number[] = []
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const i = y * cols + x
      positions.set([(x / (cols - 1) - 0.5) * size[0], (y / (rows - 1) - 0.5) * size[1], heights[i]], i * 3)
      if (x < cols - 1 && y < rows - 1) indices.push(i, i + 1, i + cols + 1, i, i + cols + 1, i + cols)
    }
    g.setAttribute('position', new THREE.BufferAttribute(positions, 3))
    g.setIndex(indices)
    g.computeVertexNormals()
    return g
  }, [terrain])
  useEffect(() => () => geometry?.dispose(), [geometry])
  if (terrain?.shapes) return <TerrainShapes shapes={terrain.shapes} />
  if (geometry) return <mesh geometry={geometry} receiveShadow><meshStandardMaterial color="#a78b69" roughness={1} flatShading /></mesh>
  if (terrain?.blocks) return <group>
    {terrain.blocks.map(({ position, size, yaw }, i) => <mesh key={i} position={position} rotation={[0, 0, yaw]} castShadow receiveShadow>
      <boxGeometry args={size} /><meshStandardMaterial color="#e78b38" roughness={0.78} />
    </mesh>)}
  </group>
  if (terrain?.soft && terrain.infinite) return <group>
    <mesh position={[0, 0, -0.0008]} receiveShadow>
      <planeGeometry args={[400, 400]} /><meshStandardMaterial color="#497e75" roughness={1} />
    </mesh>
    <Grid rotation={[Math.PI / 2, 0, 0]} args={[10, 10]} infiniteGrid fadeDistance={9}
      cellSize={0.1} cellThickness={0.4} cellColor="#407169"
      sectionSize={0.5} sectionThickness={1.2} sectionColor="#244b46" side={THREE.DoubleSide} />
  </group>
  if (terrain?.soft) return <group>
    <mesh position={[0, 0, -0.015]} receiveShadow>
      <boxGeometry args={[6, 6, 0.03]} /><meshStandardMaterial color="#497e75" roughness={1} />
    </mesh>
    {Array.from({ length: 13 }, (_, i) => <group key={i}>
      <mesh position={[(i - 6) * 0.5, 0, 0.0001]}><planeGeometry args={[0.003, 6]} /><meshBasicMaterial color="#3b6e66" /></mesh>
      <mesh position={[0, (i - 6) * 0.5, 0.0001]}><planeGeometry args={[6, 0.003]} /><meshBasicMaterial color="#3b6e66" /></mesh>
    </group>)}
  </group>
  return null
}

function LiveScene({
  robot,
  frame,
  follow,
  terrain,
  ghostUntil,
}: {
  robot: Robot
  frame: MutableRefObject<LiveFrame | null>
  follow: boolean
  terrain: AnyTerrain | null
  ghostUntil: MutableRefObject<number>
}) {
  const m = robot.model
  const poses = useRef<Float64Array[]>([newPoses(m)])
  useFrame(() => {
    forwardKinematics(m, frame.current?.qpos ?? robot.defaultQpos, poses.current[0])
    for (const [name, pose] of Object.entries(frame.current?.body_poses ?? {})) {
      const body = m.bodies.find((b) => b.name === name)
      if (body && pose.length === POSE) poses.current[0].set(pose, body.id * POSE)
    }
  })
  const getTarget = useCallback((v: THREE.Vector3) => {
    const P = poses.current[0]
    v.set(P[POSE], P[POSE + 1], 0)
    return true
  }, [])
  return (
    <>
      <RobotModel robot={robot} poses={poses} />
      <LiveSpheres frame={frame} />
      <LiveItems frame={frame} ghostUntil={ghostUntil} />
      {terrain && !isLiveTerrain(terrain) && <Terrain terrain={terrain} />}
      <TerrainSurface terrain={isLiveTerrain(terrain) ? terrain : null} />
      <FollowCamera enabled={follow} getTarget={getTarget} />
    </>
  )
}

// ---------------------------------------------------------------------------------------------- live session
function useLive(run: string | null, file: string | null) {
  const ws = useRef<WebSocket | null>(null)
  const frame = useRef<LiveFrame | null>(null)
  const [connected, setConnected] = useState(false)
  const [terrain, setTerrain] = useState<AnyTerrain | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let sock: WebSocket | null = null
    let closed = false
    let retry: ReturnType<typeof setTimeout>
    const connect = () => {
      sock = ws.current = new WebSocket(robotWs('/live'))
      sock.onopen = () => setConnected(true)
      sock.onclose = () => {
        setConnected(false)
        if (!closed) retry = setTimeout(connect, 1500)
      }
      sock.onmessage = (ev) => {
        const msg = JSON.parse(ev.data)
        if (msg.type === 'error') {
          setError(msg.message)
          return
        }
        if ('terrain' in msg) setTerrain(msg.terrain ?? null) // sent with the first frame of each env
        frame.current = msg as LiveFrame
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(retry)
      sock?.close()
      ws.current = null
      frame.current = null
    }
  }, [])

  const send = useCallback((msg: object) => {
    if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify(msg))
  }, [])

  useEffect(() => {
    if (connected && run && file) {
      setError(null)
      send({ type: 'policy', run, file })
    }
  }, [connected, run, file, send])

  return useMemo(() => ({ frame, connected, error, setError, send, terrain }), [connected, error, send, terrain])
}

/** Keyboard (and legend clicks) -> command and actions. A key goes to the first of its controls that suits the policy
 * running (`enabled`), or nowhere; none while `suspended` (the settings dialog open). Returns the controls currently
 * held, for the legend. */
function useControls(
  info: RobotManifest,
  live: ReturnType<typeof useLive>,
  enabled: (c: Control) => boolean,
  suspended: boolean,
) {
  const controls = info.controls
  const held = useRef(new Set<number>())
  const [active, setActive] = useState<number[]>([])
  const suits = useRef(enabled)
  suits.current = enabled
  const byKey = useMemo(() => {
    const map = new Map<string, number[]>()
    controls.forEach((c, i) => c.keys.forEach((k) => map.set(k, [...(map.get(k) ?? []), i])))
    return map
  }, [controls])
  const forKey = useCallback(
    (key: string) => byKey.get(key)?.find((i) => suits.current(controls[i])),
    [byKey, controls],
  )

  const sendCommand = useCallback(() => {
    if (!info.command) return
    const cmd = info.command.labels.map(() => 0)
    for (const i of held.current) {
      const c = controls[i]
      if (c.axis != null) cmd[c.axis] += c.value
    }
    const skatingSpeed = info.equipment?.find((e) => e.id === 'rollerblades')?.forward_speed
    if (live.frame.current?.equipment?.rollerblades && skatingSpeed && cmd[0] > 0) cmd[0] = skatingSpeed
    live.send({ type: 'command', command: cmd })
  }, [info, controls, live])

  const press = useCallback(
    (i: number) => {
      const c = controls[i]
      if (c.send) {
        live.send(c.send)
        setActive((a) => [...a, i])
        setTimeout(() => setActive((a) => a.filter((x) => x !== i)), 180)
        return
      }
      if (held.current.has(i)) return
      held.current.add(i)
      setActive([...held.current])
      sendCommand()
    },
    [controls, live, sendCommand],
  )
  const release = useCallback(
    (i: number) => {
      if (!held.current.delete(i)) return
      setActive([...held.current])
      sendCommand()
    },
    [sendCommand],
  )
  const releaseAll = useCallback(() => {
    if (!held.current.size) return
    held.current.clear()
    setActive([])
    sendCommand()
  }, [sendCommand])

  useEffect(() => {
    if (live.connected) sendCommand() // a fresh session starts from a zero command
  }, [live.connected, sendCommand])
  useEffect(() => {
    if (suspended) releaseAll()
  }, [suspended, releaseAll])
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      const typing = e.target instanceof Element && e.target.closest('input, select, textarea')
      if (suspended || e.metaKey || e.ctrlKey || e.altKey || typing) return
      const key = e.key.toLowerCase()
      if (!byKey.has(key)) return
      e.preventDefault()
      const i = forKey(key)
      if (i != null && !e.repeat) press(i)
    }
    const up = (e: KeyboardEvent) => {
      for (const i of byKey.get(e.key.toLowerCase()) ?? []) release(i) // whichever it pressed
    }
    window.addEventListener('keydown', down)
    window.addEventListener('keyup', up)
    window.addEventListener('blur', releaseAll)
    return () => {
      window.removeEventListener('keydown', down)
      window.removeEventListener('keyup', up)
      window.removeEventListener('blur', releaseAll)
    }
  }, [byKey, forKey, press, release, releaseAll, suspended])

  return { active, press, release }
}

// ---------------------------------------------------------------------------------------------- UI
function ControlLegend({
  controls,
  active,
  press,
  release,
  enabled,
}: {
  controls: Control[]
  active: number[]
  press: (i: number) => void
  release: (i: number) => void
  enabled: (c: Control) => boolean
}) {
  // A control that doesn't suit the policy running is greyed, unless a control of its set (same group, same tasks) has
  // a key that another control also has: then the set is hidden, and only the keys that work now show.
  const sameSet = (a: Control, b: Control) => a.group === b.group && a.tasks.join() === b.tasks.join()
  const clashes = (a: Control) => controls.some((d) => !sameSet(a, d) && d.keys.some((k) => a.keys.includes(k)))
  const shadowed = (i: number) =>
    !enabled(controls[i]) && controls.some((d) => sameSet(controls[i], d) && clashes(d))
  const groups = useMemo(() => {
    const out: { name: string; items: number[] }[] = []
    controls.forEach((c, i) => {
      const g = out.find((x) => x.name === c.group)
      if (g) g.items.push(i)
      else out.push({ name: c.group, items: [i] })
    })
    return out
  }, [controls])
  const shown = groups.map((g) => ({ ...g, items: g.items.filter((i) => !shadowed(i)) })).filter((g) => g.items.length)
  return (
    <div className="controls-legend">
      {shown.map((g) => (
        <div key={g.name} className="controls-group">
          {g.name && <div className="controls-group-name">{g.name}</div>}
          <div className="controls-keys">
            {g.items.map((i) => {
              const c = controls[i]
              return (
                <button
                  key={i}
                  className={`control ${active.includes(i) ? 'active' : ''} ${enabled(c) ? '' : 'off'}`}
                  title={enabled(c) ? undefined : `For ${c.tasks.join(' / ')} policies`}
                  onPointerDown={(e) => {
                    if (!enabled(c)) return
                    e.currentTarget.setPointerCapture(e.pointerId)
                    press(i)
                  }}
                  onPointerUp={() => release(i)}
                  onPointerCancel={() => release(i)}
                >
                  {c.keys.slice(0, 2).map((k) => (
                    <kbd key={k}>{keyName(k)}</kbd>
                  ))}
                  <span>{c.label}</span>
                </button>
              )
            })}
          </div>
        </div>
      ))}
    </div>
  )
}

const ITEM_STATES: Record<LiveItem['mode'], Record<LiveItem['state'], string>> = {
  between_jaws: {
    waiting: 'The person puts it between the jaws once the claw is open (1: offer).',
    in_hand: "In the person's hand, between the open jaws. 2 tells the claw to grip.",
    held: 'Held by the claw: the person has let go. Walk with it, or I for a new one.',
    dropped: 'Dropped. I hands over a new one.',
  },
  in_front: {
    waiting: 'The person holds it out at the outlined spot about a second after the take command.',
    in_hand: 'Held out by the person: the crab reaches for it and shuts the claw.',
    held: 'Taken: the claw has it and the person has let go. Walk with it, or I for a new one.',
    dropped: 'Dropped. I hands over a new one.',
  },
}
const cm = (v: number) => `${(100 * v).toFixed(1)} cm`

/** The Item panel, for a task with an item (LiveFrame.item; robogym's [item]): where the hand-over is, I to hand it
 * over again, and for an item the person holds ahead of the crab (grasp-seek's take) where they hold it, in the
 * robot's frame where it stands: training's box is marked, and anywhere around it is allowed (outside, the policy
 * never saw it). A spot holds from the next hand-over on, in every skill's world. */
function ItemPanel({ item, live, ghostUntil }: {
  item: LiveItem
  live: ReturnType<typeof useLive>
  ghostUntil: MutableRefObject<number>
}) {
  // the sliders while they move, ahead of the frames; a slider let go hands the keys back to the controls (I)
  const [draft, setDraft] = useState<number[] | null>(null)
  useEffect(() => {
    if (draft && item.spot && draft.every((v, i) => Math.abs(v - item.spot![i]) < 1e-6)) setDraft(null)
  }, [draft, item.spot])
  const spot = draft ?? item.spot
  const box = item.box
  const move = (k: number, v: number) => {
    if (!spot) return
    const next = spot.map((x, i) => (i === k ? v : x))
    setDraft(next)
    ghostUntil.current = performance.now() + 3000
    live.send({ type: 'item_spot', spot: next })
  }
  const range = (k: number, unit: (v: number) => string) => box ? `${unit(box[k][0])} – ${unit(box[k][1])}` : ''
  const outside = !!spot && !!box && spot.some((v, i) => v < box[i][0] - 1e-9 || v > box[i][1] + 1e-9)
  return (
    <Section title="Item">
      <div className="small">{ITEM_STATES[item.mode][item.state]}</div>
      {spot && box && <div onPointerUp={() => (document.activeElement as HTMLElement | null)?.blur()}>
        <div className="muted small">Where the person holds it, from the crab as it stands (trained box in brackets):</div>
        <Slider label="Ahead" value={spot[0]} min={0.1} max={0.35} step={0.0025} onChange={(v) => move(0, v)} format={cm} />
        <div className="muted small">[{range(0, cm)}]</div>
        <Slider label="Right" value={spot[1]} min={-0.1} max={0.2} step={0.0025} onChange={(v) => move(1, v)} format={cm} />
        <div className="muted small">[{range(1, cm)}] · negative: to its left</div>
        <Slider label="Up" value={spot[2]} min={0.02} max={0.25} step={0.0025} onChange={(v) => move(2, v)} format={cm} />
        <div className="muted small">[{range(2, cm)}] · above the floor</div>
        <Slider label="Turn" value={spot[3]} min={-60} max={60} step={1} onChange={(v) => move(3, v)} format={(v) => `${v.toFixed(0)}°`} />
        <div className="muted small">[{range(3, (v) => `${v.toFixed(0)}°`)}] · positive: the blade's end toward the front</div>
        {outside && <div className="error small">Outside the trained box: the policy never saw the item there.</div>}
      </div>}
      <div className="button-row">
        {spot && box && <button onClick={() => {
          ghostUntil.current = performance.now() + 3000
          live.send({ type: 'item_spot', random: true })
        }}>Random spot in the box</button>}
        <button onClick={() => live.send({ type: 'new_item' })}>New item (I)</button>
      </div>
      {spot && <div className="muted small">A new spot holds from the next hand-over: press I.</div>}
    </Section>
  )
}

/** Skills mode: one compatible run per task (an explicitly reviewed default first, else the newest; '' = none), sent
 * to the live session. When the skills change, the picks of the tasks still among them stay and the new ones get their
 * default. */
function useSkillRuns(info: RobotManifest, runs: RunInfo[], live: ReturnType<typeof useLive>, enabled: boolean) {
  const tasks = useMemo(() => info.skill_tasks ?? [], [info])
  const [picks, setPicks] = useState<Record<string, string> | null>(null)
  useEffect(() => {
    if (!tasks.length || !runs.length) return
    if (picks && tasks.length === Object.keys(picks).length && tasks.every((t) => t in picks)) return
    setPicks(Object.fromEntries(tasks.map((t) => {
      if (picks && t in picks) return [t, picks[t]]
      const usable = runs.filter((r) => r.task === t && r.compatible)
      const reviewed = usable.find((r) => r.name === info.default_skill_runs?.[t])
      return [t, (reviewed ?? usable[0])?.name ?? '']
    })))
  }, [runs, tasks, picks, info.default_skill_runs])
  const { connected, send, setError } = live
  useEffect(() => {
    if (!enabled || !connected || !picks) return
    setError(null)
    send({ type: 'skills', runs: Object.fromEntries(Object.entries(picks).map(([t, r]) => [t, r || null])) })
  }, [connected, send, setError, picks, enabled])
  return { tasks, picks, setPicks }
}

function SkillStatus({ live, taskLabel }: { live: ReturnType<typeof useLive>; taskLabel: (id: string) => string }) {
  const [snap, setSnap] = useState<LiveFrame | null>(null)
  useEffect(() => {
    const id = setInterval(() => setSnap(live.frame.current), 250)
    return () => clearInterval(id)
  }, [live])
  if (!live.connected) return <div className="muted small">connecting…</div>
  if (!snap?.skill) return <div className="muted small">loading policies…</div>
  return (
    <div className="small">
      Now: <b>{snap.skill.replace('_', ' ')}</b>
      <span className="muted"> · {taskLabel(snap.task)} policy · {snap.time.toFixed(1)} s</span>
    </div>
  )
}

// ---------------------------------------------------------------------------------------------- tab
export function PolicyTab({ robot }: { robot: Robot }) {
  // the robot's manifest, fetched again when the live frames say its skills changed since (robot.toml edited while
  // the studio runs: a skill swapped for a newer policy, or one added)
  const [fresh, setFresh] = useState<RobotManifest | null>(null)
  const info = fresh ?? robot.info
  const taskLabel = (id: string) => info.tasks.find((t) => t.id === id)?.label ?? id
  const { runs } = useRuns(10000)
  const usable = useMemo(() => runs.filter((r) => r.checkpoints > 0), [runs])
  // a robot with skills runs one policy per skill together by default; Settings' Policy mode picks any single run
  const hasCombined = (info.skill_tasks ?? []).length > 0
  const hasSeparatePolicies = hasCombined && info.tasks.some((t) => !info.skill_tasks?.includes(t.id))
  const [individual, setIndividual] = useState(false)
  const [equipped, setEquipped] = useState(false)
  const [supportLeg, setSupportLeg] = useState<'both' | 'left' | 'right'>('both')
  const combined = hasCombined && !individual
  const [runName, setRunName] = useState<string | null>(null)
  const [loaded, setLoaded] = useState<{ run: string; ckpts: Checkpoint[] } | null>(null) // checkpoints of a run
  const [file, setFile] = useState<string | null>(null)
  const [skills, setSkills] = useState(false)
  const [follow, setFollow] = useState(true)
  const [paused, setPaused] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const settingsDialog = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    if (settingsOpen) settingsDialog.current?.showModal()
    else settingsDialog.current?.close()
  }, [settingsOpen])

  useEffect(() => {
    if (combined || runName || !usable.length) return
    setRunName((usable.find((r) => r.compatible) ?? usable[0]).name)
  }, [combined, usable, runName])
  useEffect(() => {
    if (!runName) return
    let alive = true
    api.checkpoints(runName).then((c) => {
      if (!alive) return
      setLoaded({ run: runName, ckpts: c })
      const ok = c.filter((x) => x.compatible)
      setFile((ok[ok.length - 1] ?? c[c.length - 1])?.file ?? null)
    })
    return () => {
      alive = false
    }
  }, [runName])
  // until the new run's checkpoints arrive, `file` still names one of the previous run's
  const ckpts = loaded?.run === runName ? loaded.ckpts : []
  const ckpt = ckpts.find((c) => c.file === file) ?? null

  const live = useLive(combined || equipped ? null : runName, !combined && !equipped && ckpt?.compatible ? file : null)
  useEffect(() => {
    let fetching = false
    const id = setInterval(() => {
      const sig = live.frame.current?.skills_sig
      if (fetching || sig == null || sig === info.skills_sig) return
      fetching = true
      api.robot().then(
        (m) => {
          fetching = false
          setFresh(m)
        },
        () => (fetching = false),
      )
    }, 1000)
    return () => clearInterval(id)
  }, [live, info.skills_sig])
  const [terrainPick, setTerrainPick] = useState("flat")
  useEffect(() => { if (isLiveTerrain(live.terrain)) setTerrainPick(live.terrain.kind) }, [live.terrain])
  const skillRuns = useSkillRuns(info, usable, live, combined)
  const [task, setTask] = useState<string | null>(null)
  const [loadedTasks, setLoadedTasks] = useState('') // skills mode: the tasks with a policy running, comma-joined
  const [status, setStatus] = useState('')
  // the task's item (its hand-over, spot and box; the ghost's pose moves with the robot and stays out of it)
  const [itemKey, setItemKey] = useState('')
  const item = useMemo<LiveItem | null>(() => (itemKey ? JSON.parse(itemKey) : null), [itemKey])
  const ghostUntil = useRef(0)
  const [simulationTiming, setSimulationTiming] = useState('')
  useEffect(() => {
    const id = setInterval(() => {
      const it = live.frame.current?.item
      setItemKey(it ? JSON.stringify({ mode: it.mode, state: it.state, spot: it.spot, box: it.box }) : '')
      setTask(live.frame.current?.task ?? null)
      setLoadedTasks(Object.keys(live.frame.current?.skill_runs ?? {}).join(','))
      setStatus(live.frame.current?.status ?? '')
      const timing = live.frame.current?.simulation_timing
      const mode = timing?.body_controller ? 'Hardware filters' : 'Fitted delay only'
      setSimulationTiming(timing ? `${mode} · ${timing.rate_hz} Hz · ${timing.command_delay_ms} ms command delay${timing.current_limited ? ' · Current limited' : ''}` : '')
      setEquipped(live.frame.current?.equipment?.rollerblades ?? false)
      setSupportLeg(live.frame.current?.support_leg ?? 'both')
    }, 300)
    return () => clearInterval(id)
  }, [live])
  const enabled = (c: Control) =>
    !c.tasks.length ||
    (equipped
      ? c.tasks.includes('rollerblade') && (supportLeg === 'both' || c.axis !== 2)
      : combined
      ? c.current
        ? task != null && c.tasks.includes(task)
        : c.tasks.some((t) => loadedTasks.split(',').includes(t))
      : skills || (task != null && c.tasks.includes(task)))
  const { active, press, release } = useControls(info, live, enabled, settingsOpen)
  const allowedTerrains = info.task_terrains?.[task ?? ""]
  const terrainChoices = info.terrains?.filter((t) => !allowedTerrains || allowedTerrains.includes(t.id)) ?? []
  // a picked select keeps the focus, and with it the keys: hand them back to the controls
  const blur = (e: React.ChangeEvent<HTMLSelectElement>) => e.currentTarget.blur()
  const skateEquipment = info.equipment?.find((e) => e.id === 'rollerblades')
  const skateForwardSpeed = skateEquipment?.forward_speed ?? .18
  const skateTurnSpeed = skateEquipment?.turn_speed ?? skateForwardSpeed

  return (
    <div className="tab-layout no-right policy-layout">
      <aside className="panel left">
        <div className="policy-settings-trigger">
          <button type="button" aria-haspopup="dialog" onClick={() => setSettingsOpen(true)}>
            <span aria-hidden="true">⚙</span> Settings
          </button>
        </div>
        {skateEquipment && <Section title="Equipment">
          <Toggle label="Equip rollerblades" checked={equipped} onChange={(value) => {
            if (document.activeElement instanceof HTMLElement) document.activeElement.blur()
            live.setError(null)
            live.send({ type: 'equipment', id: 'rollerblades', equipped: value })
          }} />
          {equipped && <>
            <label className="field">Skating stance
              <select aria-label="Skating stance" value={supportLeg} onChange={(e) => {
                live.send({ type: 'skate_support', leg: e.target.value })
                blur(e)
              }}>
                <option value="both">Both legs</option>
                <option value="left">Left leg · right arc</option>
                <option value="right">Right leg · left arc</option>
              </select>
            </label>
            <div className="muted small">Forward target: {(supportLeg === 'both' ? skateForwardSpeed : .14).toFixed(2)} m/s{supportLeg === 'both' && skateTurnSpeed < skateForwardSpeed ? `; turns ${skateTurnSpeed.toFixed(2)} m/s` : ''}.</div>
            <div className="muted small">{supportLeg === 'both' ? 'Hold W to skate, with Q / E to turn left / right.' : 'Hold W for a tight one-leg arc in the selected direction.'} Starts with a brief forward glide. Switching from fast skating to one leg first brakes on both skates. Release W to lower both skates and stop. Flat floor only.</div>
          </>}
          <div className="muted small">Changing equipment resets the pose.</div>
          {live.error && <div className="error small">{live.error}</div>}
        </Section>}
        {!!info.terrains?.length && <Section title="Environment">
          {simulationTiming && <div className="muted small">{simulationTiming}</div>}
          <label className="field">Terrain
            <select value={terrainPick} disabled={terrainChoices.length < 2} onChange={(e) => {
              setTerrainPick(e.target.value)
              live.setError(null)
              live.send({ type: 'terrain', terrain: e.target.value })
              blur(e)
            }}>
              {terrainChoices.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
            </select>
          </label>
          <div className="muted small">{allowedTerrains ? `Terrain for this policy: ${terrainChoices.map((t) => t.label).join(" / ")}.` : info.terrain_note ?? "The same walk policy runs on every surface. Changing terrain resets the robot. Rough ground has bumps up to 8 mm; the soft mat yields underfoot."}</div>
        </Section>}
        <Section title="Controls">
          <ControlLegend controls={info.controls} active={active} press={press} release={release} enabled={enabled} />
          {status ? (
            <div className="muted small">{status}</div>
          ) : (
            info.command?.note && <div className="muted small">{info.command.note}</div>
          )}
        </Section>
        {item && <ItemPanel item={item} live={live} ghostUntil={ghostUntil} />}
        <Section title="View">
          <Toggle label="Follow robot" checked={follow} onChange={setFollow} />
          <div className="button-row">
            <button
              onClick={() => {
                live.send({ type: 'pause', paused: !paused })
                setPaused(!paused)
              }}
            >
              {paused ? 'Resume' : 'Pause'}
            </button>
          </div>
        </Section>
      </aside>

      <dialog
        ref={settingsDialog}
        className="policy-settings-dialog"
        aria-labelledby="policy-settings-title"
        onClose={() => setSettingsOpen(false)}
        onClick={(e) => {
          if (e.target !== e.currentTarget) return
          const rect = e.currentTarget.getBoundingClientRect()
          if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom) {
            setSettingsOpen(false)
          }
        }}
      >
        <header className="policy-settings-header">
          <h2 id="policy-settings-title">Policy settings</h2>
          <button type="button" onClick={() => setSettingsOpen(false)}>Close</button>
        </header>
        {equipped ? <Section title="Rollerblades"><div className="small">The skating policy loads automatically. Unequip rollerblades to change the barefoot policies.</div></Section> : <>
        {hasSeparatePolicies && (
          <label className="field">
            Policy mode
            <select value={individual ? 'individual' : 'combined'} onChange={(e) => {
              const next = e.target.value === 'individual'
              if (next) {
                live.send({ type: 'skills', enabled: false })
                live.setError(null)
              }
              setIndividual(next)
              blur(e)
            }}>
              <option value="combined">Combined skills</option>
              <option value="individual">Individual policy</option>
            </select>
          </label>
        )}
        {combined ? (
          <Section title="Policies">
            {skillRuns.tasks.map((t) => (
              <label key={t} className="field">
                {taskLabel(t)}
                <select
                  value={skillRuns.picks?.[t] ?? ''}
                  onChange={(e) => {
                    skillRuns.setPicks((p) => ({ ...p, [t]: e.target.value }))
                    blur(e)
                  }}
                >
                  <option value="">none</option>
                  {usable
                    .filter((r) => r.task === t)
                    .map((r) => (
                      <option key={r.name} value={r.name} disabled={!r.compatible}>
                        {r.name}
                        {r.compatible ? '' : ' (old env)'}
                      </option>
                    ))}
                </select>
              </label>
            ))}
            <SkillStatus live={live} taskLabel={taskLabel} />
            {live.error && <div className="error small">{live.error}</div>}
          </Section>
        ) : (
          <Section title="Policy">
            <label className="field">
              Run
              <select
                value={runName ?? ''}
                onChange={(e) => {
                  setRunName(e.target.value)
                  blur(e)
                }}
                disabled={skills}
              >
                {usable.map((r) => (
                  <option key={r.name} value={r.name}>
                    {r.name}
                    {r.compatible ? '' : ' (old env)'} · {taskLabel(r.task)}
                  </option>
                ))}
              </select>
            </label>
            <label className="field">
              Checkpoint
              <select
                value={file ?? ''}
                onChange={(e) => {
                  setFile(e.target.value)
                  blur(e)
                }}
                disabled={skills}
              >
                {ckpts.map((c) => (
                  <option key={c.file} value={c.file} disabled={!c.compatible}>
                    {c.label}
                    {c.compatible ? '' : ` (obs ${c.obs_dim})`}
                  </option>
                ))}
              </select>
            </label>
            {ckpt && !ckpt.compatible && (
              <div className="error small">
                Trained on an older env ({ckpt.obs_dim} observations). Retrain or pick another run.
              </div>
            )}
            {info.skills_label && (
              <Toggle
                label={info.skills_label}
                checked={skills}
                onChange={(v) => {
                  setSkills(v)
                  live.setError(null)
                  live.send({ type: 'skills', enabled: v })
                  if (!v && runName && ckpt?.compatible) live.send({ type: 'policy', run: runName, file })
                }}
              />
            )}
            <div className="muted small">
              {live.connected
                ? skills
                  ? 'skills mode'
                  : `${live.frame.current?.policy ?? 'no policy (zero action)'} · ${task ? taskLabel(task) : ''}`
                : 'connecting…'}
            </div>
            {live.error && <div className="error small">{live.error}</div>}
          </Section>
        )}
        </>}
      </dialog>

      <div className="viewport">
        <Stage camera={[0.9, -1.2, 0.7]} target={[0, 0, 0.1]} floor={!isLiveTerrain(live.terrain) || live.terrain.kind === "flat" || !!live.terrain.blocks || !!live.terrain.shapes}>
          <LiveScene robot={robot} frame={live.frame} follow={follow} terrain={live.terrain} ghostUntil={ghostUntil} />
        </Stage>
      </div>
    </div>
  )
}
