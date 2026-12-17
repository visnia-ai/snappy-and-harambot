// Tab 1: the assembly. Body tree, picking, joint sliders, keyframes, exploded view, collision shapes.
// Clicking a part that holds other parts (a shell) opens it up: the parts inside it opaque, the shell and the rest of
// the robot as ghosts, the camera on the parts inside. Clicking a shell inside goes one level deeper; Esc or Back goes one level up.
// Parts can also be hidden altogether (H hides the selected part) to see the internals.
// Right-clicking a part shows it on its own, every other part hidden, the camera on it; right-click it again, Esc or Back
// brings the rest back. Right-clicking a body (or a group) in the tree hides every body outside its subtree; right-click
// it again to show them all.

import { useFrame } from '@react-three/fiber'
import { useEffect, useMemo, useRef, useState, type MutableRefObject } from 'react'
import * as THREE from 'three'
import { BodyTree } from '../components/BodyTree'
import { Section, Slider, deg } from '../components/ui'
import { forwardKinematics, newPoses, POSE } from '../kinematics'
import type { Robot } from '../robot'
import { PartsView, partBox, partsInside, type Isolation } from '../three/PartsView'
import { RobotView } from '../three/RobotView'
import { SectionControls, useSection } from '../three/section'
import { CameraFocus, Stage } from '../three/Stage'
import { JNT_HINGE, JNT_SLIDE, type JointInfo } from '../types'

/** A part opens on its own when it holds at least this many parts that are not fasteners, horns, cables or graphics. */
const MIN_CONTENTS = 2
const NOT_CONTENTS = new Set(['screw', 'insert', 'nut', 'horn', 'cable', 'graphic'])

type Level = Isolation & { box: THREE.Box3 }

/** Joint axis arrows and the centre of mass of the selected body, drawn on top of the robot. */
function Markers({
  robot,
  poses,
  explode,
  selected,
  allAxes,
  showCom,
}: {
  robot: Robot
  poses: MutableRefObject<Float64Array[]>
  explode: number
  selected: number | null
  allAxes: boolean
  showCom: boolean
}) {
  const m = robot.model
  const joints = useMemo(() => m.joints.filter((j) => j.type === JNT_HINGE || j.type === JNT_SLIDE), [m])
  const objs = useMemo(() => {
    const arrows = joints.map(() => {
      const a = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 0.05, 0xffc857, 0.012, 0.008)
      ;(a.line.material as THREE.LineBasicMaterial).depthTest = false
      ;(a.cone.material as THREE.MeshBasicMaterial).depthTest = false
      a.renderOrder = 10
      return a
    })
    const com = new THREE.Mesh(
      new THREE.SphereGeometry(0.004, 16, 12),
      new THREE.MeshBasicMaterial({ color: '#ff4fa3', depthTest: false }),
    )
    com.renderOrder = 11
    const group = new THREE.Group()
    group.add(...arrows, com)
    return { arrows, com, group }
  }, [joints])

  const q = useMemo(() => new THREE.Quaternion(), [])
  const v = useMemo(() => new THREE.Vector3(), [])
  const base = useMemo(() => new THREE.Vector3(), [])

  useFrame(() => {
    const P = poses.current[0]
    if (!P) return
    const bodyOrigin = (b: number, out: THREE.Vector3) => {
      const o = b * POSE
      out.set(P[o], P[o + 1], P[o + 2])
      if (explode && b > 1) out.add(v.set(P[o] - P[POSE], P[o + 1] - P[POSE + 1], P[o + 2] - P[POSE + 2]).multiplyScalar(explode))
      q.set(P[o + 4], P[o + 5], P[o + 6], P[o + 3])
      return out
    }
    joints.forEach((j, k) => {
      const arrow = objs.arrows[k]
      arrow.visible = allAxes || j.body === selected
      if (!arrow.visible) return
      bodyOrigin(j.body, base)
      arrow.position.copy(base).add(v.set(j.pos[0], j.pos[1], j.pos[2]).applyQuaternion(q))
      arrow.setDirection(v.set(j.axis[0], j.axis[1], j.axis[2]).applyQuaternion(q))
    })
    objs.com.visible = showCom && selected != null && selected > 0
    if (objs.com.visible) {
      const b = m.bodies[selected!]
      bodyOrigin(b.id, base)
      objs.com.position.copy(base).add(v.set(b.ipos[0], b.ipos[1], b.ipos[2]).applyQuaternion(q))
    }
  })
  return <primitive object={objs.group} />
}

export function AssemblyTab({ robot }: { robot: Robot }) {
  const m = robot.model
  const [qpos, setQpos] = useState<number[]>(() => Array.from(robot.defaultQpos))
  const [selected, setSelected] = useState<number | null>(null)
  const [hover, setHover] = useState<number | null>(null)
  const [hoverPart, setHoverPart] = useState<number | null>(null)
  const [selectedPart, setSelectedPart] = useState<number | null>(null)
  const [levels, setLevels] = useState<Level[]>([])
  const level = levels.length ? levels[levels.length - 1] : null
  const [solo, setSolo] = useState<{ part: number; box: THREE.Box3 } | null>(null)
  const [hidden, setHidden] = useState<Set<number>>(() => new Set())
  const [hiddenParts, setHiddenParts] = useState<Set<number>>(() => new Set())
  const [explode, setExplode] = useState(0)
  const [opacity, setOpacity] = useState(1)

  const poses = useRef<Float64Array[]>([newPoses(m)])
  useMemo(() => forwardKinematics(m, qpos, poses.current[0]), [m, qpos])
  const section = useSection(robot, poses)

  const groups = useMemo(() => {
    const by: Record<string, JointInfo[]> = {}
    for (const j of m.joints) if (j.type === JNT_HINGE || j.type === JNT_SLIDE) (by[j.group] ??= []).push(j)
    return [...robot.info.joint_groups, 'other'].filter((g) => by[g]).map((g) => [g, by[g]] as const)
  }, [m, robot])

  const setJoint = (j: JointInfo, value: number) =>
    setQpos((q) => {
      const n = q.slice()
      n[j.qposadr] = value
      return n
    })

  const setKey = (name: string) => {
    const k = m.keyframes.find((k) => k.name === name)
    if (k) setQpos(k.qpos.slice())
  }
  const zeroPose = () =>
    setQpos(() => {
      const n = m.qpos0.slice()
      for (let i = 0; i < 7; i++) n[i] = robot.defaultQpos[i]
      return n
    })

  const toggleHidden = (b: number) =>
    setHidden((h) => {
      const n = new Set(h)
      if (n.has(b)) n.delete(b)
      else n.add(b)
      return n
    })

  const soloBodies = (ids: number[]) => {
    const keep = new Set(ids)
    for (const b of m.bodies) if (b.id > 0 && keep.has(b.parent)) keep.add(b.id) // bodies come after their parents
    const others = m.bodies.flatMap((b) => (b.id > 0 && !keep.has(b.id) ? [b.id] : []))
    const already = others.length === hidden.size && others.every((b) => hidden.has(b))
    setHidden(already ? new Set() : new Set(others))
    setSolo(null)
    select(ids.length === 1 ? ids[0] : null)
  }

  const parts = robot.parts
  const toggleHiddenPart = (i: number) => {
    setHiddenParts((h) => {
      const n = new Set(h)
      if (n.has(i)) n.delete(i)
      else n.add(i)
      return n
    })
    if (i === selectedPart) setSelectedPart(null)
  }
  // Parts listed under the selected body: the ones that do not ride on another part (fasteners, horns follow their host).
  const bodyParts = useMemo(
    () => (parts && selected != null ? parts.info.flatMap((p, i) => (p.body === selected && p.host < 0 ? [i] : [])) : []),
    [parts, selected],
  )
  const select = (b: number | null) => {
    setSelected(b)
    setSelectedPart(null)
  }
  const pickPart = (i: number | null) => {
    if (i != null && i !== level?.shell && !solo) {
      const P = poses.current[0]
      const inside = partsInside(robot, P, i)
      if (inside.filter((j) => !NOT_CONTENTS.has(parts!.info[j].kind)).length >= MIN_CONTENTS) {
        const box = new THREE.Box3()
        for (const j of inside) box.union(partBox(robot, P, j))
        setLevels((l) => [...l, { shell: i, inside: new Set(inside), box }])
      }
    }
    setSelected(i == null ? null : parts!.info[i].body)
    setSelectedPart(i)
  }
  const soloPart = (i: number, box: THREE.Box3) => {
    if (solo?.part === i) return setSolo(null)
    setSolo({ part: i, box })
    setSelected(parts!.info[i].body)
    setSelectedPart(i)
  }
  const closeLevel = () => {
    setLevels((l) => l.slice(0, -1))
    setSelected(null)
    setSelectedPart(null)
  }
  useEffect(() => {
    if (selectedPart == null) return
    const onKey = (e: KeyboardEvent) => {
      if ((e.key === 'h' || e.key === 'H') && !(e.target instanceof HTMLInputElement)) toggleHiddenPart(selectedPart)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [selectedPart])
  useEffect(() => {
    if (!levels.length && !solo) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !(e.target instanceof HTMLInputElement)) solo ? setSolo(null) : closeLevel()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [levels.length, solo])
  const selPart = parts && selectedPart != null ? parts.info[selectedPart] : null
  const sel = selected != null ? m.bodies[selected] : null
  const selJoints = sel ? m.joints.filter((j) => j.body === sel.id && j.type !== 0) : []

  return (
    <div className="tab-layout">
      <aside className="panel left">
        <Section title="Bodies" right={<span className="muted">{(m.total_mass * 1000).toFixed(0)} g total</span>}>
          <BodyTree robot={robot} selected={selected} hover={hover} hidden={hidden} onSelect={select} onHover={setHover} onToggleHidden={toggleHidden} onSolo={soloBodies} />
          {hidden.size > 0 && (
            <button className="link" onClick={() => setHidden(new Set())}>
              Show all
            </button>
          )}
        </Section>

        {sel && (
          <Section title={sel.name} right={<button className="link" onClick={() => select(null)}>✕</button>}>
            <dl className="props">
              {selPart && (
                <>
                  <dt>Part</dt>
                  <dd>
                    {selPart.name} <span className="muted">({selPart.kind})</span>
                  </dd>
                  <dt />
                  <dd>
                    <button className="link" title="H" onClick={() => toggleHiddenPart(selectedPart!)}>
                      Hide part
                    </button>
                  </dd>
                  {selPart.host >= 0 && (
                    <>
                      <dt>{selPart.kind === 'horn' ? 'On servo' : selPart.kind === 'printed' && parts!.info[selPart.host].kind === 'printed' ? 'Printed with' : 'Seats on'}</dt>
                      <dd>{parts!.info[selPart.host].name}</dd>
                    </>
                  )}
                </>
              )}
              {sel.cad?.group && (
                <>
                  <dt>CAD group</dt>
                  <dd>{sel.cad.group}</dd>
                </>
              )}
              <dt>Mass</dt>
              <dd>{(sel.mass * 1000).toFixed(1)} g</dd>
              <dt>Centre of mass</dt>
              <dd>{sel.ipos.map((v) => (v * 1000).toFixed(1)).join(', ')} mm</dd>
              <dt>Inertia (principal)</dt>
              <dd>{sel.inertia.map((v) => (v * 1e6).toFixed(1)).join(', ')} kg·mm²</dd>
              <dt>Parent</dt>
              <dd>{m.bodies[sel.parent].name}</dd>
              <dt>Triangles</dt>
              <dd>{robot.bodyTriangles[sel.id].toLocaleString()}</dd>
            </dl>
            {bodyParts.length > 1 && (
              <details className="joint-group">
                <summary>
                  Parts <span className="muted">{bodyParts.length}</span>
                </summary>
                <ul className="tree">
                  {bodyParts.map((i) => (
                    <li
                      key={i}
                      className={`${i === selectedPart ? 'selected' : ''} ${i === hoverPart ? 'hover' : ''}`}
                      onMouseEnter={() => setHoverPart(i)}
                      onMouseLeave={() => setHoverPart(null)}
                    >
                      <button
                        className={`eye ${hiddenParts.has(i) ? 'off' : ''}`}
                        aria-label={`${hiddenParts.has(i) ? 'Show' : 'Hide'} ${parts!.info[i].name}`}
                        title={hiddenParts.has(i) ? 'Show' : 'Hide'}
                        onClick={() => toggleHiddenPart(i)}
                      >
                        {hiddenParts.has(i) ? '○' : '●'}
                      </button>
                      <span className="tree-name">{parts!.info[i].name}</span>
                      <span className="muted">{parts!.info[i].kind}</span>
                    </li>
                  ))}
                </ul>
              </details>
            )}
            {selJoints.map((j) => (
              <div key={j.id} className="joint-card">
                <div className="joint-title">
                  {j.name} <span className="muted">{j.type === 0 ? 'free' : j.type === JNT_HINGE ? 'hinge' : 'slide'}</span>
                </div>
                {j.type === JNT_HINGE && (
                  <>
                    <div className="muted">
                      axis ({j.axis.map((v) => +v.toFixed(3)).join(', ')}) · range {deg(j.range[0])} … {deg(j.range[1])}
                    </div>
                    <Slider
                      label="angle"
                      value={qpos[j.qposadr]}
                      min={j.limited ? j.range[0] : -Math.PI}
                      max={j.limited ? j.range[1] : Math.PI}
                      step={0.005}
                      onChange={(v) => setJoint(j, v)}
                      format={deg}
                    />
                    {j.actuator && <div className="muted">actuator: {j.actuator}</div>}
                  </>
                )}
              </div>
            ))}
          </Section>
        )}
      </aside>

      <div className="viewport">
        <Stage gizmo onPointerMissed={() => select(null)}>
          {parts && (
            <PartsView
              robot={robot}
              poses={poses}
              explode={explode}
              hiddenBodies={hidden}
              hiddenParts={hiddenParts}
              selectedBody={selected}
              hoverBody={hover}
              hoverPart={hoverPart}
              selectedPart={selectedPart}
              isolate={level}
              solo={solo?.part ?? null}
              opacity={opacity}
              xray={false}
              clipping={section.planes}
              onPick={pickPart}
              onHover={setHoverPart}
              onSolo={soloPart}
            />
          )}
          <RobotView
            robot={robot}
            count={1}
            poses={poses}
            showVisual={!parts}
            showCollision={false}
            hiddenBodies={hidden}
            selectedBody={selected}
            hoverBody={hover}
            explode={explode}
            opacity={opacity}
            clipping={section.planes}
            pickable={!parts}
            onPick={select}
            onHover={setHover}
          />
          <Markers robot={robot} poses={poses} explode={explode} selected={selected} allAxes={false} showCom={true} />
          <CameraFocus box={solo?.box ?? level?.box ?? null} />
        </Stage>
        {solo && parts ? (
          <div className="isolation-bar">
            <button onClick={() => setSolo(null)} title="Esc or right-click">
              ← {level ? parts.info[level.shell].name : 'Whole robot'}
            </button>
            <span>
              {parts.info[solo.part].name} <span className="muted">· on its own</span>
            </span>
          </div>
        ) : level && parts && (
          <div className="isolation-bar">
            <button onClick={closeLevel} title="Esc">
              ← {levels.length > 1 ? parts.info[levels[levels.length - 2].shell].name : 'Whole robot'}
            </button>
            <span>
              {parts.info[level.shell].name} <span className="muted">· {level.inside.size} parts inside</span>
            </span>
          </div>
        )}
        <div className="overlay top-left">
          {m.nbody - 1} bodies · {m.joints.length - 1} joints · {(robot.triangles / 1000).toFixed(0)}k triangles
          {parts && <> · {parts.info.length} parts</>}
          {hoverPart != null && parts ? (
            <span className="pill">
              {parts.info[hoverPart].name} <span className="muted">· {m.bodies[parts.info[hoverPart].body].name}</span>
            </span>
          ) : (
            hover != null && <span className="pill">{m.bodies[hover].name}</span>
          )}
        </div>
      </div>

      <aside className="panel right">
        <section className="section">
          {hiddenParts.size > 0 && (
            <div className="muted">
              {hiddenParts.size} part{hiddenParts.size > 1 ? 's' : ''} hidden ·{' '}
              <button className="link" onClick={() => setHiddenParts(new Set())}>
                Show all
              </button>
            </div>
          )}
          <Slider label="Explode" value={explode} min={0} max={1.5} step={0.01} onChange={setExplode} />
          <Slider label="Opacity" value={opacity} min={0.15} max={1} step={0.01} onChange={setOpacity} />
        </section>

        <Section title="Section">
          <SectionControls s={section} />
        </Section>

        <Section title="Pose">
          <div className="button-row">
            {m.keyframes.map((k) => (
              <button key={k.name} onClick={() => setKey(k.name)}>
                {k.name}
              </button>
            ))}
            <button onClick={zeroPose}>zero</button>
          </div>
          {groups.map(([g, joints]) => (
            <details key={g} className="joint-group" open={g === groups[0][0]}>
              <summary>{g}</summary>
              {joints.map((j) => (
                <Slider
                  key={j.id}
                  label={
                    <span onClick={() => select(j.body)}>
                      {j.name.replace(/_/g, ' ')}
                    </span>
                  }
                  value={qpos[j.qposadr]}
                  min={j.limited ? j.range[0] : -Math.PI}
                  max={j.limited ? j.range[1] : Math.PI}
                  step={0.005}
                  onChange={(v) => setJoint(j, v)}
                  format={deg}
                />
              ))}
            </details>
          ))}
        </Section>
      </aside>
    </div>
  )
}
