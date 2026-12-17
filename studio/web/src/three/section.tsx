// Section planes: a clipping plane across x, y or z at an offset (with a flip), applied to the robot's materials.
// Where the plane cuts a part, its inside faces show in a flat section colour (back faces, drawn because a clipped
// material turns double-sided), so a cut reads like a CAD section.

import { useMemo, useState } from 'react'
import * as THREE from 'three'
import { POSE } from '../kinematics'
import type { Robot } from '../robot'
import { Segmented, Slider, Toggle } from '../components/ui'

export type SectionAxis = 'off' | 'x' | 'y' | 'z'

export interface Section {
  axis: SectionAxis
  /** Where the plane cuts, m along the axis (world frame). */
  offset: number
  /** Keep the other side. */
  flip: boolean
}

const AXIS_INDEX = { x: 0, y: 1, z: 2 } as const

/** The clipping planes of a section (none when off): keeps n·p <= offset, or >= with flip. */
export function sectionPlanes(s: Section): THREE.Plane[] | null {
  if (s.axis === 'off') return null
  const n = new THREE.Vector3()
  n.setComponent(AXIS_INDEX[s.axis], 1)
  return s.flip ? [new THREE.Plane(n, -s.offset)] : [new THREE.Plane(n.negate(), s.offset)]
}

const SECTION_COLOUR = '0.80, 0.27, 0.78' // magenta: unlike any printed or bought part
const PATCHED = Symbol('section')

/** Clip a material with `planes` (or stop clipping it), drawing cut faces in the section colour. */
export function applyClipping(material: THREE.Material, planes: THREE.Plane[] | null) {
  const m = material as THREE.Material & { [PATCHED]?: boolean }
  if (!m[PATCHED]) {
    m[PATCHED] = true
    const before = m.onBeforeCompile
    m.onBeforeCompile = (shader, renderer) => {
      before?.call(m, shader, renderer)
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <dithering_fragment>',
        `#include <dithering_fragment>
#if NUM_CLIPPING_PLANES > 0
  if (!gl_FrontFacing) gl_FragColor = vec4(${SECTION_COLOUR}, 1.0);
#endif`,
      )
    }
    m.customProgramCacheKey = () => 'section'
  }
  const had = !!m.clippingPlanes?.length
  m.clippingPlanes = planes
  m.side = planes ? THREE.DoubleSide : THREE.FrontSide
  if (had !== !!planes) m.needsUpdate = true
}

const corner = new THREE.Vector3()
const q = new THREE.Quaternion()
const p = new THREE.Vector3()

/** World bounds of the robot at body poses P (forwardKinematics output): its CAD parts, else its geoms. */
export function robotBounds(robot: Robot, P: Float64Array): THREE.Box3 {
  const box = new THREE.Box3()
  const add = (b: THREE.Box3 | null, body: number, local?: THREE.Matrix4) => {
    if (!b) return
    const o = body * POSE
    p.set(P[o], P[o + 1], P[o + 2])
    q.set(P[o + 4], P[o + 5], P[o + 6], P[o + 3])
    for (let i = 0; i < 8; i++) {
      corner.set(i & 1 ? b.max.x : b.min.x, i & 2 ? b.max.y : b.min.y, i & 4 ? b.max.z : b.min.z)
      if (local) corner.applyMatrix4(local)
      box.expandByPoint(corner.applyQuaternion(q).add(p))
    }
  }
  if (robot.parts) robot.parts.info.forEach((part, i) => add(robot.parts!.geometries[i].boundingBox, part.body))
  else robot.model.geoms.forEach((g, k) => robot.geometries[k] && !g.collision && add(robot.geometries[k]!.boundingBox, g.body, robot.geomLocal[k]))
  if (box.isEmpty()) box.set(new THREE.Vector3(-0.2, -0.2, 0), new THREE.Vector3(0.2, 0.2, 0.3))
  return box
}

/** Section state with the robot's extent along the chosen axis (for the slider). */
export function useSection(robot: Robot | null, poses: React.MutableRefObject<Float64Array[]>) {
  const [section, setSection] = useState<Section>({ axis: 'off', offset: 0, flip: false })
  const bounds = useMemo(
    () => (robot && poses.current[0] ? robotBounds(robot, poses.current[0]) : null),
    // the extent at the pose the section was turned on in
    [robot, section.axis], // eslint-disable-line react-hooks/exhaustive-deps
  )
  const planes = useMemo(() => sectionPlanes(section), [section])
  const range = useMemo(() => {
    if (!bounds || section.axis === 'off') return [-0.1, 0.1]
    const k = AXIS_INDEX[section.axis]
    const lo = bounds.min.getComponent(k), hi = bounds.max.getComponent(k)
    const pad = (hi - lo) * 0.02 + 0.001
    return [lo - pad, hi + pad]
  }, [bounds, section.axis])
  const setAxis = (axis: SectionAxis) =>
    setSection((s) => {
      if (axis === 'off' || !robot || !poses.current[0]) return { ...s, axis }
      const b = robotBounds(robot, poses.current[0])
      const k = AXIS_INDEX[axis]
      return { ...s, axis, offset: (b.min.getComponent(k) + b.max.getComponent(k)) / 2 }
    })
  return { section, setSection, setAxis, planes, range }
}

/** The section's controls: axis, cut position (mm) and flip. */
export function SectionControls({ s, compact = false }: { s: ReturnType<typeof useSection>; compact?: boolean }) {
  const { section, setSection, setAxis, range } = s
  return (
    <div className={compact ? 'section-controls compact' : 'section-controls'}>
      <Segmented
        value={section.axis}
        onChange={setAxis}
        options={[
          { value: 'off', label: 'No cut' },
          { value: 'x', label: 'X' },
          { value: 'y', label: 'Y' },
          { value: 'z', label: 'Z' },
        ]}
      />
      {section.axis !== 'off' && (
        <>
          <Slider
            label={`cut at ${section.axis}`}
            value={section.offset}
            min={range[0]}
            max={range[1]}
            step={(range[1] - range[0]) / 400}
            onChange={(v) => setSection((x) => ({ ...x, offset: v }))}
            format={(v) => `${(v * 1000).toFixed(1)} mm`}
          />
          <Toggle label="Flip (keep the other side)" checked={section.flip} onChange={(v) => setSection((x) => ({ ...x, flip: v }))} />
        </>
      )}
    </div>
  )
}
