// Draws `count` copies of the robot. Each geom is one InstancedMesh, so 16 robots cost the same number of
// draw calls as one. Poses are read from refs every frame (no React re-render per frame).

import { useFrame, type ThreeEvent } from '@react-three/fiber'
import { useEffect, useMemo, type MutableRefObject } from 'react'
import * as THREE from 'three'
import { POSE } from '../kinematics'
import { ensureBoundsTrees, type Robot } from '../robot'
import { applyClipping } from './section'

/** A click moves less than this (px) between press and release; more is an orbit drag. */
const CLICK_SLOP = 4

export interface RobotViewProps {
  robot: Robot
  count: number
  /** One Float64Array of body poses (forwardKinematics output) per instance. */
  poses: MutableRefObject<Float64Array[]>
  /** Optional translation per instance (count * 3). */
  offsets?: MutableRefObject<Float32Array | null>
  /** Optional per-instance visibility. */
  instanceVisible?: MutableRefObject<boolean[] | null>
  showVisual?: boolean
  showCollision?: boolean
  hiddenBodies?: Set<number>
  selectedBody?: number | null
  hoverBody?: number | null
  /** Exploded view: bodies move away from the root by this factor of their distance to it. */
  explode?: number
  opacity?: number
  /** Bodies to mark (a finding's link, in the Checks tab); with `ghost` every other body fades. */
  highlightBodies?: Set<number> | null
  ghost?: boolean
  /** Section planes (three/section.tsx). */
  clipping?: THREE.Plane[] | null
  pickable?: boolean
  onPick?: (body: number | null) => void
  onHover?: (body: number | null) => void
}

/** A body's colour from its CAD parts (the parts export), for a robot whose MJCF leaves its meshes MuJoCo's default
 *  grey: the colour with the most triangles among the body's printed parts, else among all its parts but fasteners
 *  and cables. */
function bodyTints(robot: Robot): (number[] | null)[] | null {
  const parts = robot.parts?.info
  if (!parts?.length) return null
  const tally = robot.model.bodies.map(() => ({ printed: new Map<string, number>(), other: new Map<string, number>() }))
  for (const p of parts) {
    if (p.body < 0 || p.body >= tally.length || ['screw', 'insert', 'nut', 'cable'].includes(p.kind)) continue
    const key = p.color.slice(0, 3).map((c) => c.toFixed(3)).join(',')
    const t = p.kind === 'printed' ? tally[p.body].printed : tally[p.body].other
    t.set(key, (t.get(key) ?? 0) + p.nface)
  }
  return tally.map(({ printed, other }) => {
    const best = [...(printed.size ? printed : other).entries()].sort((a, b) => b[1] - a[1])[0]
    return best ? best[0].split(',').map(Number) : null
  })
}

function isDefaultGrey(rgba: number[]) {
  return Math.abs(rgba[0] - 0.5) < 1e-3 && Math.abs(rgba[1] - 0.5) < 1e-3 && Math.abs(rgba[2] - 0.5) < 1e-3
}

const MARK = new THREE.Color('#ff8a1f')
const SELECT = new THREE.Color('#3d7bff')
const HOVER = new THREE.Color('#1d3a7a')
const BLACK = new THREE.Color(0, 0, 0)
const HIDDEN = new THREE.Matrix4().makeScale(0, 0, 0)

export function RobotView(props: RobotViewProps) {
  const { robot, count, pickable } = props
  const m = robot.model
  const capacity = Math.max(1, count)

  const built = useMemo(() => {
    const group = new THREE.Group()
    const tints = bodyTints(robot)
    const items = m.geoms.flatMap((g, k) => {
      const geometry = robot.geometries[k]
      if (!geometry) return []
      const tint = !g.collision && isDefaultGrey(g.rgba) ? tints?.[g.body] : null
      const rgb = tint ?? g.rgba
      const color = new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace)
      const alpha = g.rgba[3]
      const material = new THREE.MeshStandardMaterial({
        color,
        roughness: g.collision ? 0.9 : 0.55,
        metalness: g.collision ? 0 : 0.08,
        transparent: alpha < 1,
        opacity: alpha,
        depthWrite: alpha >= 1,
      })
      const mesh = new THREE.InstancedMesh(geometry, material, capacity)
      mesh.frustumCulled = false
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage)
      mesh.userData.body = g.body
      if (g.collision) mesh.renderOrder = 1
      group.add(mesh)
      return [{ geom: g, mesh, material, local: robot.geomLocal[k], alpha }]
    })
    const bodyMats = Array.from({ length: capacity * m.nbody }, () => new THREE.Matrix4())
    return { group, items, bodyMats }
  }, [robot, capacity, m])

  useEffect(
    () => () => {
      for (const it of built.items) {
        it.material.dispose()
        it.mesh.dispose()
      }
    },
    [built],
  )

  useEffect(() => {
    if (pickable) ensureBoundsTrees(robot.geometries)
  }, [pickable, robot])

  // Visibility, highlight and opacity.
  const { showVisual = true, showCollision = false, hiddenBodies, selectedBody, hoverBody, opacity = 1 } = props
  const { highlightBodies, ghost = false, clipping = null } = props
  useEffect(() => {
    const marking = !!highlightBodies?.size
    for (const it of built.items) {
      const g = it.geom
      it.mesh.visible = (g.collision ? showCollision : showVisual) && !hiddenBodies?.has(g.body)
      const marked = !!highlightBodies?.has(g.body)
      const e = marked ? MARK : g.body === selectedBody ? SELECT : g.body === hoverBody ? HOVER : BLACK
      it.material.emissive.copy(e)
      it.material.emissiveIntensity = marked ? 0.75 : g.body === selectedBody ? 0.55 : 0.6
      if (!g.collision) {
        let a = it.alpha * opacity
        if (ghost && marking && !marked) a = Math.min(a, 0.16)
        it.material.opacity = a
        it.material.transparent = a < 1
        it.material.depthWrite = a >= 1
        it.material.needsUpdate = true
      }
    }
  }, [built, showVisual, showCollision, hiddenBodies, selectedBody, hoverBody, opacity, highlightBodies, ghost])
  useEffect(() => {
    for (const it of built.items) applyClipping(it.material, clipping)
  }, [built, clipping])

  const pos = useMemo(() => new THREE.Vector3(), [])
  const quat = useMemo(() => new THREE.Quaternion(), [])
  const one = useMemo(() => new THREE.Vector3(1, 1, 1), [])
  const tmp = useMemo(() => new THREE.Matrix4(), [])

  useFrame(() => {
    const poses = props.poses.current
    const offs = props.offsets?.current
    const vis = props.instanceVisible?.current
    const explode = props.explode ?? 0
    const n = Math.min(count, poses.length)
    const nb = m.nbody
    for (let i = 0; i < n; i++) {
      const P = poses[i]
      const ox = offs ? offs[i * 3] : 0, oy = offs ? offs[i * 3 + 1] : 0, oz = offs ? offs[i * 3 + 2] : 0
      const rx = P[POSE], ry = P[POSE + 1], rz = P[POSE + 2] // root body (torso) for the exploded view
      for (let b = 0; b < nb; b++) {
        const o = b * POSE
        pos.set(P[o] + ox, P[o + 1] + oy, P[o + 2] + oz)
        if (explode && b > 1) {
          pos.x += (P[o] - rx) * explode
          pos.y += (P[o + 1] - ry) * explode
          pos.z += (P[o + 2] - rz) * explode
        }
        quat.set(P[o + 4], P[o + 5], P[o + 6], P[o + 3])
        built.bodyMats[i * nb + b].compose(pos, quat, one)
      }
    }
    for (const it of built.items) {
      const mesh = it.mesh
      if (!mesh.visible) continue
      const b = it.geom.body
      for (let i = 0; i < n; i++) {
        if (vis && vis[i] === false) mesh.setMatrixAt(i, HIDDEN)
        else mesh.setMatrixAt(i, tmp.multiplyMatrices(built.bodyMats[i * nb + b], it.local))
      }
      mesh.count = n
      mesh.instanceMatrix.needsUpdate = true
      if (pickable) {
        mesh.boundingSphere = null
        mesh.boundingBox = null
      }
    }
  })

  const handlers = pickable
    ? {
        onClick: (e: ThreeEvent<MouseEvent>) => {
          if (e.delta > CLICK_SLOP) return // the end of an orbit drag, not a click
          e.stopPropagation()
          props.onPick?.(e.object.userData.body ?? null)
        },
        onPointerMove: (e: ThreeEvent<PointerEvent>) => {
          e.stopPropagation()
          props.onHover?.(e.object.userData.body ?? null)
        },
        onPointerOut: () => props.onHover?.(null),
      }
    : {}

  return <primitive object={built.group} {...handlers} />
}
