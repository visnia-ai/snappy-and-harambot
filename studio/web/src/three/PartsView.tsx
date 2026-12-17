// The robot as individual CAD parts (assembly view), with a part-aware exploded view:
//  - each body moves away from the torso (as in RobotView);
//  - inside a body, printed parts, components and servos spread out from the body's centre of mass;
//  - a horn stays on its servo's output shaft: it takes the servo's offset, not the one of the body it drives;
//  - screws, inserts and nuts follow the part they seat on and slide out along their own axis;
//  - graphics (eyes, mouth...) stay on the part they are painted on.
// Isolation: one part (a shell) opened up: the parts inside it opaque, the shell and the rest of the robot as
// ghosts, see partsInside(). Solo: one part on its own, every other part hidden (right-click in the assembly).

import { useFrame, type ThreeEvent } from '@react-three/fiber'
import { useEffect, useMemo, useRef, type MutableRefObject } from 'react'
import * as THREE from 'three'
import { POSE } from '../kinematics'
import { ensureBoundsTrees, type Robot } from '../robot'
import type { PartInfo } from '../types'
import { applyClipping } from './section'

const MARK = new THREE.Color('#ff8a1f')
const SELECT = new THREE.Color('#3d7bff')
const HOVER = new THREE.Color('#1d3a7a')
const BLACK = new THREE.Color(0, 0, 0)
const FASTENERS = new Set(['screw', 'insert', 'nut'])
/** Fasteners slide out by this much per unit of explode, on top of their own length. */
const PULL_EXTRA = 0.012
/** Opacity of the isolated shell and of everything outside it. */
const GHOST = 0.25
const NO_RAYCAST = () => {}
/** A click moves less than this (px) between press and release; more is an orbit or pan drag. */
const CLICK_SLOP = 4

/** World bounding box of part i in the (unexploded) pose P. */
export function partBox(robot: Robot, P: Float64Array, i: number, out = new THREE.Box3()): THREE.Box3 {
  const g = robot.parts!.geometries[i]
  if (!g.boundingBox) g.computeBoundingBox()
  const o = robot.parts!.info[i].body * POSE
  const m = new THREE.Matrix4().compose(
    new THREE.Vector3(P[o], P[o + 1], P[o + 2]),
    new THREE.Quaternion(P[o + 4], P[o + 5], P[o + 6], P[o + 3]),
    new THREE.Vector3(1, 1, 1),
  )
  return out.copy(g.boundingBox!).applyMatrix4(m)
}

const volume = (b: THREE.Box3) => {
  const s = b.getSize(new THREE.Vector3())
  return s.x * s.y * s.z
}

/**
 * Parts inside part `shell` in pose P: most of their bounding box lies in the shell's, and they are much smaller.
 * Bounding boxes are padded by 0.5 mm so flat parts have a volume.
 */
export function partsInside(robot: Robot, P: Float64Array, shell: number): number[] {
  const outer = partBox(robot, P, shell).expandByScalar(0.0005)
  const vOuter = volume(outer)
  const box = new THREE.Box3()
  const inside: number[] = []
  robot.parts!.info.forEach((_, j) => {
    if (j === shell) return
    partBox(robot, P, j, box).expandByScalar(0.0005)
    const v = volume(box)
    if (v > 0.5 * vOuter) return
    if (volume(box.clone().intersect(outer)) >= 0.85 * v) inside.push(j)
  })
  return inside
}

/** A part opened up: the parts inside `shell` opaque, the shell and the rest as ghosts. */
export interface Isolation {
  shell: number
  inside: Set<number>
}

export interface PartsViewProps {
  robot: Robot
  poses: MutableRefObject<Float64Array[]>
  explode?: number
  hiddenBodies?: Set<number>
  /** Parts hidden on their own (e.g. shells, to see inside); parts riding on them (fasteners, horns) hide with them. */
  hiddenParts?: Set<number>
  selectedBody?: number | null
  hoverBody?: number | null
  hoverPart?: number | null
  /** While isolated, only this part lights up, not its whole body. */
  selectedPart?: number | null
  isolate?: Isolation | null
  /** Show only this part, opaque; every other part is hidden. */
  solo?: number | null
  opacity?: number
  /** X-ray: everything but the cables faint, so the cable routes show through. */
  xray?: boolean
  /** Parts to mark (a finding's parts, in the Checks tab); with `ghost` every other part fades. */
  highlight?: Set<number> | null
  /** Optional colors for the marked parts, and picking through unmarked geometry. */
  highlightColors?: Map<number, THREE.Color>
  pickHighlightedOnly?: boolean
  /** Bodies to mark when a finding names a link but no part of it. */
  highlightBodies?: Set<number> | null
  ghost?: boolean
  /** Section planes (three/section.tsx). */
  clipping?: THREE.Plane[] | null
  onPick?: (part: number | null) => void
  onHover?: (part: number | null) => void
  /** Right-click on a part, with its world box as drawn (explode included). */
  onSolo?: (part: number, box: THREE.Box3) => void
}

export function PartsView(props: PartsViewProps) {
  const { robot } = props
  const parts = robot.parts!
  const m = robot.model

  const built = useMemo(() => {
    const group = new THREE.Group()
    const meshes = parts.info.map((p: PartInfo, i) => {
      const metal = FASTENERS.has(p.kind)
      const material = new THREE.MeshStandardMaterial({
        color: new THREE.Color().setRGB(p.color[0], p.color[1], p.color[2], THREE.SRGBColorSpace),
        roughness: metal ? 0.35 : 0.55,
        metalness: metal ? 0.6 : 0.08,
      })
      const mesh = new THREE.Mesh(parts.geometries[i], material)
      mesh.matrixAutoUpdate = false
      mesh.userData.part = i
      group.add(mesh)
      return mesh
    })
    return { group, meshes }
  }, [parts])

  useEffect(
    () => () => {
      for (const mesh of built.meshes) (mesh.material as THREE.Material).dispose()
    },
    [built],
  )
  useEffect(() => ensureBoundsTrees(parts.geometries), [parts])

  const { hiddenBodies, hiddenParts, selectedBody, hoverBody, hoverPart, selectedPart, solo = null, opacity = 1, xray = false } = props
  const isolate = solo == null ? props.isolate : null
  const { highlight, highlightBodies, highlightColors, pickHighlightedOnly, ghost = false, clipping = null } = props
  useEffect(() => {
    const marking = !!(highlight?.size || highlightBodies?.size)
    const partHidden = (i: number): boolean => !!hiddenParts?.has(i) || (parts.info[i].host >= 0 && partHidden(parts.info[i].host))
    built.meshes.forEach((mesh, i) => {
      const p = parts.info[i]
      const mat = mesh.material as THREE.MeshStandardMaterial
      const isoGhost = !!isolate && !isolate.inside.has(i)
      mesh.visible = solo != null ? i === solo : !partHidden(i) && (isolate?.shell === i || !hiddenBodies?.has(p.body))
      const marked = !!highlight?.has(i) || (!highlight?.size && !!highlightBodies?.has(p.body))
      // Let clicks through to the parts inside an isolated shell or a marked component.
      mesh.raycast = isoGhost || !mesh.visible || (pickHighlightedOnly && !marked) ? NO_RAYCAST : THREE.Mesh.prototype.raycast
      const sel = !isoGhost && (isolate || solo != null ? i === selectedPart : p.body === selectedBody)
      const e = marked ? highlightColors?.get(i) ?? MARK : sel ? SELECT : !isoGhost && (i === hoverPart || p.body === hoverBody) ? HOVER : BLACK
      mat.emissive.copy(e)
      mat.emissiveIntensity = marked ? 0.75 : sel ? 0.55 : 0.7
      let a = isoGhost ? Math.min(opacity, GHOST) : xray && p.kind !== 'cable' ? Math.min(opacity, 0.12) : opacity
      if (ghost && marking && !marked) a = Math.min(a, 0.16)
      mat.opacity = a
      if (mat.transparent !== (a < 1)) {
        mat.transparent = a < 1
        mat.needsUpdate = true
      }
      mat.depthWrite = a >= 1
    })
  }, [built, parts, hiddenBodies, hiddenParts, selectedBody, hoverBody, hoverPart, selectedPart, isolate, solo, opacity, xray, highlight, highlightBodies, highlightColors, pickHighlightedOnly, ghost])
  useEffect(() => {
    for (const mesh of built.meshes) applyClipping(mesh.material as THREE.Material, clipping)
  }, [built, clipping])

  // Scratch space for the per-frame explode.
  const n = parts.info.length
  const scratch = useMemo(
    () => ({
      offsets: new Float64Array(n * 3),
      done: new Uint8Array(n),
      bodyQuat: Array.from({ length: m.nbody }, () => new THREE.Quaternion()),
      v: new THREE.Vector3(),
      pos: new THREE.Vector3(),
      one: new THREE.Vector3(1, 1, 1),
    }),
    [n, m],
  )

  useFrame(() => {
    const P = props.poses.current[0]
    if (!P) return
    const k = props.explode ?? 0
    const { offsets, done, bodyQuat, v, pos, one } = scratch
    for (let b = 0; b < m.nbody; b++) {
      const o = b * POSE
      bodyQuat[b].set(P[o + 4], P[o + 5], P[o + 6], P[o + 3])
    }
    done.fill(0)

    // World translation of part i in the exploded view.
    const offset = (i: number): void => {
      if (done[i]) return
      done[i] = 1
      const p = parts.info[i]
      const b = p.body, o = b * POSE, q = bodyQuat[b]
      let x = 0, y = 0, z = 0
      if (k) {
        if (p.host >= 0) {
          offset(p.host)
          x = offsets[p.host * 3]; y = offsets[p.host * 3 + 1]; z = offsets[p.host * 3 + 2]
          if (FASTENERS.has(p.kind) && p.dir) {
            v.set(p.dir[0], p.dir[1], p.dir[2]).applyQuaternion(q).multiplyScalar(k * ((p.length ?? 0) * 1.5 + PULL_EXTRA))
            x += v.x; y += v.y; z += v.z
          }
        } else {
          if (b > 1) {
            x = (P[o] - P[POSE]) * k; y = (P[o + 1] - P[POSE + 1]) * k; z = (P[o + 2] - P[POSE + 2]) * k
          }
          const c = m.bodies[b].ipos
          v.set(p.center[0] - c[0], p.center[1] - c[1], p.center[2] - c[2]).applyQuaternion(q).multiplyScalar(k)
          x += v.x; y += v.y; z += v.z
        }
      }
      offsets[i * 3] = x; offsets[i * 3 + 1] = y; offsets[i * 3 + 2] = z
    }

    for (let i = 0; i < n; i++) {
      offset(i)
      const mesh = built.meshes[i]
      if (!mesh.visible) continue
      const o = parts.info[i].body * POSE
      pos.set(P[o] + offsets[i * 3], P[o + 1] + offsets[i * 3 + 1], P[o + 2] + offsets[i * 3 + 2])
      mesh.matrix.compose(pos, bodyQuat[parts.info[i].body], one)
      mesh.matrixWorldNeedsUpdate = true
    }
  })

  const rightDown = useRef<[number, number] | null>(null)
  return (
    <primitive
      object={built.group}
      onClick={(e: ThreeEvent<MouseEvent>) => {
        if (e.delta > CLICK_SLOP) return // the end of an orbit drag, not a click
        e.stopPropagation()
        props.onPick?.(e.object.userData.part ?? null)
      }}
      onPointerMove={(e: ThreeEvent<PointerEvent>) => {
        e.stopPropagation()
        props.onHover?.(e.object.userData.part ?? null)
      }}
      onPointerOut={() => props.onHover?.(null)}
      onPointerDown={(e: ThreeEvent<PointerEvent>) => {
        if (e.button === 2) rightDown.current = [e.nativeEvent.clientX, e.nativeEvent.clientY]
      }}
      onPointerUp={(e: ThreeEvent<PointerEvent>) => {
        const d = rightDown.current
        rightDown.current = null
        if (e.button !== 2 || !d || e.object.userData.part == null) return
        if (Math.hypot(e.nativeEvent.clientX - d[0], e.nativeEvent.clientY - d[1]) > CLICK_SLOP) return
        e.stopPropagation()
        props.onSolo?.(e.object.userData.part, new THREE.Box3().setFromObject(e.object))
      }}
    />
  )
}
