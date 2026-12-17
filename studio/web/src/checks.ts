// Where a check's finding is on the robot: which CAD parts it names and, when the check knows it, the point.
//
// Part keys: the crabs' exports name parts "link/part" (tools/export_parts.py); Mico's name them by the part alone,
// with the body beside it. A finding names its part as the check saw it: "link/part", a part name, a print group
// ("link/group", several parts fused), a link, or something that is no part ("design", "library").
//
// Location contract (checks/common.py Finding): `link` + `point` ([x, y, z] mm in that link's frame, which is the
// MuJoCo body of the same name), or `frame: "world"` + `point` (world mm at the home pose). A design's checks put
// their world either at MuJoCo's (Mico: the root body sits where the MJCF puts it) or on the root link (the crabs:
// base_link at the origin), so a world point is read both ways and the reading nearer the finding's part is taken.

import * as THREE from 'three'
import { forwardKinematics, newPoses, POSE } from './kinematics'
import type { Robot } from './robot'
import { JNT_FREE, type Finding } from './types'

export interface PartIndex {
  byKey: Map<string, number[]>
  byShort: Map<string, number[]>
  bodyByName: Map<string, number>
}

function push(map: Map<string, number[]>, key: string, i: number) {
  const list = map.get(key)
  if (list) list.push(i)
  else map.set(key, [i])
}

export function partIndex(robot: Robot): PartIndex {
  const byKey = new Map<string, number[]>()
  const byShort = new Map<string, number[]>()
  const bodyByName = new Map<string, number>()
  robot.model.bodies.forEach((b) => bodyByName.set(b.name, b.id))
  robot.parts?.info.forEach((p, i) => {
    const body = robot.model.bodies[p.body].name
    const slash = p.name.indexOf('/')
    push(byKey, p.name, i)
    if (slash < 0) push(byKey, `${body}/${p.name}`, i)
    push(byShort, slash < 0 ? p.name : p.name.slice(slash + 1), i)
  })
  return { byKey, byShort, bodyByName }
}

export interface Located {
  parts: number[] // CAD parts the finding names
  body: number | null // the body (link) it is on
  how: 'part' | 'link' | 'none'
}

const NONE: Located = { parts: [], body: null, how: 'none' }

/** The parts and body a finding names. */
export function locate(f: Finding, robot: Robot, idx: PartIndex): Located {
  const part = (f.part ?? '').trim()
  const bodyOf = (parts: number[]) => (robot.parts && parts.length ? robot.parts.info[parts[0]].body : null)
  const found = (parts: number[] | undefined): Located | null =>
    parts?.length ? { parts, body: bodyOf(parts), how: 'part' } : null
  if (f.link) {
    const r = found(idx.byKey.get(`${f.link}/${part}`))
    if (r) return r
  }
  const exact = found(idx.byKey.get(part))
  if (exact) return exact
  const slash = part.indexOf('/')
  if (slash > 0) {
    const link = part.slice(0, slash), rest = part.slice(slash + 1)
    const body = idx.bodyByName.get(link)
    if (body != null) {
      const inLink = (idx.byShort.get(rest) ?? []).filter((i) => robot.parts!.info[i].body === body)
      if (inLink.length) return { parts: inLink, body, how: 'part' }
      // a print group fused from several parts, or a part the export left out: its link
      const prefixed = robot.parts?.info.flatMap((p, i) => (p.body === body && p.name.includes(rest) ? [i] : [])) ?? []
      return prefixed.length ? { parts: prefixed, body, how: 'part' } : { parts: [], body, how: 'link' }
    }
  }
  const short = idx.byShort.get(part)
  if (short?.length && short.length <= 12) {
    const inLink = f.link ? short.filter((i) => robot.model.bodies[robot.parts!.info[i].body].name === f.link) : short
    if (inLink.length) return { parts: inLink, body: bodyOf(inLink), how: 'part' }
  }
  const body = idx.bodyByName.get(part) ?? (f.link ? idx.bodyByName.get(f.link) : undefined)
  if (body != null && body > 0) return { parts: [], body, how: 'link' }
  return NONE
}

/** The finding's point as (body, position in that body's frame, m), or null when it has none. */
export function findingPoint(f: Finding, robot: Robot, idx: PartIndex, where: Located): { body: number; local: THREE.Vector3 } | null {
  const pt = f.point
  if (!Array.isArray(pt) || pt.length < 3 || pt.some((x) => typeof x !== 'number' || !Number.isFinite(x))) return null
  const p = new THREE.Vector3(pt[0], pt[1], pt[2]).multiplyScalar(1e-3)
  if (f.frame !== 'world') {
    const link = f.link ?? (f.part?.includes('/') ? f.part.slice(0, f.part.indexOf('/')) : null)
    const body = (link != null ? idx.bodyByName.get(link) : undefined) ?? where.body
    return body != null ? { body, local: p } : null
  }
  return worldToBody(robot, p, where)
}

/** The checks' home pose: the model's "home" keyframe (robogym's settled stance at the design's HOME joints), else
 * the design pose (qpos0: every joint at zero, as Mico's checks take it). */
function homeQpos(robot: Robot): number[] {
  const m = robot.model
  return m.keyframes.find((k) => k.name === 'home')?.qpos.slice() ?? m.qpos0.slice()
}

const tq = new THREE.Quaternion()

function toBody(P: Float64Array, body: number, p: THREE.Vector3) {
  const o = body * POSE
  tq.set(P[o + 4], P[o + 5], P[o + 6], P[o + 3]).invert()
  return p.clone().sub(new THREE.Vector3(P[o], P[o + 1], P[o + 2])).applyQuaternion(tq)
}

/** A world point (checks' world, home pose) in the frame of the finding's body (else the root body). */
function worldToBody(robot: Robot, p: THREE.Vector3, where: Located) {
  const m = robot.model
  const body = where.body ?? 1
  const q = homeQpos(robot)
  const free = m.joints[0]?.type === JNT_FREE && m.joints[0].qposadr === 0
  // reading A: MuJoCo's world, the root where the MJCF puts it
  const qa = q.slice()
  if (free) for (let i = 0; i < 7; i++) qa[i] = m.qpos0[i]
  const A = toBody(forwardKinematics(m, qa, newPoses(m)), body, p)
  if (!free) return { body, local: A }
  // reading B: the checks' world on the root link
  const qb = q.slice()
  qb.splice(0, 7, 0, 0, 0, 1, 0, 0, 0)
  const B = toBody(forwardKinematics(m, qb, newPoses(m)), body, p)
  const parts = robot.parts?.info
  if (!parts || !where.parts.length) return { body, local: A }
  const c = new THREE.Vector3()
  for (const i of where.parts) c.add(new THREE.Vector3(...(parts[i].center as [number, number, number])))
  c.multiplyScalar(1 / where.parts.length)
  return { body, local: A.distanceTo(c) <= B.distanceTo(c) ? A : B }
}

/** The pose the Checks tab shows the robot in: the checks' home pose. */
export function checksPose(robot: Robot): number[] {
  return homeQpos(robot)
}

/** World position of a body-frame point at body poses P. */
export function bodyToWorld(P: Float64Array, body: number, local: THREE.Vector3, out: THREE.Vector3) {
  const o = body * POSE
  tq.set(P[o + 4], P[o + 5], P[o + 6], P[o + 3])
  return out.copy(local).applyQuaternion(tq).add(new THREE.Vector3(P[o], P[o + 1], P[o + 2]))
}

/** World centre of a set of parts (or of a body) at body poses P. */
export function centreOf(robot: Robot, P: Float64Array, where: Located, out: THREE.Vector3): THREE.Vector3 | null {
  const parts = robot.parts?.info
  if (where.parts.length && parts) {
    const c = new THREE.Vector3()
    const w = new THREE.Vector3()
    for (const i of where.parts) c.add(bodyToWorld(P, parts[i].body, new THREE.Vector3(...(parts[i].center as [number, number, number])), w))
    return out.copy(c.multiplyScalar(1 / where.parts.length))
  }
  if (where.body != null) {
    const b = robot.model.bodies[where.body]
    return bodyToWorld(P, where.body, new THREE.Vector3(b.ipos[0], b.ipos[1], b.ipos[2]), out)
  }
  return null
}

export const SEVERITIES = ['fail', 'warn', 'info'] as const
