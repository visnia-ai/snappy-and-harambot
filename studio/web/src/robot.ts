// Loads a robot's manifest, the model description and the compiled MuJoCo meshes, and builds the three.js geometries.
// Each robot's result is kept until the server's model changes (App follows /ws/r/<robot>/model and reloads with
// `fresh`), so switching back to a robot is instant.

import * as THREE from 'three'
import { acceleratedRaycast, computeBoundsTree, disposeBoundsTree } from 'three-mesh-bvh'
import { rpath } from './api'
import { checkKinematics } from './kinematics'
import {
  GEOM_BOX,
  GEOM_CAPSULE,
  GEOM_CYLINDER,
  GEOM_ELLIPSOID,
  GEOM_MESH,
  GEOM_SPHERE,
  type GeomInfo,
  type ModelInfo,
  type PartInfo,
  type RobotManifest,
} from './types'

// Fast picking on the large CAD meshes (bounds trees are built only where picking is enabled).
THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree
THREE.BufferGeometry.prototype.disposeBoundsTree = disposeBoundsTree
THREE.Mesh.prototype.raycast = acceleratedRaycast

declare module 'three' {
  interface BufferGeometry {
    computeBoundsTree: typeof computeBoundsTree
    disposeBoundsTree: typeof disposeBoundsTree
  }
}

export interface Robot {
  /** The robot's id in the studio's registry (/api/r/<id>/...). */
  id: string
  /** Names, tasks, command axes, contacts... (/api/r/<id>/robot). */
  info: RobotManifest
  model: ModelInfo
  /** Geometry per entry of model.geoms (null for unsupported types). */
  geometries: (THREE.BufferGeometry | null)[]
  /** Local transform of each geom in its body frame (ellipsoids carry their radii as scale). */
  geomLocal: THREE.Matrix4[]
  /** The manifest's default keyframe (else the first keyframe, else qpos0). */
  defaultQpos: Float64Array
  bodyDepth: number[]
  bodyTriangles: number[]
  triangles: number
  /** Individual CAD parts (from export_parts.py), when exported. */
  parts: { info: PartInfo[]; geometries: THREE.BufferGeometry[] } | null
}

/** Mesh blob layout shared by /api/meshes.bin and /api/parts.bin: positions, normals (f32 x3), indices (u32 x3). */
function buildGeometry(buffer: ArrayBuffer, offset: number, nvert: number, nface: number) {
  let off = offset
  const pos = new Float32Array(buffer, off, nvert * 3)
  off += nvert * 12
  const nrm = new Float32Array(buffer, off, nvert * 3)
  off += nvert * 12
  const idx = new Uint32Array(buffer, off, nface * 3)
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3))
  geo.setIndex(new THREE.BufferAttribute(idx, 1))
  geo.computeBoundingSphere()
  geo.computeBoundingBox()
  return geo
}

async function loadParts(rid: string): Promise<Robot['parts']> {
  const res = await fetch(rpath('/parts', rid), { cache: 'no-store' })
  if (!res.ok) {
    console.info('no per-part CAD export: the assembly view uses the MuJoCo meshes')
    return null
  }
  const spec: { parts: PartInfo[]; bytes: number } = await res.json()
  const buffer = await (await fetch(rpath('/parts.bin', rid), { cache: 'no-store' })).arrayBuffer()
  return { info: spec.parts, geometries: spec.parts.map((p) => buildGeometry(buffer, p.offset, p.nvert, p.nface)) }
}

/** JSON from the backend, or an Error with its `detail` (e.g. why a robot's adapter could not be loaded). */
async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { cache: 'no-store' })
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      detail = (await res.json()).detail ?? detail
    } catch {
      /* not JSON */
    }
    throw new Error(detail)
  }
  return res.json()
}

function primitive(g: GeomInfo): THREE.BufferGeometry | null {
  const [a, b, c] = g.size
  switch (g.type) {
    case GEOM_SPHERE:
      return new THREE.SphereGeometry(a, 24, 16)
    case GEOM_ELLIPSOID:
      return new THREE.SphereGeometry(1, 32, 20)
    case GEOM_BOX:
      return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c)
    case GEOM_CAPSULE:
      return new THREE.CapsuleGeometry(a, 2 * b, 8, 20).rotateX(Math.PI / 2)
    case GEOM_CYLINDER:
      return new THREE.CylinderGeometry(a, a, 2 * b, 24).rotateX(Math.PI / 2)
    default:
      return null
  }
}

const robotPromises = new Map<string, Promise<Robot>>()

export function loadRobot(rid: string, onProgress?: (fraction: number) => void, fresh = false): Promise<Robot> {
  if (fresh) robotPromises.delete(rid)
  const cached = robotPromises.get(rid)
  if (cached) {
    cached.then(() => onProgress?.(1), () => {})
    return cached
  }
  const promise = (async () => {
    const info = await getJson<RobotManifest>(rpath('/robot', rid))
    const model = await getJson<ModelInfo>(rpath('/model', rid))
    const res = await fetch(rpath('/meshes.bin', rid), { cache: 'no-store' })
    if (!res.ok || !res.body) throw new Error(`meshes: ${res.status}`)
    // Stream the download to report progress (the browser has already gunzipped it).
    const total = model.meshes_bytes
    const buf = new Uint8Array(total)
    const reader = res.body.getReader()
    let received = 0
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buf.set(value, received)
      received += value.length
      onProgress?.(received / total)
    }
    const meshGeoms = model.meshes.map((m) => buildGeometry(buf.buffer, m.offset, m.nvert, m.nface))
    const parts = await loadParts(rid)

    const geometries = model.geoms.map((g) => (g.type === GEOM_MESH ? meshGeoms[g.mesh] : primitive(g)))
    const geomLocal = model.geoms.map((g) => {
      const scale = g.type === GEOM_ELLIPSOID ? new THREE.Vector3(...g.size) : new THREE.Vector3(1, 1, 1)
      return new THREE.Matrix4().compose(
        new THREE.Vector3(g.pos[0], g.pos[1], g.pos[2]),
        new THREE.Quaternion(g.quat[1], g.quat[2], g.quat[3], g.quat[0]),
        scale,
      )
    })

    const bodyDepth = model.bodies.map(() => 0)
    for (const b of model.bodies) if (b.id > 0) bodyDepth[b.id] = bodyDepth[b.parent] + 1
    const bodyTriangles = model.bodies.map(() => 0)
    for (const g of model.geoms) if (g.type === GEOM_MESH && !g.collision) bodyTriangles[g.body] += model.meshes[g.mesh].nface

    const key = model.keyframes.find((k) => k.name === info.default_keyframe) ?? model.keyframes[0]
    const defaultQpos = Float64Array.from(key ? key.qpos : model.qpos0)

    for (const r of checkKinematics(model)) {
      const ok = r.pos < 1e-6 && r.rot < 1e-9
      console[ok ? 'info' : 'warn'](
        `kinematics vs MuJoCo (${r.key}): max position error ${r.pos.toExponential(2)} m, rotation ${r.rot.toExponential(2)}`,
      )
    }

    return {
      id: rid,
      info,
      model,
      geometries,
      geomLocal,
      defaultQpos,
      bodyDepth,
      bodyTriangles,
      triangles: bodyTriangles.reduce((a, b) => a + b, 0),
      parts,
    }
  })()
  robotPromises.set(rid, promise)
  promise.catch(() => {
    if (robotPromises.get(rid) === promise) robotPromises.delete(rid)
  })
  return promise
}

export function ensureBoundsTrees(geometries: (THREE.BufferGeometry | null)[]) {
  for (const g of geometries) if (g && !g.boundsTree) g.computeBoundsTree()
}
