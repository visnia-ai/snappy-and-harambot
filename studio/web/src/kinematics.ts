// Forward kinematics, same maths as MuJoCo's mj_kinematics: qpos -> world pose of every body.
// Poses are 7 numbers per body: x y z, qw qx qy qz (MuJoCo's xpos / xquat, Z up, metres).

import { JNT_BALL, JNT_FREE, JNT_HINGE, JNT_SLIDE, type ModelInfo } from './types'

export const POSE = 7

/** v' = q v q*, written into out[0..2]. */
function rotate(qw: number, qx: number, qy: number, qz: number, vx: number, vy: number, vz: number, out: number[]) {
  // t = 2 q x v ; v' = v + w t + q x t
  const tx = 2 * (qy * vz - qz * vy)
  const ty = 2 * (qz * vx - qx * vz)
  const tz = 2 * (qx * vy - qy * vx)
  out[0] = vx + qw * tx + (qy * tz - qz * ty)
  out[1] = vy + qw * ty + (qz * tx - qx * tz)
  out[2] = vz + qw * tz + (qx * ty - qy * tx)
}

const tmp = [0, 0, 0]

export function newPoses(m: ModelInfo): Float64Array {
  return new Float64Array(m.nbody * POSE)
}

export function forwardKinematics(m: ModelInfo, qpos: ArrayLike<number>, out: Float64Array): Float64Array {
  out[0] = out[1] = out[2] = 0
  out[3] = 1
  out[4] = out[5] = out[6] = 0
  const q0 = m.qpos0
  for (let b = 1; b < m.nbody; b++) {
    const body = m.bodies[b]
    const p = body.parent * POSE
    const pw = out[p + 3], px = out[p + 4], py = out[p + 5], pz = out[p + 6]
    rotate(pw, px, py, pz, body.pos[0], body.pos[1], body.pos[2], tmp)
    let x = out[p] + tmp[0], y = out[p + 1] + tmp[1], z = out[p + 2] + tmp[2]
    const [bw, bx, by, bz] = body.quat
    let qw = pw * bw - px * bx - py * by - pz * bz
    let qx = pw * bx + px * bw + py * bz - pz * by
    let qy = pw * by - px * bz + py * bw + pz * bx
    let qz = pw * bz + px * by - py * bx + pz * bw

    for (let j = body.jntadr; j < body.jntadr + body.jntnum; j++) {
      const jn = m.joints[j]
      const a = jn.qposadr
      if (jn.type === JNT_FREE) {
        x = qpos[a]; y = qpos[a + 1]; z = qpos[a + 2]
        const n = Math.hypot(qpos[a + 3], qpos[a + 4], qpos[a + 5], qpos[a + 6]) || 1
        qw = qpos[a + 3] / n; qx = qpos[a + 4] / n; qy = qpos[a + 5] / n; qz = qpos[a + 6] / n
        continue
      }
      if (jn.type === JNT_SLIDE) {
        rotate(qw, qx, qy, qz, jn.axis[0], jn.axis[1], jn.axis[2], tmp)
        const d = qpos[a] - q0[a]
        x += tmp[0] * d; y += tmp[1] * d; z += tmp[2] * d
        continue
      }
      // Hinge or ball: rotate about the joint anchor.
      rotate(qw, qx, qy, qz, jn.pos[0], jn.pos[1], jn.pos[2], tmp)
      const ax = x + tmp[0], ay = y + tmp[1], az = z + tmp[2]
      let rw: number, rx: number, ry: number, rz: number
      if (jn.type === JNT_HINGE) {
        const half = 0.5 * (qpos[a] - q0[a])
        const s = Math.sin(half)
        rw = Math.cos(half); rx = jn.axis[0] * s; ry = jn.axis[1] * s; rz = jn.axis[2] * s
      } else if (jn.type === JNT_BALL) {
        const n = Math.hypot(qpos[a], qpos[a + 1], qpos[a + 2], qpos[a + 3]) || 1
        rw = qpos[a] / n; rx = qpos[a + 1] / n; ry = qpos[a + 2] / n; rz = qpos[a + 3] / n
      } else {
        continue
      }
      const nw = qw * rw - qx * rx - qy * ry - qz * rz
      const nx = qw * rx + qx * rw + qy * rz - qz * ry
      const ny = qw * ry - qx * rz + qy * rw + qz * rx
      const nz = qw * rz + qx * ry - qy * rx + qz * rw
      const n = Math.hypot(nw, nx, ny, nz) || 1
      qw = nw / n; qx = nx / n; qy = ny / n; qz = nz / n
      rotate(qw, qx, qy, qz, jn.pos[0], jn.pos[1], jn.pos[2], tmp)
      x = ax - tmp[0]; y = ay - tmp[1]; z = az - tmp[2]
    }
    const o = b * POSE
    out[o] = x; out[o + 1] = y; out[o + 2] = z
    out[o + 3] = qw; out[o + 4] = qx; out[o + 5] = qy; out[o + 6] = qz
  }
  return out
}

/** Largest position (m) and orientation (quaternion distance) error against MuJoCo's own keyframe poses. */
export function checkKinematics(m: ModelInfo): { key: string; pos: number; rot: number }[] {
  const poses = newPoses(m)
  return m.keyframes.map((k) => {
    forwardKinematics(m, k.qpos, poses)
    const ref = m.reference[k.name]
    let pos = 0, rot = 0
    for (let b = 0; b < m.nbody; b++) {
      for (let i = 0; i < 3; i++) pos = Math.max(pos, Math.abs(poses[b * POSE + i] - ref.xpos[b * 3 + i]))
      let dot = 0
      for (let i = 0; i < 4; i++) dot += poses[b * POSE + 3 + i] * ref.xquat[b * 4 + i]
      rot = Math.max(rot, 1 - Math.abs(dot))
    }
    return { key: k.name, pos, rot }
  })
}

/** Yaw of the robot's forward direction (`forward`, in the root body frame) from the root body quaternion. */
export function headingYaw(qw: number, qx: number, qy: number, qz: number, forward: ArrayLike<number>): number {
  const [fx, fy, fz] = [forward[0], forward[1], forward[2]]
  // World x and y of R * forward (rows 0 and 1 of the rotation matrix).
  const wx = (1 - 2 * (qy * qy + qz * qz)) * fx + 2 * (qx * qy - qw * qz) * fy + 2 * (qx * qz + qw * qy) * fz
  const wy = 2 * (qx * qy + qw * qz) * fx + (1 - 2 * (qx * qx + qz * qz)) * fy + 2 * (qy * qz - qw * qx) * fz
  return Math.atan2(wy, wx)
}

/** Linear interpolation of two qpos vectors; quaternion blocks of free/ball joints are nlerped. */
export function lerpQpos(m: ModelInfo, a: ArrayLike<number>, b: ArrayLike<number>, t: number, out: Float64Array) {
  for (let i = 0; i < m.nq; i++) out[i] = a[i] + (b[i] - a[i]) * t
  for (const j of m.joints) {
    const q = j.type === JNT_FREE ? j.qposadr + 3 : j.type === JNT_BALL ? j.qposadr : -1
    if (q < 0) continue
    let dot = 0
    for (let i = 0; i < 4; i++) dot += a[q + i] * b[q + i]
    const s = dot < 0 ? -1 : 1
    let n = 0
    for (let i = 0; i < 4; i++) {
      out[q + i] = a[q + i] + (s * b[q + i] - a[q + i]) * t
      n += out[q + i] * out[q + i]
    }
    n = Math.sqrt(n) || 1
    for (let i = 0; i < 4; i++) out[q + i] /= n
  }
  return out
}
