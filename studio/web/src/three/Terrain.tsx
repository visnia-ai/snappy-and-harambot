// A robogym terrain (rough ground, steps, ramps) in the live drive: the height field the policy walks on, from the
// live session's first frame (LiveFrame.terrain), shaded by height so steps and ramps read at a glance, with a grid
// of its own (10 cm lines, 50 cm sections, as the floor's) so the robot's motion over it shows.

import { useEffect, useMemo } from 'react'
import * as THREE from 'three'
import type { TerrainView } from '../types'

const LOW = new THREE.Color('#18202b')
const HIGH = new THREE.Color('#a89f8c')
const LINE = new THREE.Color('#4a5d75')

/** How strongly a grid line marks coordinate v (m): 10 cm lines, 50 cm sections, one cell wide. */
function line(v: number, cell: number) {
  const near = (step: number) => Math.abs(v - step * Math.round(v / step)) < cell / 2
  return near(0.5) ? 0.4 : near(0.1) ? 0.18 : 0
}

export function Terrain({ terrain }: { terrain: TerrainView }) {
  const geometry = useMemo(() => {
    const { x0, y0, cell, nrow, ncol, scale } = terrain
    const bytes = Uint8Array.from(atob(terrain.heights), (c) => c.charCodeAt(0))
    const raw = new DataView(bytes.buffer)
    const pos = new Float32Array(nrow * ncol * 3)
    const col = new Float32Array(nrow * ncol * 3)
    let top = 1e-4
    for (let k = 0; k < nrow * ncol; k++) top = Math.max(top, raw.getUint16(2 * k, true) * scale)
    const c = new THREE.Color()
    for (let i = 0; i < nrow; i++) {
      for (let j = 0; j < ncol; j++) {
        const k = i * ncol + j
        const z = raw.getUint16(2 * k, true) * scale
        pos.set([x0 + j * cell, y0 + i * cell, z], 3 * k)
        c.copy(LOW).lerp(HIGH, Math.pow(Math.min(1, z / top), 0.6))
        c.lerp(LINE, Math.max(line(x0 + j * cell, cell), line(y0 + i * cell, cell)))
        col.set([c.r, c.g, c.b], 3 * k)
      }
    }
    const index = new Uint32Array((nrow - 1) * (ncol - 1) * 6)
    let n = 0
    for (let i = 0; i < nrow - 1; i++) {
      for (let j = 0; j < ncol - 1; j++) {
        const a = i * ncol + j
        index.set([a, a + 1, a + ncol + 1, a, a + ncol + 1, a + ncol], n)
        n += 6
      }
    }
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3))
    g.setAttribute('color', new THREE.BufferAttribute(col, 3))
    g.setIndex(new THREE.BufferAttribute(index, 1))
    g.computeVertexNormals()
    return g
  }, [terrain])
  useEffect(() => () => geometry.dispose(), [geometry])
  return (
    <mesh geometry={geometry} receiveShadow>
      <meshStandardMaterial vertexColors roughness={0.95} metalness={0} side={THREE.DoubleSide} />
    </mesh>
  )
}
