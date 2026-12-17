// The Electronics tab's board assembly: every board laid out on a bench with every wire, in 3D (orbit, zoom, hover a
// part or a wire to name it), and the bench's labelled pictures. The robot's own script writes it (a GLB and a
// bench.json); electronics.json's `bench` says where, and how to build it when it isn't there.

import { useGLTF } from '@react-three/drei'
import type { ThreeEvent } from '@react-three/fiber'
import { Suspense, useEffect, useMemo, useState } from 'react'
import * as THREE from 'three'
import { api } from '../api'
import { Stage } from '../three/Stage'
import type { Bench } from '../types'

const MAT = '#c9ccd1' // a light bench mat: the black wires and boards show on it

/** The part's name, from its material (three.js rewrites node names: spaces to underscores, dots dropped), without the
 * " #2" that tells apart one name in two colours. */
function partName(o: THREE.Object3D | null) {
  const m = (o as THREE.Mesh | null)?.material as THREE.Material | undefined
  const raw = (m && !Array.isArray(m) && m.name) || (o?.name ?? '').replace(/_/g, ' ')
  return raw.replace(/ #\d+$/, '')
}

function Model({ url, onHover }: { url: string; onHover: (name: string | null) => void }) {
  const { scene } = useGLTF(url)
  const [hovered, setHovered] = useState<THREE.Mesh | null>(null)
  const { root, size } = useMemo(() => {
    const s = scene.clone(true)
    s.traverse((o) => {
      const m = o as THREE.Mesh
      if (m.isMesh) m.material = (m.material as THREE.Material).clone() // each part lights up on its own
    })
    const box = new THREE.Box3().setFromObject(s)
    const c = box.getCenter(new THREE.Vector3())
    s.position.set(-c.x, -c.y, -box.min.z) // centred, standing on the mat
    return { root: s, size: box.getSize(new THREE.Vector3()) }
  }, [scene])
  useEffect(() => {
    const m = hovered?.material as THREE.MeshStandardMaterial | undefined
    if (!m?.emissive) return
    m.emissive.set('#ffffff')
    m.emissiveIntensity = 0.45
    return () => {
      m.emissive.set('#000000')
      m.emissiveIntensity = 1
    }
  }, [hovered])
  const over = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation()
    setHovered(e.object as THREE.Mesh)
    onHover(partName(e.object))
  }
  return (
    <group>
      <mesh position={[0, 0, 0.00025]}>
        <planeGeometry args={[size.x + 0.04, size.y + 0.04]} />
        <meshStandardMaterial color={MAT} roughness={0.9} metalness={0} />
      </mesh>
      <primitive
        object={root}
        onPointerOver={over}
        onPointerOut={() => {
          setHovered(null)
          onHover(null)
        }}
      />
    </group>
  )
}

export function BenchView({ onHover }: { onHover: (name: string | null) => void }) {
  const [bench, setBench] = useState<Bench | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [name, setName] = useState<string | null>(null)
  useEffect(() => {
    api.bench().then(setBench, (e) => setError(String(e).replace(/^Error: /, '')))
  }, [])
  const hover = (n: string | null) => {
    setName(n)
    onHover(n)
  }
  if (error)
    return (
      <div className="bench-empty muted">
        {/^(404 )?Not Found$/.test(error)
          ? 'This Studio server is older than the page and has no board-assembly route: restart it (.venv/bin/python -m studio).'
          : error}
      </div>
    )
  if (!bench) return <div className="bench-empty muted">Loading the board assembly…</div>
  return (
    <>
      {bench.note && <p className="elec-summary muted">{bench.note}</p>}
      {bench.glb && (
        <div className="bench-canvas">
          <Stage camera={[0, -0.36, 0.34]} target={[0, 0, 0]}>
            <Suspense fallback={null}>
              <Model url={api.benchFile(bench.glb)} onHover={hover} />
            </Suspense>
          </Stage>
          <div className="bench-hover">{name ?? 'Hover a part or a wire to name it'}</div>
        </div>
      )}
      {bench.pictures.length > 0 && (
        <div className="bench-pics">
          {bench.pictures.map((p) => (
            <a key={p.path} href={api.benchFile(p.path)} target="_blank" rel="noreferrer" title="Open full size">
              <img src={api.benchFile(p.path)} alt={p.caption} loading="lazy" />
              <span>{p.caption}</span>
            </a>
          ))}
        </div>
      )}
      <p className="muted bench-meta">
        {bench.source ? <>Drawn by <code>{bench.source}</code></> : null}
        {bench.built ? <> on {bench.built.replace('T', ' ')}</> : null}
        {bench.build ? <>; rebuild with <code>{bench.build}</code></> : null}
      </p>
    </>
  )
}
