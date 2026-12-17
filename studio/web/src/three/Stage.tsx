// Shared 3D stage: Z-up camera, orbit controls, lighting, floor grid.

import { GizmoHelper, GizmoViewport, Grid, OrbitControls } from '@react-three/drei'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, useRef, type ReactNode } from 'react'
import * as THREE from 'three'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'

const DEFAULT_CAMERA: [number, number, number] = [0.55, -0.75, 0.42]
const DEFAULT_TARGET: [number, number, number] = [0, 0, 0.12]

function Environment() {
  const { gl, scene } = useThree()
  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl)
    const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture
    scene.environment = env
    scene.environmentIntensity = 0.55
    return () => {
      scene.environment = null
      env.dispose()
      pmrem.dispose()
    }
  }, [gl, scene])
  return null
}

function Floor() {
  return (
    <group>
      <mesh position={[0, 0, -0.0008]}>
        <planeGeometry args={[400, 400]} />
        <meshStandardMaterial color="#121821" roughness={1} metalness={0} />
      </mesh>
      <Grid
        rotation={[Math.PI / 2, 0, 0]}
        position={[0, 0, 0.0002]}
        args={[10, 10]}
        cellSize={0.05}
        cellThickness={0.6}
        cellColor="#243040"
        sectionSize={0.5}
        sectionThickness={1.1}
        sectionColor="#3a4b60"
        fadeDistance={9}
        fadeStrength={1.4}
        infiniteGrid
        side={THREE.DoubleSide}
      />
    </group>
  )
}

export function Stage({
  children,
  camera = DEFAULT_CAMERA,
  target = DEFAULT_TARGET,
  gizmo = false,
  floor = true,
  onPointerMissed,
}: {
  children: ReactNode
  camera?: [number, number, number]
  target?: [number, number, number]
  gizmo?: boolean
  floor?: boolean
  onPointerMissed?: () => void
}) {
  // The target array must keep its identity, or the controls jump back to it on every render.
  const stableTarget = useMemo(() => target, []) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <Canvas
      dpr={[1, 2]}
      camera={{ position: camera, up: [0, 0, 1], fov: 35, near: 0.005, far: 300 }}
      gl={{ antialias: true }}
      onCreated={({ gl }) => {
        gl.localClippingEnabled = true // section planes (three/section.tsx)
      }}
      onPointerMissed={onPointerMissed}
    >
      <color attach="background" args={['#0d1117']} />
      <Environment />
      <hemisphereLight args={['#dce6ff', '#161a20', 0.5]} position={[0, 0, 1]} />
      <directionalLight position={[2, -3, 4]} intensity={1.5} />
      <directionalLight position={[-3, 2, 2]} intensity={0.45} />
      {floor && <Floor />}
      <OrbitControls makeDefault target={stableTarget} enableDamping dampingFactor={0.12} />
      {gizmo && (
        <GizmoHelper alignment="bottom-right" margin={[64, 64]}>
          <GizmoViewport axisColors={['#ff5f6d', '#5fd38d', '#5fa8ff']} labelColor="#0d1117" />
        </GizmoHelper>
      )}
      {children}
    </Canvas>
  )
}

/** Glides the orbit target (and the camera with it) to `point` whenever `request` changes; `distance` (m), if
 * given, also brings the camera that close. */
export function FocusOn({ point, request, distance }: { point: THREE.Vector3 | null; request: number; distance?: number }) {
  const controls = useThree((s) => s.controls) as OrbitControlsImpl | null
  const camera = useThree((s) => s.camera)
  const goal = useMemo(() => ({ target: new THREE.Vector3(), until: 0, distance: 0 }), [])
  const v = useMemo(() => new THREE.Vector3(), [])
  useEffect(() => {
    if (!point) return
    goal.target.copy(point)
    goal.distance = distance ?? 0
    goal.until = performance.now() + 700
  }, [request]) // eslint-disable-line react-hooks/exhaustive-deps
  useFrame(() => {
    if (!controls || performance.now() > goal.until) return
    v.copy(goal.target).sub(controls.target).multiplyScalar(0.18)
    controls.target.add(v)
    camera.position.add(v)
    if (goal.distance > 0) {
      const off = v.copy(camera.position).sub(controls.target)
      const d = off.length()
      camera.position.copy(controls.target).add(off.multiplyScalar((d + (goal.distance - d) * 0.18) / d))
    }
    controls.update()
  })
  return null
}

/** Keeps the orbit target (and the camera with it) on a moving point, in the ground plane. */
export function FollowCamera({ enabled, getTarget }: { enabled: boolean; getTarget: (out: THREE.Vector3) => boolean }) {
  const controls = useThree((s) => s.controls) as OrbitControlsImpl | null
  const camera = useThree((s) => s.camera)
  const v = useMemo(() => new THREE.Vector3(), [])
  useFrame(() => {
    if (!enabled || !controls || !getTarget(v)) return
    v.sub(controls.target)
    v.z = 0
    v.multiplyScalar(0.18)
    controls.target.add(v)
    camera.position.add(v)
  })
  return null
}

/**
 * Flies the orbit camera to frame `box`, keeping the view direction; when `box` goes back to null, flies back to
 * where the camera was before. Grabbing the controls stops the flight.
 */
export function CameraFocus({ box }: { box: THREE.Box3 | null }) {
  const controls = useThree((s) => s.controls) as OrbitControlsImpl | null
  const camera = useThree((s) => s.camera) as THREE.PerspectiveCamera
  const size = useThree((s) => s.size)
  const flight = useRef<{ target: THREE.Vector3; position: THREE.Vector3 } | null>(null)
  const saved = useRef<{ target: THREE.Vector3; position: THREE.Vector3 } | null>(null)

  useEffect(() => {
    if (!controls) return
    if (box) {
      saved.current ??= { target: controls.target.clone(), position: camera.position.clone() }
      const sphere = box.getBoundingSphere(new THREE.Sphere())
      const vfov = THREE.MathUtils.degToRad(camera.fov)
      const hfov = 2 * Math.atan(Math.tan(vfov / 2) * (size.width / size.height))
      const dist = (Math.max(sphere.radius, 0.01) / Math.sin(Math.min(vfov, hfov) / 2)) * 1.1
      const dir = camera.position.clone().sub(controls.target).normalize()
      flight.current = { target: sphere.center.clone(), position: sphere.center.clone().addScaledVector(dir, dist) }
    } else if (saved.current) {
      flight.current = saved.current
      saved.current = null
    }
  }, [box, controls, camera]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!controls) return
    const stop = () => (flight.current = null)
    controls.addEventListener('start', stop)
    return () => controls.removeEventListener('start', stop)
  }, [controls])

  useFrame((_, dt) => {
    const f = flight.current
    if (!f || !controls) return
    const t = 1 - Math.exp(-dt * 7)
    controls.target.lerp(f.target, t)
    camera.position.lerp(f.position, t)
    if (controls.target.distanceTo(f.target) < 1e-4 && camera.position.distanceTo(f.position) < 1e-4) flight.current = null
  })
  return null
}
