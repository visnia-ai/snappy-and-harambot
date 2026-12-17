import * as THREE from 'three'

type Point = [number, number, number]
type Materials = Record<'pcb' | 'edge' | 'pad' | 'metal' | 'black' | 'shell' | 'bonnet' | 'imu' | 'trace', THREE.MeshStandardMaterial>
type BoardMesh = THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial | THREE.MeshStandardMaterial[]>

export interface ElectronicsBoardPins {
  gpio: Record<number, Point>
  imu: Record<'vin' | 'ground' | 'sda' | 'scl', Point>
}

/**
 * Electrical layout models, in mm, component faces toward -Z for the wiring overview.
 * Pi and bonnet dimensions/connector boxes reuse mico_robot.py::pi3a_bonnet_shapes,
 * which records the makers' mechanical drawings and Adafruit board-file sources.
 * The IMU outline, holes, chip and QT sockets follow the existing official 4754 STEP
 * dimensions recorded in that same CAD source. These are schematic representations,
 * not replacement CAD or robot mounting poses; all three remain independent parts.
 */
export function addElectronicsBoards(
  materials: Materials,
  add: (mesh: BoardMesh, id: 'pi' | 'bonnet' | 'imu') => void,
): ElectronicsBoardPins {
  const { pcb, edge, pad, metal, black, shell, bonnet, imu, trace } = materials

  function box(id: 'pi' | 'bonnet' | 'imu', size: Point, center: Point, material: THREE.MeshStandardMaterial) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material)
    mesh.position.set(...center)
    add(mesh, id)
    return mesh
  }
  function board(id: 'pi' | 'bonnet' | 'imu', width: number, height: number, corner: Point, thickness: number, holes: [number, number][], holeRadius: number, material: THREE.MeshStandardMaterial) {
    const r = id === 'imu' ? 1.3 : 3
    const shape = new THREE.Shape()
    shape.moveTo(r, 0)
    shape.lineTo(width - r, 0); shape.quadraticCurveTo(width, 0, width, r)
    shape.lineTo(width, height - r); shape.quadraticCurveTo(width, height, width - r, height)
    shape.lineTo(r, height); shape.quadraticCurveTo(0, height, 0, height - r)
    shape.lineTo(0, r); shape.quadraticCurveTo(0, 0, r, 0)
    for (const [x, y] of holes) {
      const hole = new THREE.Path(); hole.absarc(x, y, holeRadius, 0, Math.PI * 2, true)
      shape.holes.push(hole)
    }
    const geometry = new THREE.ExtrudeGeometry(shape, { depth: thickness, bevelEnabled: false, curveSegments: 12 })
    geometry.translate(corner[0], corner[1], corner[2] - thickness)
    add(new THREE.Mesh(geometry, [material, edge]), id)
    const rings = new THREE.InstancedMesh(new THREE.RingGeometry(holeRadius, holeRadius + .7, 24), pad, holes.length)
    const matrix = new THREE.Matrix4()
    holes.forEach(([x, y], index) => { matrix.makeTranslation(corner[0] + x, corner[1] + y, corner[2] - thickness - .025); rings.setMatrixAt(index, matrix) })
    add(rings, id)
  }
  function holes(id: 'bonnet' | 'imu', points: Point[], outer = .85, inner = .45) {
    const geometry = new THREE.RingGeometry(inner, outer, 12)
    const material = pad.clone(); material.side = THREE.DoubleSide
    const rings = new THREE.InstancedMesh(geometry, material, points.length)
    const centers = new THREE.InstancedMesh(new THREE.CircleGeometry(inner, 12), black, points.length)
    const matrix = new THREE.Matrix4()
    points.forEach((point, index) => {
      matrix.makeRotationY(Math.PI); matrix.setPosition(...point)
      rings.setMatrixAt(index, matrix)
      matrix.elements[14] += .015
      centers.setMatrixAt(index, matrix)
    })
    add(rings, id); add(centers, id)
  }

  const piCorner: Point = [84, -4, 0]
  const piHoles: [number, number][] = [[3.5, 3.5], [61.5, 3.5], [3.5, 52.5], [61.5, 52.5]]
  board('pi', 65, 56, piCorner, 1.4, piHoles, 1.375, pcb)
  // Same connector extents as the existing Pi 3 A+ drawing-based CAD.
  const piBox = (min: Point, max: Point, material: THREE.MeshStandardMaterial) => box('pi',
    [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
    [piCorner[0] + (min[0] + max[0]) / 2, piCorner[1] + (min[1] + max[1]) / 2, -(min[2] + max[2]) / 2], material)
  piBox([-2.5, 22, -1.5], [12, 34, 0], metal) // microSD below the PCB
  piBox([6.8, -1.5, 1.4], [14.8, 4.4, 4.4], metal) // micro-USB
  piBox([24.4, -1.2, 1.4], [39.4, 10.8, 7.9], metal) // HDMI
  piBox([43.4, .5, 1.4], [46.4, 23.3, 6.9], shell) // CSI
  piBox([50, 0, 1.4], [57, 13, 7.4], black) // audio
  piBox([2.2, 16.2, 1.4], [5.6, 39.6, 6.9], shell) // DSI
  piBox([52.8, 24.8, 1.4], [67.6, 38.3, 8.4], metal) // USB-A
  piBox([54, 27.1, 2.6], [67.7, 36, 7], black) // visible USB socket opening
  piBox([19.7, 24.6, 1.4], [33.8, 38.8, 2.6], black) // SoC under the bonnet
  piBox([7.1, 49.96, 1.4], [57.9, 55.04, 3.9], black) // GPIO header base
  // A few visible passive packages are illustrative; no substitute for mechanical CAD.
  for (const [x, y, w, h] of [[20, 15, 4, 5], [12, 14, 3, 4], [42, 35, 5, 5], [45, 42, 4, 3]]) {
    piBox([x, y, 1.4], [x + w, y + h, 2.2], black)
  }

  const bonnetCorner: Point = [84, 22, -12.4]
  const bonnetHoles: [number, number][] = [[3.5, 3.5], [61.5, 3.5], [3.5, 26.5], [61.5, 26.5]]
  board('bonnet', 65, 30, bonnetCorner, 1.5, bonnetHoles, 1.4, bonnet)
  box('bonnet', [50.8, 5.08, 8.5], [116.5, 48.5, -8.15], black)
  const gpio: Record<number, Point> = {}
  const gpioRings: Point[] = []
  const pinGeometry = new THREE.BoxGeometry(.6, .6, 10)
  const pins = new THREE.InstancedMesh(pinGeometry, metal, 40)
  const matrix = new THREE.Matrix4()
  for (let column = 0;column < 20;column++) for (let row = 0;row < 2;row++) {
    const number = column * 2 + row + 1
    const x = 84 + 8.37 + column * 2.54, y = -4 + 51.23 + row * 2.54
    gpio[number] = [x, y, -14.18]
    gpioRings.push([x, y, -13.93])
    matrix.makeTranslation(x, y, -8.9); pins.setMatrixAt(number - 1, matrix)
  }
  add(pins, 'bonnet')
  holes('bonnet', gpioRings)
  const prototype: Point[] = []
  for (let column = 0;column < 20;column++) for (let row = 0;row < 7;row++) {
    prototype.push([92.37 + column * 2.54, 25 + row * 2.54, -13.93])
  }
  holes('bonnet', prototype, .75, .4)
  // Quiet copper groups make this visibly a prototyping board, distinct from the Pi.
  for (let column = 0;column < 20;column++) {
    box('bonnet', [.25, 10.16, .025], [92.37 + column * 2.54, 33.89, -13.94], trace)
  }
  for (const y of [23.4, 42.3, 44.2]) box('bonnet', [51, .25, .025], [116.5, y, -13.94], trace)
  // Pin-one marker on the visible face, aligned with the real 40-pin header.
  box('bonnet', [1.15, 1.15, .08], [89.9, 47.23, -13.97], black)

  // BNO085 as installed in the current CAD: 22.86 across, 25.4 tall, QT socket up.
  const imuCorner: Point = [64.57, -54.7, 0]
  const imuHoles: [number, number][] = [[2.54, 2.54], [20.32, 2.54], [2.54, 22.86], [20.32, 22.86]]
  board('imu', 22.86, 25.4, imuCorner, 1.57, imuHoles, 1.25, imu)
  box('imu', [5.2, 3.8, 1.05], [75.23, -42, -2.1], black)
  box('imu', [3.1, 2.1, .7], [70, -42, -1.92], black)
  for (const y of [-30.4, -53.6]) {
    box('imu', [6.2, 4, 2.95], [76, y, -3.045], shell)
    box('imu', [4.6, .5, 1.75], [76, y + (y > -40 ? 2.05 : -2.05), -3.15], black)
  }
  const imuPads: Point[] = []
  for (const x of [66.4, 85.6]) for (let row = 0;row < 6;row++) imuPads.push([x, -48.35 + row * 2.54, -1.6])
  holes('imu', imuPads)
  for (const [x, y] of [[80, -38], [82, -41], [70, -46], [79, -46]]) box('imu', [1, 2, .55], [x, y, -1.85], metal)
  return {
    gpio,
    imu: { ground: [74.5, -27.8, -3.15], vin: [75.5, -27.8, -3.15], sda: [76.5, -27.8, -3.15], scl: [77.5, -27.8, -3.15] },
  }
}
