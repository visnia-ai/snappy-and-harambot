import * as THREE from 'three'
import type { PerfboardAssembly } from '../types'

/*
 * The boards round a hub layout (its `assembly`, electronics.json's perfboard.assembly), drawn by perfboardLayout.ts
 * beside the hub in the view's frame (mm; the hub's centre at the origin, x along its columns, y along its rows, z up):
 * the Pi, the bonnet on it with its headers, the bus adapter, the UBEC, the XT30 pair, and the cables between them
 * and the hub's leads and splices. Placement is schematic (as Harambot's view), not the robot's.
 *
 * Sources:
 * - Pi 3 A+: board 65 x 56, holes and connector boxes as robots/harambot-v1.1/mico_robot.py pi3a_bonnet_shapes records
 *   them from Raspberry Pi's mechanical drawing.
 * - Perma Proto Bonnet Mini (Adafruit 3203): every hole and which ones its copper joins, from Adafruit's board file
 *   (github.com/adafruit/Adafruit-Perma-Proto-Bonnet-PCB, read 2026-10-29): 19 upper and 19 lower strips of 3 holes,
 *   a 5 V rail (8 holes) and a 3.3 V rail (13) on one row, a GND rail (21) under it, 25 single breakout pads (one per
 *   GPIO line), 20 unconnected holes at the two short edges; 11 mm over the Pi on its 2 x 20 socket.
 * - Bus Servo Adapter (A): Waveshare's STEP (robots/crab-hd1910-hang/vendor/waveshare): board 42 x 33, its DC jack,
 *   screw terminal and USB-C on one long edge, two servo sockets and a 3-pin UART header on the other, the 2 x 3 mode
 *   jumper between. The order of the pins on its UART header and servo sockets is not in the model; DC+ and DC− on its
 *   screw terminal as printed beside it (the user's photo, 2026-10-30).
 * - UBEC: 43 x 17 x 7 (the listing), input leads at one end, the output lead through a ferrite ring to a 3-way JR plug.
 * - XT30: about 10 x 5 x 8 a half (estimate).
 * - IMU: Adafruit's BNO085 board (4754), from Adafruit's STEP (robots/crab-hd1910-hang/vendor/adafruit): 25.4 x 22.86 x
 *   1.57, two rows of 6 pins 17.78 apart (VIN 3Vo GND SCL SDA INT / BT P0 P1 RST DI CS, from Adafruit's board file), its
 *   two STEMMA QT sockets 2.96 tall at the short ends; soldered on the bonnet by its pins.
 * - Microphones: Adafruit's ICS-43434 board (6049), from Adafruit's STEP: 16.51 x 12.7 x 1.5, bottom ported, one row of
 *   6 pins (VDD GND BCLK DATA WS SEL, Adafruit's board file; SEL pulled to GND through 47 k on the board: left).
 * Right-angle 2.54 mm headers on the bonnet: the dome leaves 6-9 mm over it (the crab's CAD), no room for a plug
 * standing up. Wire diameters are estimates.
 */

type Point3 = [number, number, number]
type Value = { id: string; related: Set<string>; optional?: boolean }
export interface AssemblyKit {
  item(id: string, name: string, detail: string, type: 'board' | 'port' | 'cable' | 'component', net?: string | null): Value
  box(x0: number, x1: number, y0: number, y1: number, z0: number, z1: number, m: THREE.Material, value: Value | null): THREE.Mesh
  tube(points: Point3[], radius: number, m: THREE.Material, value: Value | null, smooth?: boolean): THREE.Mesh
  cylinder(radius: number, length: number, at: Point3, axis: 'x' | 'y' | 'z', m: THREE.Material, value: Value | null, sides?: number): THREE.Mesh
  attach(mesh: THREE.Mesh, value: Value | null): THREE.Mesh
  label(text: string, position: Point3, id: string | null, quiet?: boolean): void
  material(css: string, properties?: THREE.MeshStandardMaterialParameters): THREE.MeshStandardMaterial
  netMat(net: string | null): THREE.MeshStandardMaterial
  netName(net: string | null): string
  mats: Record<'solder' | 'pad' | 'shell' | 'steel' | 'board' | 'edge', THREE.MeshStandardMaterial>
}
/** Where a cable can start or end: a point and the way a wire leaves it. */
export interface Port { at: Point3; dir: Point3; owner: string }

const awgDia = (awg: number) => 0.127 * Math.pow(92, (36 - awg) / 39)
const insulated = (awg?: number) => (awg ? (awgDia(awg) + 0.7) / 2 : 0.6)

// ---------------------------------------------------------------------------------- the bonnet's holes, its frame
// x along its long side from the edge by the 2 x 20 header's pin 1, y up to the header's edge (0..65, 0..30)
const STRIP_X = (k: number) => 9.65 + 2.54 * (k - 1) // strips 1..19
const RAIL_X = (j: number) => 7.11 + 2.54 * (j - 1) // rail holes 1..21: 5 V 1..8, 3.3 V 9..21, GND 1..21
const C_X = (n: number) => 2.03 + 2.54 * (n - 1) // breakout pads 1..25
const A_Y = [18.97, 16.43, 13.89], B_Y = [6.27, 3.73, 1.19], C_Y = 22.15, V_Y = 11.35, G_Y = 8.81
const BREAKOUT = ['SDA', 'SCL', 'TXD', 'RXD', 'GPIO4', 'GPIO17', 'GPIO18', 'GPIO27', 'GPIO22', 'GPIO23', 'GPIO24', 'GPIO25',
  'MOSI', 'MISO', 'SCLK', 'CE0', 'CE1', 'GPIO5', 'GPIO6', 'GPIO12', 'GPIO13', 'GPIO16', 'GPIO19', 'GPIO20', 'GPIO21']
const PI_PIN: Record<string, number> = { SDA: 3, SCL: 5, TXD: 8, RXD: 10, GPIO4: 7, GPIO17: 11, GPIO18: 12, GPIO27: 13,
  GPIO22: 15, GPIO23: 16, GPIO24: 18, GPIO25: 22, MOSI: 19, MISO: 21, SCLK: 23, CE0: 24, CE1: 26, GPIO5: 29, GPIO6: 31,
  GPIO12: 32, GPIO13: 33, GPIO16: 36, GPIO19: 35, GPIO20: 38, GPIO21: 40 }

/** A bonnet hole by name: C1..C25 (or by its line, e.g. TXD), A1.1..A19.3 and B1.1..B19.3 (.1 the hole nearest the
 * header), 5V.1..8, 3V3.1..13, GND.1..21 (from pin 1's end), L1..L10 and R1..R10 (the edges' loose holes). */
export function bonnetHole(name: string): [number, number] | null {
  let m = /^C(\d+)$/.exec(name)
  if (m) return C_X(+m[1]) <= 63 ? [C_X(+m[1]), C_Y] : null
  if (BREAKOUT.includes(name)) return [C_X(BREAKOUT.indexOf(name) + 1), C_Y]
  if ((m = /^([AB])(\d+)\.([123])$/.exec(name)) && +m[2] >= 1 && +m[2] <= 19) return [STRIP_X(+m[2]), (m[1] === 'A' ? A_Y : B_Y)[+m[3] - 1]]
  if ((m = /^5V\.(\d+)$/.exec(name)) && +m[1] >= 1 && +m[1] <= 8) return [RAIL_X(+m[1]), V_Y]
  if ((m = /^3V3\.(\d+)$/.exec(name)) && +m[1] >= 1 && +m[1] <= 13) return [RAIL_X(+m[1] + 8), V_Y]
  if ((m = /^GND\.(\d+)$/.exec(name)) && +m[1] >= 1 && +m[1] <= 21) return [RAIL_X(+m[1]), G_Y]
  if ((m = /^([LR])(\d+)$/.exec(name)) && +m[2] >= 1 && +m[2] <= 10) {
    const i = +m[2] - 1
    return [m[1] === 'L' ? (i % 2 ? 4.57 : 2.03) : (i % 2 ? 60.45 : 62.99), G_Y + 2.54 * Math.floor(i / 2)]
  }
  // the 2 x 20 socket's joints on top, S1..S40 by the Pi pin each takes (odd pins on the inner row)
  if ((m = /^S(\d+)$/.exec(name)) && +m[1] >= 1 && +m[1] <= 40) return [8.37 + 2.54 * Math.floor((+m[1] - 1) / 2), +m[1] % 2 ? 25.24 : 27.78]
  return null
}
const HOLE_NAMES = [
  ...BREAKOUT.map((_, i) => `C${i + 1}`),
  ...['A', 'B'].flatMap((s) => Array.from({ length: 19 }, (_, k) => [1, 2, 3].map((i) => `${s}${k + 1}.${i}`)).flat()),
  ...Array.from({ length: 8 }, (_, j) => `5V.${j + 1}`), ...Array.from({ length: 13 }, (_, j) => `3V3.${j + 1}`),
  ...Array.from({ length: 21 }, (_, j) => `GND.${j + 1}`), ...['L', 'R'].flatMap((s) => Array.from({ length: 10 }, (_, i) => `${s}${i + 1}`)),
]
/** The bonnet hole at a point, if one is there. */
function bonnetHoleAt(x: number, y: number) {
  return HOLE_NAMES.find((n) => { const h = bonnetHole(n)!; return Math.hypot(h[0] - x, h[1] - y) < 0.3 }) ?? null
}
/** What the bonnet's copper joins a hole to. */
function bonnetNet(name: string) {
  if (/^C\d+$/.test(name)) { const s = BREAKOUT[+name.slice(1) - 1]; return `${s} (Pi pin ${PI_PIN[s]})` }
  if (BREAKOUT.includes(name)) return `${name} (Pi pin ${PI_PIN[name]})`
  if (/^[AB]\d+\./.test(name)) return `strip ${name.split('.')[0]}`
  if (name.startsWith('5V')) return 'the 5 V rail (Pi pins 2, 4)'
  if (name.startsWith('3V3')) return 'the 3.3 V rail (Pi pins 1, 17)'
  if (name.startsWith('GND')) return 'the GND rail'
  if (/^S\d+$/.test(name)) return `the socket's joint for Pi pin ${name.slice(1)}`
  return 'a loose hole, joined to nothing'
}

export function buildAssembly(kit: AssemblyKit, spec: PerfboardAssembly, ports: Map<string, Port>) {
  const { box, tube, cylinder, attach, label, item, mats } = kit
  const black = kit.material('--hp-black', { roughness: 0.6 })
  const gold = mats.pad
  const piBoard = kit.material('--hp-board', { roughness: 0.75 })
  const bonnetBoard = kit.material('--hp-bonnet', { roughness: 0.8 })
  const trace = kit.material('--hp-gold', { metalness: 0.6, roughness: 0.45 })
  const blue = kit.material('#2e5f9e', { roughness: 0.7 })
  const green = kit.material('#2f8f5b', { roughness: 0.6 })
  const shrink = kit.material('--hp-shrink', { roughness: 0.9 })
  const yellow = kit.material('--hp-xt', { roughness: 0.6 })
  const ferrite = kit.material('#4c6f4f', { roughness: 0.5, metalness: 0.2 })
  const silkRed = kit.material('--hp-red', { roughness: 0.8 })
  const silkBlue = kit.material('--hp-sda', { roughness: 0.8 })
  // what is not in this build (the eyes, the amplifier, the camera): its materials see-through
  const ghosts = new Map<THREE.Material, THREE.Material>()
  const ghost = (m: THREE.Material, later?: boolean) => {
    if (!later) return m
    let g = ghosts.get(m)
    if (!g) { g = m.clone(); g.transparent = true; g.opacity = 0.32; g.depthWrite = false; ghosts.set(m, g) }
    return g
  }
  const LATER = ' (later)'

  type Frame = (x: number, y: number, z: number) => Point3
  /** A part's frame: its own x, y (mm) turned by rot (degrees, about z) and moved to at. */
  const frame = (at: Point3, rot = 0): Frame => {
    const a = (rot * Math.PI) / 180, c = Math.round(Math.cos(a)), s = Math.round(Math.sin(a))
    return (x, y, z) => [at[0] + c * x - s * y, at[1] + s * x + c * y, at[2] + z]
  }
  const turn = (rot: number, [x, y, z]: Point3): Point3 => {
    const a = (rot * Math.PI) / 180, c = Math.round(Math.cos(a)), s = Math.round(Math.sin(a))
    return [c * x - s * y, s * x + c * y, z]
  }
  /** An axis-aligned box given in a part's frame (turned in 90 degree steps). */
  const fbox = (f: Frame, x0: number, x1: number, y0: number, y1: number, z0: number, z1: number, m: THREE.Material, v: Value | null) => {
    const a = f(x0, y0, z0), b = f(x1, y1, z1)
    return box(Math.min(a[0], b[0]), Math.max(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[1], b[1]), a[2], b[2], m, v)
  }
  function plate(f: Frame, w: number, h: number, t: number, holes: [number, number, number][], r: number, m: THREE.Material, v: Value) {
    const shape = new THREE.Shape()
    shape.moveTo(r, 0); shape.lineTo(w - r, 0); shape.absarc(w - r, r, r, -Math.PI / 2, 0, false)
    shape.lineTo(w, h - r); shape.absarc(w - r, h - r, r, 0, Math.PI / 2, false)
    shape.lineTo(r, h); shape.absarc(r, h - r, r, Math.PI / 2, Math.PI, false)
    shape.lineTo(0, r); shape.absarc(r, r, r, Math.PI, Math.PI * 1.5, false)
    for (const [x, y, d] of holes) { const p = new THREE.Path(); p.absarc(x, y, d / 2, 0, Math.PI * 2, true); shape.holes.push(p) }
    const g = new THREE.ExtrudeGeometry(shape, { depth: t, bevelEnabled: false, curveSegments: 8 })
    const mesh = new THREE.Mesh(g, [m, mats.edge])
    const o = f(0, 0, 0), ex = f(1, 0, 0), ey = f(0, 1, 0)
    mesh.matrixAutoUpdate = false
    mesh.matrix.set(ex[0] - o[0], ey[0] - o[0], 0, o[0], ex[1] - o[1], ey[1] - o[1], 0, o[1], 0, 0, 1, o[2], 0, 0, 0, 1)
    return attach(mesh, v)
  }
  function rings(f: Frame, pts: [number, number][], z: number, inner: number, outer: number, v: Value | null = null) {
    const mesh = new THREE.InstancedMesh(new THREE.RingGeometry(inner, outer, 14), gold, pts.length)
    const m = new THREE.Matrix4()
    pts.forEach(([x, y], i) => { m.makeTranslation(...f(x, y, z)); mesh.setMatrixAt(i, m) })
    attach(mesh as unknown as THREE.Mesh, v)
  }

  const parts = new Map(spec.parts.map((p) => [p.id, p]))
  const BONNET_Z = 1.4 + 2.5 + 8.5 // the bonnet's underside over the Pi's: its board, the header's base, the socket
  /** The bonnet's frame (its holes' x, y; z up from its underside), on the Pi it names or where it is placed. */
  const bonnetFrame = (b: (typeof spec.parts)[number]): Frame => {
    const pi = b.on ? parts.get(b.on) : undefined
    const base = pi ? frame(pi.at ?? [0, 0, 0], pi.rot) : frame(b.at ?? [0, 0, 0], b.rot)
    return (x, y, z) => base(x, y + 26, z + BONNET_Z)
  }
  /** An item not fitted yet: half opacity, from perfboardLayout's inspect(). */
  const optional = <T extends Value>(v: T, on?: boolean) => { if (on) v.optional = true; return v }
  for (const p of spec.parts) {
    if (p.kind === 'pi3a') {
      // ---------------------------------------------------------------- Raspberry Pi 3 A+
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const v = item(p.id, p.name ?? 'Raspberry Pi 3 A+', 'Board 65 x 56 x 1.4 mm, holes 58 x 49; connectors as boxes, from Raspberry Pi\'s drawing (as Harambot\'s). Its 40-pin header carries the bonnet; nothing is soldered to its pins.', 'board')
      plate(f, 65, 56, 1.4, [[3.5, 3.5, 2.75], [61.5, 3.5, 2.75], [3.5, 52.5, 2.75], [61.5, 52.5, 2.75]], 3, piBoard, v)
      const T = 1.4
      for (const [x0, x1, y0, y1, z0, z1, m] of [
        [-2.5, 12, 22, 34, -1.5, 0, mats.steel], [6.8, 14.8, -1.5, 4.4, T, T + 3], [24.4, 39.4, -1.2, 10.8, T, T + 6.5],
        [43.4, 46.4, 0.5, 23.3, T, T + 5.5, mats.shell], [50, 57, 0, 13, T, T + 6, black], [2.2, 5.6, 16.2, 39.6, T, T + 5.5, mats.shell],
        [52.8, 67.6, 24.8, 38.3, T, T + 7], [19.7, 33.8, 24.6, 38.8, T, T + 1.2, black], [7.1, 57.9, 49.96, 55.04, T, T + 2.5, black],
      ] as [number, number, number, number, number, number, THREE.Material?][]) fbox(f, x0, x1, y0, y1, z0, z1, m ?? mats.steel, v)
      ports.set(`${p.id}:csi`, { at: f(44.9, 11.9, T + 5.5), dir: [0, 0, 1], owner: p.id }) // its camera connector's slot
      label(p.name ?? 'Raspberry Pi 3 A+', f(32.5, -8, 0), p.id)
    } else if (p.kind === 'perma_proto_bonnet_mini') {
      // ---------------------------------------------------------------- the bonnet, on the Pi's header
      const pi = p.on ? parts.get(p.on) : undefined
      const base = pi ? frame(pi.at ?? [0, 0, 0], pi.rot) : frame(p.at ?? [0, 0, 0], p.rot)
      const f = bonnetFrame(p)
      const T = 1.6
      const v = item(p.id, p.name ?? 'Perma Proto Bonnet Mini', p.detail ?? 'Adafruit 3203, 65 x 30 mm, on the Pi\'s header by its 2 x 20 socket (soldered to the bonnet; the Pi\'s pins only plug into it) and 2 M2.5 x 11 standoffs. Its copper, from Adafruit\'s board file, joins every Pi pin to a place on it: the 5 V, 3.3 V and GND rails and 25 GPIO pads (pick them in the Boards menu); its 3-hole strips join only their own holes. A header soldered into a pad or rail needs no wire; a part in the strips needs a link (an insulated wire on the underside, or a bare bridge between neighbouring holes).', 'board')
      // what its copper joins, each its own item so it can be picked and lit
      const pads = item(`${p.id}:pads`, 'Bonnet · GPIO pads, one Pi pin each', `Built into the bonnet: 25 single pads in a row below the 2 x 20 socket, each wired by its copper to one Pi pin: ${BREAKOUT.map((s) => `${s.replace('GPIO', 'GPIO ')} pin ${PI_PIN[s]}`).join(', ')} (no pad for GPIO 26). A header soldered straight into a pad (J2) needs no wire.`, 'board')
      const rail5 = item(`${p.id}:5V`, 'Bonnet · 5 V rail, Pi pins 2 and 4', 'Built into the bonnet: 8 holes joined by its copper to the Pi\'s 5 V pins 2 and 4, through a 0.4 mm trace (about 1 A at a 10 C rise, IPC-2221 estimate). The UBEC feeds it through J1.', 'board', '5V')
      const rail3 = item(`${p.id}:3V3`, 'Bonnet · 3.3 V rail, Pi pins 1 and 17', 'Built into the bonnet: 13 holes on the same row as the 5 V rail, past a gap, joined to the Pi\'s 3.3 V pins 1 and 17. The IMU and the microphones take their 3.3 V from it.', 'board', '3V3')
      const railG = item(`${p.id}:GND`, 'Bonnet · GND rail, every Pi GND pin', 'Built into the bonnet: 21 holes joined to the Pi\'s ground pins (6, 9, 14, 20, 25, 30, 34, 39).', 'board', '-')
      const strips = item(`${p.id}:strips`, 'Bonnet · 3-hole strips, joined to nothing', 'Built into the bonnet: 19 strips above the rails and 19 below, each joining its own 3 holes and nothing else. A part soldered in a strip (the IMU, J6) reaches the Pi only through a link from another hole of that strip.', 'board')
      for (const q of [pads, rail5, rail3, railG, strips]) q.related.add(p.id)
      const holes: [number, number, number][] = []
      const named: [number, number, number][] = [] // x, y, drill
      for (let n = 1; n <= 25; n++) named.push([C_X(n), C_Y, 1.0])
      for (let k = 1; k <= 19; k++) for (const y of [...A_Y, ...B_Y]) named.push([STRIP_X(k), y, 1.2])
      for (let j = 1; j <= 21; j++) { named.push([RAIL_X(j), G_Y, 1.2]); if (j <= 21) named.push([RAIL_X(j), V_Y, 1.2]) }
      for (let i = 1; i <= 10; i++) for (const s of ['L', 'R']) { const h = bonnetHole(`${s}${i}`)!; named.push([h[0], h[1], 1.1]) }
      const header: [number, number][] = []
      for (let c = 0; c < 20; c++) for (const y of [25.24, 27.78]) header.push([8.37 + 2.54 * c, y])
      holes.push(...named, ...header.map(([x, y]) => [x, y, 0.9] as [number, number, number]))
      holes.push([3.5, 3.51, 2.8], [3.5, 26.51, 2.8], [61.5, 26.51, 2.8], [61.5, 3.51, 2.8])
      plate(f, 65, 30, T, holes, 3, bonnetBoard, v)
      const padPts = named.slice(0, 25).map(([x, y]) => [x, y] as [number, number])
      for (const z of [-0.01, T + 0.01]) {
        rings(f, [...named.slice(25).map(([x, y]) => [x, y] as [number, number]), ...header], z, 0.5, 0.92)
        rings(f, padPts, z, 0.5, 0.92, pads)
      }
      // its copper underneath: the strips' links and the rails, as the board file draws them
      for (let k = 1; k <= 19; k++) for (const ys of [A_Y, B_Y]) fbox(f, STRIP_X(k) - 0.3, STRIP_X(k) + 0.3, Math.min(...ys), Math.max(...ys), -0.04, -0.01, trace, strips)
      fbox(f, RAIL_X(1), RAIL_X(8), V_Y - 0.4, V_Y + 0.4, -0.04, -0.01, trace, rail5)
      fbox(f, RAIL_X(9), RAIL_X(21), V_Y - 0.4, V_Y + 0.4, -0.04, -0.01, trace, rail3)
      fbox(f, RAIL_X(1), RAIL_X(21), G_Y - 0.4, G_Y + 0.4, -0.04, -0.01, trace, railG)
      // the rails marked on top (red the power rails, blue ground), so they can be seen and picked from above
      for (let j = 1; j < 21; j++) {
        if (j !== 8) fbox(f, RAIL_X(j) + 0.95, RAIL_X(j + 1) - 0.95, V_Y - 0.12, V_Y + 0.12, T + 0.01, T + 0.03, silkRed, j < 8 ? rail5 : rail3)
        fbox(f, RAIL_X(j) + 0.95, RAIL_X(j + 1) - 0.95, G_Y - 0.12, G_Y + 0.12, T + 0.01, T + 0.03, silkBlue, railG)
      }
      // the 2 x 20 socket under it, its pins' joints on top, the standoffs
      fbox(f, 7.1, 57.9, 23.97, 29.05, -8.5, 0, black, v)
      for (const [x, y] of header) cylinder(0.55, 0.6, f(x, y, T + 0.3), 'z', mats.solder, v, 8)
      const carrier = p.support === 'harambot-carrier'
      const postMat = carrier ? kit.material('#55585f', { roughness: 0.8 }) : mats.steel
      for (const x of [3.5, 61.5]) cylinder(carrier ? 3 : 2.5, 11, base(x, 52.5, 1.4 + 5.5), 'z', postMat, v, carrier ? 24 : 6)
      label(p.name ?? 'Perma Proto Bonnet Mini', f(32.5, -4, T), p.id)
      // ---- its headers: right-angle 2.54 mm, the plug lying on the board
      for (const h of p.headers ?? []) {
        const at = h.pins.map((n) => bonnetHole(n))
        if (at.some((q) => !q)) continue
        const pts = at as [number, number][]
        const d: Point3 = { '+x': [1, 0, 0], '-x': [-1, 0, 0], '+y': [0, 1, 0], '-y': [0, -1, 0] }[h.toward] as Point3
        const across: [number, number] = [-d[1], d[0]]
        const id = `${p.id}:${h.id}`
        const pinText = h.pins.map((n, i) => `${i + 1} in ${n} (${bonnetNet(n)})`).join(', ')
        const hv = optional(item(id, `${h.id} · ${h.name}${h.later ? LATER : ''}`, `Right-angle 2.54 mm header, ${h.pins.length} pin${h.pins.length > 1 ? 's' : ''}: ${pinText}. ${h.plug === 'jr' ? 'The JR plug\'s empty third way overhangs it.' : 'A Dupont housing lies on its pins.'}${h.note ? ` ${h.note}` : ''}`, 'port'), h.optional)
        hv.related.add(p.id)
        const lo = Math.min(...pts.map((q) => q[0] * across[0] + q[1] * across[1])) - 1.27
        const hi = Math.max(...pts.map((q) => q[0] * across[0] + q[1] * across[1])) + 1.27
        const along0 = pts[0][0] * d[0] + pts[0][1] * d[1]
        const pt = (a: number, c: number, z: number) => f(d[0] * a + across[0] * c, d[1] * a + across[1] * c, z)
        const hb = (a0: number, a1: number, c0: number, c1: number, z0: number, z1: number, m: THREE.Material) => {
          const p0 = pt(a0, c0, z0), p1 = pt(a1, c1, z1)
          box(Math.min(p0[0], p1[0]), Math.max(p0[0], p1[0]), Math.min(p0[1], p1[1]), Math.max(p0[1], p1[1]), p0[2], p1[2], m, hv)
        }
        hb(along0 + 1.0, along0 + 3.5, lo, hi, T, T + 2.5, ghost(black, h.later)) // the header's plastic, beside its holes
        const zp = T + 1.27
        const plugLen = 14
        // a plug with an empty way (the UBEC's JR, no signal wire) overhangs the header beyond its first or last pin
        const cOf = (q: [number, number]) => q[0] * across[0] + q[1] * across[1]
        const beyond = h.empty ? cOf(pts[h.empty === 'first' ? 0 : pts.length - 1]) - cOf(pts[h.empty === 'first' ? pts.length - 1 : 0]) : 0
        const [c0, c1] = beyond < 0 ? [lo - 2.54, hi] : beyond > 0 ? [lo, hi + 2.54] : [lo, hi]
        hb(along0 + 3.6, along0 + 3.6 + plugLen, c0, c1, T + 0.05, T + 2.6, ghost(black, h.later))
        pts.forEach((q, i) => {
          const c = q[0] * across[0] + q[1] * across[1]
          tube([f(q[0], q[1], -1.6), f(q[0], q[1], zp), pt(along0 + 9.5, c, zp)], 0.32, ghost(gold, h.later), hv)
          // the plug's wire leaves its end: a port for the cables
          const end = pt(along0 + 3.6 + plugLen, c, zp)
          ports.set(`${p.id}:${h.id}.${i + 1}`, { at: end, dir: turn(0, d), owner: id })
        })
      }
      // ---- its links: insulated wire laid flat on its underside, each end lap-soldered onto its pad (not through the
      // hole, so a part or a header can sit over it on top); made after the headers and the IMU
      for (const k of p.links ?? []) {
        const a = bonnetHole(k.from), b = bonnetHole(k.to)
        if (!a || !b) continue
        // neighbouring holes: a bare bridge between their pads underneath; further: insulated wire
        const bridge = Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1])) <= 2.64
        const kv = optional(item(`${p.id}:${k.id}`, `${k.name}${k.later ? LATER : ''} · ${k.from} → ${k.to}`, bridge
          ? `A bare bridge between neighbouring pads on the bonnet's underside: ${k.from} (${bonnetNet(k.from)}) to ${k.to} (${bonnetNet(k.to)}).`
          : k.lap
            ? `Insulated wire on the bonnet's underside, from ${k.from} (${bonnetNet(k.from)}) to ${k.to} (${bonnetNet(k.to)}): laid flat, each end stripped and tinned about 1.5 mm and lap-soldered onto its pad, not through the hole (made after the headers and the IMU; a dab of glue or Kapton holds it).`
            : `Insulated wire on the bonnet's underside, from ${k.from} (${bonnetNet(k.from)}) to ${k.to} (${bonnetNet(k.to)}), soldered ${k.under ? 'on the underside too: a header or plug covers these holes on top' : 'on top'}.`,
          'cable', k.net ?? null), k.optional)
        kv.related.add(p.id)
        // where the wire's ends are soldered: lapped onto the pad (k.lap), on the underside (k.under) or on top
        const z = -0.7, low = k.lap || k.under, end = k.lap ? T : k.under ? -0.1 : T + 0.3
        if (bridge) tube([f(a[0], a[1], -0.25), f(b[0], b[1], -0.25)], 0.35, ghost(mats.solder, k.later), kv)
        else tube([f(a[0], a[1], end), f(a[0], a[1], z), f(a[0] + (b[0] - a[0]) * 0.15, a[1] + (b[1] - a[1]) * 0.15, z - 0.2),
          f(b[0] - (b[0] - a[0]) * 0.15, b[1] - (b[1] - a[1]) * 0.15, z - 0.2), f(b[0], b[1], z), f(b[0], b[1], end)], 0.5, ghost(kit.netMat(k.net ?? null), k.later), kv, true)
        for (const q of [a, b]) {
          const bead = new THREE.Mesh(new THREE.SphereGeometry(0.8, 12, 8), ghost(mats.solder, k.later))
          bead.position.set(...f(q[0], q[1], bridge || low ? -0.2 : T + 0.15)); bead.scale.z = 0.5
          attach(bead, kv)
        }
      }
      // ---- its rail holes as ports: a part on its own leads (a capacitor across 5 V and ground) solders straight in
      for (const [rail, count] of [['5V', 8], ['3V3', 13], ['GND', 21]] as const) for (let i = 1; i <= count; i++) {
        const q = bonnetHole(`${rail}.${i}`)!
        ports.set(`${p.id}:${rail}.${i}`, { at: f(q[0], q[1], T + 0.3), dir: [0, 0, 1], owner: p.id })
      }
    } else if (p.kind === 'bno085') {
      // ---------------------------------------------------------------- the IMU, soldered on the bonnet by its 12 pins
      const b = p.on ? parts.get(p.on) : undefined
      const h1 = p.pin1 ? bonnetHole(p.pin1) : null
      if (!b || !h1) continue
      const bf = bonnetFrame(b)
      const T = 1.6, t = 1.57, gap = p.gap ?? 1.0, rot = p.rot ?? 0
      const ROWS: [number, string[]][] = [[2.54, ['VIN', '3Vo', 'GND', 'SCL', 'SDA', 'INT']], [20.32, ['BT', 'P0', 'P1', 'RST', 'DI', 'CS']]]
      const PX = (i: number) => 6.85 + 2.54 * i
      // its own frame (Adafruit's STEP: x along its pin rows, z up from its underside), turned and moved so its first
      // pin (VIN) sits in the hole pin1 names
      const r1 = turn(rot, [PX(0), ROWS[0][0], 0])
      const onBonnet = (x: number, y: number): [number, number] => { const q = turn(rot, [x, y, 0]); return [h1[0] - r1[0] + q[0], h1[1] - r1[1] + q[1]] }
      const f: Frame = (x, y, z) => { const [bx, by] = onBonnet(x, y); return bf(bx, by, T + gap + z) }
      const pins = ROWS.flatMap(([y, names]) => names.map((n, i) => ({ n, x: PX(i), y, hole: bonnetHoleAt(...onBonnet(PX(i), y)) })))
      const linkOf = (hole: string | null) => {
        const strip = hole && /^[AB]\d+\./.test(hole) ? hole.split('.')[0] + '.' : null
        const k = strip ? (b.links ?? []).find((l) => l.from.startsWith(strip) || l.to.startsWith(strip)) : undefined
        if (!k) return 'joined to nothing'
        const far = k.from.startsWith(strip!) ? k.to : k.from
        return `its strip linked to ${far}: ${bonnetNet(far)}`
      }
      const v = item(p.id, p.name ?? 'IMU (BNO085)', `Adafruit BNO085 (4754), from Adafruit's STEP: 25.4 x 22.86 mm, soldered on the bonnet by its 12 pins, ${gap} mm up (${(gap + t + 2.96).toFixed(1)} mm tall over it with its STEMMA QT sockets). Each pin in a strip of its own: ${pins.map((q) => `${q.n} in ${q.hole ?? '?'} (${linkOf(q.hole)})`).join('; ')}. P0 and P1 are pulled low on its board: I2C. Straight header, short ends in the IMU, its plastic left on between the boards: it lifts the IMU over J2's and J4's pins. The links go on after, underneath.`, 'board')
      v.related.add(b.id)
      const imuMat = kit.material('#2b3f5c', { roughness: 0.7 })
      const cream = kit.material('#e6e0cf', { roughness: 0.6 })
      plate(f, 25.4, 22.86, t, [[3.79, 2.54, 2.5], [24.11, 2.54, 2.5], [3.79, 20.32, 2.5], [24.11, 20.32, 2.5], ...pins.map((q) => [q.x, q.y, 1.0] as [number, number, number])], 2.54, imuMat, v)
      fbox(f, 10.1, 15.3, 10.34, 14.14, t, 2.75, black, v) // the BNO085
      for (const [x0, x1] of [[0.06, 5.02], [20.38, 25.34]]) fbox(f, x0, x1, 8.43, 14.43, t, 4.53, cream, v) // STEMMA QT sockets
      // its header's plastic, the spacer it stands on
      if (gap > 1.5) for (const [y] of ROWS) fbox(f, PX(0) - 1.27, PX(5) + 1.27, y - 1.25, y + 1.25, -gap, 0, black, v)
      for (const q of pins) {
        const [bx, by] = onBonnet(q.x, q.y)
        tube([f(q.x, q.y, t + 0.8), bf(bx, by, -1.0)], 0.32, gold, v)
        for (const at of [f(q.x, q.y, t + 0.15), bf(bx, by, -0.2)]) {
          const bead = new THREE.Mesh(new THREE.SphereGeometry(0.75, 12, 8), mats.solder)
          bead.position.set(...at); bead.scale.z = 0.5
          attach(bead, v)
        }
      }
      label(p.name ?? 'IMU', f(12.7, 11.43, 7), p.id)
    } else if (p.kind === 'ics43434') {
      // ---------------------------------------------------------------- a microphone, its leads soldered in its holes
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const MIC_PINS = ['VDD', 'GND', 'BCLK', 'DATA', 'WS', 'SEL'], MX = [2.41, 4.95, 7.49, 10.03, 12.56, 15.11]
      const v = item(p.id, p.name ?? 'Microphone (ICS-43434)', `Adafruit ICS-43434 I2S microphone (6049), from Adafruit's STEP: 16.5 x 12.7 x 1.5 mm, bottom ported, glued behind its port in the face. Its pins (Adafruit's board file): VDD, GND, BCLK, DATA, WS, SEL. ${p.sel === 'high' ? 'SEL joined to VDD by a short wire across its pins: the right channel.' : 'SEL left open: its board pulls it to GND through 47 k, the left channel.'} Its leads soldered into its holes.`, 'board')
      const micMat = kit.material('#2b3f5c', { roughness: 0.7 })
      plate(f, 16.51, 12.7, 1.5, [[3.79, 10.16, 2.5], [15.22, 10.16, 2.5], [8.77, 7.82, 1.02], ...MX.map((x) => [x, 2.54, 1.0] as [number, number, number])], 2.54, micMat, v)
      fbox(f, 7.03, 9.48, 5.46, 8.76, 1.5, 2.53, mats.steel, v) // the microphone's can
      MX.forEach((x, i) => ports.set(`${p.id}:${MIC_PINS[i]}`, { at: f(x, 2.54, 1.5), dir: [0, 0, 1], owner: p.id }))
      if (p.sel === 'high') tube([f(MX[5], 2.54, 1.5), f(MX[5], 2.54, 2.6), f(MX[0], 2.54, 2.6), f(MX[0], 2.54, 1.5)], 0.35, kit.netMat('3V3'), v)
      label(p.name ?? 'Microphone', f(8.25, 6.35, 6), p.id)
    } else if (p.kind === 'waveshare_bus_servo_adapter_a') {
      // ---------------------------------------------------------------- the bus adapter
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const v = item(p.id, p.name ?? 'Bus Servo Adapter (A)', p.detail ?? 'Waveshare\'s, 42 x 33 mm, from its STEP; its jumper on A (UART). The hub\'s + and − on its screw terminal (DC+, DC−: its power net, which only runs its own circuit, as no servo plugs into it); the hub\'s D alone on its servo socket\'s D pin; the Pi\'s UART on its 3-pin header (pin order to check on the board; Waveshare wires RX to RX, TX to TX). Its DC jack and USB-C stay empty: the jack is live.', 'board')
      plate(f, 42, 33, 1.6, [[2.5, 2.5, 2.5], [2.5, 30.5, 2.5], [39.5, 2.5, 2.5], [39.5, 30.5, 2.5]], 1, blue, v)
      const z0 = 1.6
      fbox(f, 5.21, 14.61, -0.51, 13.49, z0, z0 + 11, black, v) // DC jack
      fbox(f, 16.85, 24.85, -0.55, 6.25, z0, z0 + 8.4, green, v) // screw terminal
      // its two ways' wire entries, facing off the edge: DC+ then DC− (as printed beside it, the user's photo 2026-10-30)
      ;[['dc+', 18.85], ['dc-', 22.85]].forEach(([w, x]) =>
        ports.set(`${p.id}:${w}`, { at: f(x as number, -0.55, z0 + 2.5), dir: [0, -1, 0], owner: p.id }))
      fbox(f, 27.32, 36.9, -0.8, 6.73, z0, z0 + 3.3, mats.steel, v) // USB-C
      fbox(f, 33.3, 38.0, 14.8, 22.0, z0, z0 + 2.5, black, v) // mode jumper block
      for (const [x0, x1] of [[5.53, 15.53], [17.47, 27.47]]) fbox(f, x0, x1, 27.84, 32.74, z0, z0 + 5.9, mats.shell, v)
      fbox(f, 29.3, 36.9, 30.15, 32.7, z0, z0 + 2.5, black, v) // UART header's base
      ;[30.57, 33.11, 35.65].forEach((x, i) => {
        tube([f(x, 31.42, z0 - 2.2), f(x, 31.42, z0 + 9)], 0.32, gold, v)
        ports.set(`${p.id}:uart.${i + 1}`, { at: f(x, 31.42, z0 + 9), dir: [0, 0, 1], owner: p.id })
      })
      ;[[8.03, 10.53, 13.03], [19.97, 22.47, 24.97]].forEach((xs, s) => xs.forEach((x, i) => {
        ports.set(`${p.id}:servo${s + 1}.${i + 1}`, { at: f(x, 31.0, z0 + 5.9), dir: [0, 0, 1], owner: p.id })
      }))
      label(p.name ?? 'Bus adapter', f(21, 16, 14), p.id)
    } else if (p.kind === 'bno085') {
      // Chest IMU, in Harambot's rotated PCB orientation; both QT sockets, one harness to the bonnet.
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const v = item(p.id, p.name ?? 'BNO085 IMU', p.detail ?? 'Adafruit BNO085: 3.3 V, GND, SDA and SCL through STEMMA QT.', 'board')
      const pcb = kit.material('--hp-imu', { roughness: 0.7 })
      plate(f, 22.86, 25.4, 1.57, [[2.54, 2.54, 2.5], [20.32, 2.54, 2.5], [2.54, 22.86, 2.5], [20.32, 22.86, 2.5]], 1.3, pcb, v)
      fbox(f, 8.8, 14, 10.8, 14.6, 1.57, 2.62, black, v)
      for (const y of [0, 21.4]) {
        fbox(f, 8.33, 14.53, y, y + 4, 1.57, 4.52, mats.shell, v)
        fbox(f, 9.13, 13.73, y < 1 ? y : y + 3.5, y < 1 ? y + 0.5 : y + 4, 2.2, 3.95, black, v)
      }
      const pads: [number, number][] = []
      for (const x of [1.83, 21.03]) for (let k = 0; k < 6; k++) pads.push([x, 6.35 + k * 2.54])
      rings(f, pads, 1.59, 0.45, 0.85)
      for (const [name, dx] of [['GND', -1.5], ['VIN', -0.5], ['SDA', 0.5], ['SCL', 1.5]] as const) {
        ports.set(`${p.id}:${name}`, { at: f(11.43 + dx, 25.4, 3.1), dir: turn(p.rot ?? 0, [0, 1, 0]), owner: p.id })
      }
      label(p.name ?? 'BNO085 IMU', f(11.43, -6, 0), p.id)
    } else if (p.kind === 'ics43434') {
      // I2S MEMS microphone, Adafruit 6049: board as MIC_HOLES in mico_robot.py records it, its pads along one long edge
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const v = optional(item(p.id, p.name ?? 'ICS-43434 microphone', p.detail ?? 'Adafruit 6049, I2S.', 'board'), p.optional)
      plate(f, 16.51, 12.7, 1.5, [[2.54, 10.16, 2.5], [13.97, 10.16, 2.5]], 1, blue, v)
      fbox(f, 6.6, 9.9, 6.2, 9.4, 1.5, 2.5, mats.steel, v)
      ;['3V', 'GND', 'BCLK', 'DOUT', 'WS', 'SEL'].forEach((name, i) => {
        const x = 1.9 + i * 2.54
        cylinder(0.5, 0.2, f(x, 1.3, 1.6), 'z', gold, v, 10)
        ports.set(`${p.id}:${name}`, { at: f(x, 1.3, 1.6), dir: turn(p.rot ?? 0, [0, 1, 0]), owner: p.id })
      })
      label(p.name ?? 'Microphone', f(8.25, -6, 0), p.id)
    } else if (p.kind === 'max98357') {
      // I2S amp, Adafruit 3006: 19.4 x 17.8 board, input pads on one edge, the speaker's screw terminal on the other
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const v = optional(item(p.id, p.name ?? 'MAX98357 amp', p.detail ?? 'Adafruit 3006, I2S mono class D.', 'board'), p.optional)
      plate(f, 19.4, 17.8, 1.6, [], 1, blue, v)
      fbox(f, 6.2, 13.2, 7.5, 12.5, 1.6, 2.4, black, v)
      fbox(f, 5.5, 13.9, 0, 6.5, 1.6, 8, green, v)
      ;['LRC', 'BCLK', 'DIN', 'GAIN', 'SD', 'GND', 'VIN'].forEach((name, i) => {
        const x = 2.08 + i * 2.54
        cylinder(0.5, 0.2, f(x, 16.3, 1.7), 'z', gold, v, 10)
        ports.set(`${p.id}:${name}`, { at: f(x, 16.3, 1.7), dir: turn(p.rot ?? 0, [0, 1, 0]), owner: p.id })
      })
      for (const [name, x] of [['OUT+', 7.6], ['OUT-', 11.8]] as const) {
        ports.set(`${p.id}:${name}`, { at: f(x, 0, 4), dir: turn(p.rot ?? 0, [0, -1, 0]), owner: p.id })
      }
      label(p.name ?? 'Amp', f(9.7, 23, 0), p.id)
    } else if (p.kind === 'oval_speaker') {
      // Adafruit 3923: 30 x 20 x 5 mm oval, 8 ohm 1 W, on a 2-way 1.25 mm lead
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const v = optional(item(p.id, p.name ?? 'Mini oval speaker', p.detail ?? 'Adafruit 3923, 8 ohm 1 W.', 'component'), p.optional)
      plate(f, 30, 20, 5, [], 10, black, v)
      for (const [name, x] of [['+', 13], ['-', 17]] as const) {
        ports.set(`${p.id}:${name}`, { at: f(x, 20, 2.5), dir: turn(p.rot ?? 0, [0, 1, 0]), owner: p.id })
      }
      label(p.name ?? 'Speaker', f(15, -6, 0), p.id)
    } else if (p.kind === 'imx708') {
      // Camera on the Pi's CSI connector: a 25 x 24 board (Camera Module 3's outline) on its 16 mm ribbon, which rises
      // from the connector beside the bonnet's edge and needs nothing on the bonnet
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const v = optional(item(p.id, p.name ?? 'Camera', p.detail ?? 'IMX708 on the CSI ribbon.', 'board'), p.optional)
      plate(f, 25, 24, 1, [[2, 2, 2.2], [23, 2, 2.2], [2, 14.5, 2.2], [23, 14.5, 2.2]], 1, green, v)
      fbox(f, 8.25, 16.75, 7.75, 16.25, 1, 5, black, v)
      cylinder(3.5, 6, f(12.5, 12, 8), 'z', mats.steel, v)
      const pi = spec.parts.find((q) => q.kind === 'pi3a')
      if (pi) {
        const base = frame(pi.at ?? [0, 0, 0], pi.rot), rv = optional(item(`${p.id}:ribbon`, 'CSI ribbon', 'From the Pi\'s camera connector, which sits 2.7 mm clear of the bonnet\'s edge: no header, link or cut on the bonnet. Shown 16 mm wide; route schematic.', 'cable'), p.optional)
        rv.related.add(p.id); rv.related.add(pi.id)
        const flex = kit.material('#c9862f', { roughness: 0.6 })
        const end = (p.at?.[0] ?? 0) - (pi.at?.[0] ?? 0), zr = 16, y0 = 4, y1 = 20
        fbox(base, 44.75, 45.05, y0, y1, 6.9, zr, flex, rv)
        fbox(base, 44.75, end + 0.3, y0, y1, zr - 0.3, zr, flex, rv)
        fbox(base, end, end + 0.3, y0, y1, 12 + (p.at?.[2] ?? 0) - (pi.at?.[2] ?? 0), zr, flex, rv)
      }
      label(p.name ?? 'Camera', f(12.5, 30, 0), p.id)
    } else if (p.kind === 'capacitor_1000uf') {
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const v = item(p.id, p.name ?? '1000 µF capacitor', p.detail ?? '1000 µF 16 V, 8 × 16 mm, insulated leads across + and ground.', 'component')
      const can = kit.material('#344353', { metalness: 0.15, roughness: 0.5 })
      cylinder(4, 16, f(4, 8, 4), 'y', can, v)
      fbox(f, 7.7, 8.05, 0, 16, 3.5, 4.5, mats.shell, v) // negative stripe
      for (const [name, x] of [['+', 2], ['-', 6]] as const) {
        tube([f(x, 0, 4), f(x, -2, 4)], 0.3, mats.solder, v)
        ports.set(`${p.id}:${name}`, { at: f(x, -2, 4), dir: turn(p.rot ?? 0, [0, -1, 0]), owner: p.id })
      }
      label(p.name ?? '1000 µF', f(4, 20, 4), p.id)
    } else if (p.kind === 'resistor_axial') {
      // ---------------------------------------------------------------- an axial resistor in series with a wire
      // 1/4 W body, 6.3 x 2.3 mm, along the part's x; its bands are schematic, the value is in the name
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const v = item(p.id, p.name ?? 'Resistor', p.detail ?? 'Axial 1/4 W resistor, 6.3 x 2.3 mm, soldered in series with a wire and sleeved.', 'component')
      const along = Math.abs(Math.round(Math.cos(((p.rot ?? 0) * Math.PI) / 180))) === 1 ? 'x' : 'y'
      cylinder(1.15, 6.3, f(3.15, 0, 1.5), along, kit.material('#c8a56e', { roughness: 0.7 }), v, 16)
      for (const x of [1.3, 2.4, 3.5, 5.2]) cylinder(1.2, 0.5, f(x, 0, 1.5), along, x > 5 ? trace : black, v, 16)
      for (const [name, x0, x1, d] of [['a', 0, -3, -1], ['b', 6.3, 9.3, 1]] as const) {
        tube([f(x0, 0, 1.5), f(x1, 0, 1.5)], 0.3, mats.solder, v)
        ports.set(`${p.id}:${name}`, { at: f(x1, 0, 1.5), dir: turn(p.rot ?? 0, [d, 0, 0]), owner: p.id })
      }
      label(p.name ?? 'Resistor', f(3.15, 5, 3), p.id)
    } else if (p.kind === 'ubec') {
      // ---------------------------------------------------------------- the UBEC: body, input end, output lead
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const v = item(p.id, p.name ?? 'UBEC', p.detail ?? 'Hobbywing UBEC 3A (max 5 A), 43 x 17 x 7 mm (the listing), set to 5 V by its blue jumper. Input: its own leads, soldered into the hub (B15, B17). Output: its lead through the ferrite ring to a 3-way JR plug, plugged into the bonnet\'s header J1 (its signal way empty).', 'board')
      fbox(f, 0, 43, -8.5, 8.5, 0, 7, shrink, v)
      fbox(f, 18, 24, -3, 3, 7, 8.2, blue, v) // the voltage jumper
      ports.set(`${p.id}:in+`, { at: f(43, -2.5, 3.5), dir: turn(p.rot ?? 0, [1, 0, 0]), owner: p.id })
      ports.set(`${p.id}:in-`, { at: f(43, 2.5, 3.5), dir: turn(p.rot ?? 0, [1, 0, 0]), owner: p.id })
      ports.set(`${p.id}:out+`, { at: f(0, -1.2, 3.5), dir: turn(p.rot ?? 0, [-1, 0, 0]), owner: p.id })
      ports.set(`${p.id}:out-`, { at: f(0, 1.2, 3.5), dir: turn(p.rot ?? 0, [-1, 0, 0]), owner: p.id })
      label(p.name ?? 'UBEC', f(21.5, 0, 12), p.id)
    } else if (p.kind === 'xt30') {
      // ---------------------------------------------------------------- the XT30 pair: male on the pigtail, female on the pack
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const v = item(p.id, p.name ?? 'XT30 pair', 'The pack lead\'s XT30 female on the robot\'s male pigtail (16 AWG): unplugging it is the off switch. About 10 x 5 x 8 mm a half (estimate).', 'board')
      fbox(f, 0, 8, -5, 5, -2.6, 2.6, yellow, v)
      fbox(f, 8.2, 16, -5, 5, -2.6, 2.6, yellow, v)
      ports.set(`${p.id}:+`, { at: f(0, -2.5, 0), dir: turn(p.rot ?? 0, [-1, 0, 0]), owner: p.id })
      ports.set(`${p.id}:-`, { at: f(0, 2.5, 0), dir: turn(p.rot ?? 0, [-1, 0, 0]), owner: p.id })
      ports.set(`${p.id}:pack+`, { at: f(16, -2.5, 0), dir: turn(p.rot ?? 0, [1, 0, 0]), owner: p.id })
      ports.set(`${p.id}:pack-`, { at: f(16, 2.5, 0), dir: turn(p.rot ?? 0, [1, 0, 0]), owner: p.id })
      label(p.name ?? 'XT30', f(8, 0, 6), p.id)
    } else if (p.kind === 'max98357a') {
      // ---------------------------------------------------------------- the amplifier, off the bonnet by the speaker
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const L = p.later
      const PINS = ['LRC', 'BCLK', 'DIN', 'GAIN', 'SD', 'GND', 'VIN'], PX = [1.27, 3.81, 6.35, 8.89, 11.43, 13.97, 16.51]
      const v = item(p.id, `${p.name ?? 'Amplifier (MAX98357A)'}${L ? LATER : ''}`, 'MAX98357A I2S amplifier (Adafruit 3006 outline), from Adafruit\'s STEP: 17.8 x 19.1 x 1.6 mm, off the bonnet by the speaker (the user, 2026-10-30), on J6\'s harness: BCLK and LRC with the microphones\', DIN on J6\'s way 4, VIN (5 V) on way 5, GND; GAIN and SD left open. Pins LRC BCLK DIN GAIN SD GND VIN (Adafruit\'s order: check the board\'s print). The speaker\'s wires soldered into its terminal\'s holes.', 'board')
      plate(f, 17.78, 19.05, 1.57, [[2.54, 16.51, 2.5], [15.24, 16.51, 2.5], [7.09, 15.49, 1.0], [10.59, 15.49, 1.0], ...PX.map((x) => [x, 2.54, 1.0] as [number, number, number])], 1, ghost(kit.material('#3d6b8f', { roughness: 0.7 }), L), v)
      fbox(f, 6.4, 11.4, 6.5, 11.5, 1.57, 2.57, ghost(black, L), v) // the chip
      PX.forEach((x, i) => ports.set(`${p.id}:${PINS[i]}`, { at: f(x, 2.54, 1.57), dir: [0, 0, 1], owner: p.id }))
      ports.set(`${p.id}:spk+`, { at: f(7.09, 15.49, 1.57), dir: [0, 0, 1], owner: p.id })
      ports.set(`${p.id}:spk-`, { at: f(10.59, 15.49, 1.57), dir: [0, 0, 1], owner: p.id })
      label(`${p.name ?? 'Amplifier'}${L ? LATER : ''}`, f(8.9, 9.5, 8), p.id)
    } else if (p.kind === 'speaker20') {
      // ---------------------------------------------------------------- the 20 mm speaker
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const L = p.later
      const v = item(p.id, `${p.name ?? 'Speaker'}${L ? LATER : ''}`, '20 mm 8 ohm speaker (PUI AS02008MR\'s outline, from its STEP: 20 x 3.1 mm), glued in its cup under the dome\'s grille; its two wires to the amplifier\'s speaker holes.', 'board')
      cylinder(10, 3.1, f(0, 0, 1.55), 'z', ghost(mats.steel, L), v, 32)
      cylinder(6, 0.4, f(0, 0, 3.3), 'z', ghost(black, L), v, 24)
      ports.set(`${p.id}:+`, { at: f(10, 2.5, 1.5), dir: turn(p.rot ?? 0, [1, 0, 0]), owner: p.id })
      ports.set(`${p.id}:-`, { at: f(10, -2.5, 1.5), dir: turn(p.rot ?? 0, [1, 0, 0]), owner: p.id })
      label(`${p.name ?? 'Speaker'}${L ? LATER : ''}`, f(0, 0, 9), p.id)
    } else if (p.kind === 'dualeye') {
      // ---------------------------------------------------------------- the eyes: Waveshare's 0.71in DualEye
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const L = p.later
      const v = item(p.id, `${p.name ?? 'Eyes (DualEye LCD)'}${L ? LATER : ''}`, 'Waveshare 0.71in DualEye LCD, from Waveshare\'s STEP: board 51.1 x 20.1 mm, two 18 mm round screens 31 mm apart, two dia 2.25 holes. On SPI0 through the bonnet\'s J4 (DIN, CLK, CS1, CS2, DC, RST, RST2, BL, BL2; MISO\'s way empty) and J5 (3.3 V, GND): 11 wires (parts/ELECTRONICS.md). Its own connector is not in the model: check the board.', 'board')
      plate(f, 51.08, 20.11, 1.0, [[5.08, 10.05, 2.25], [46.0, 10.05, 2.25]], 2, ghost(kit.material('#2b2b2b', { roughness: 0.7 }), L), v)
      for (const x of [10.04, 41.04]) cylinder(9, 2.8, f(x, 10.05, 2.4), 'z', ghost(kit.material('#1d3d5f', { roughness: 0.3, metalness: 0.2 }), L), v, 32)
      const EYE_PINS = ['VCC', 'GND', 'DIN', 'CLK', 'CS1', 'CS2', 'DC', 'RST', 'RST2', 'BL', 'BL2']
      EYE_PINS.forEach((n, i) => ports.set(`${p.id}:${n}`, { at: f(19.3 + 1.25 * i, 0, 0.5), dir: turn(p.rot ?? 0, [0, -1, 0]), owner: p.id }))
      label(`${p.name ?? 'Eyes'}${L ? LATER : ''}`, f(25.5, 10, 8), p.id)
    } else if (p.kind === 'camera3') {
      // ---------------------------------------------------------------- the camera: Raspberry Pi Camera Module 3 Wide
      const f = frame(p.at ?? [0, 0, 0], p.rot)
      const L = p.later
      const v = item(p.id, `${p.name ?? 'Camera Module 3 Wide'}${L ? LATER : ''}`, 'Raspberry Pi Camera Module 3 Wide, from Raspberry Pi\'s STEP: board 23.9 x 25 mm, lens block 8.6 mm square, its ribbon socket on the back. Its own 200 mm 15-way ribbon to the Pi\'s camera connector; nothing on the bonnet.', 'board')
      plate(f, 23.86, 25, 1.0, [[2, 2, 2.2], [2, 23, 2.2], [14.5, 2, 2.2], [14.5, 23, 2.2]], 1, ghost(green, L), v)
      fbox(f, 10.1, 18.7, 8.2, 16.8, 1.0, 6.6, ghost(black, L), v) // the lens block (its front up here)
      fbox(f, 17.0, 23.5, 1.0, 24.0, -2.6, 0, ghost(black, L), v) // the ribbon socket, on its back
      ports.set(`${p.id}:csi`, { at: f(23.5, 12.5, -1.3), dir: turn(p.rot ?? 0, [1, 0, 0]), owner: p.id })
      label(`${p.name ?? 'Camera'}${L ? LATER : ''}`, f(12, 12.5, 11), p.id)
    }
  }

  // ---------------------------------------------------------------------------------- cables
  for (const c of spec.cables) {
    const a = c.from.startsWith('free:') ? null : ports.get(c.from)
    const b = c.to.startsWith('free:') ? null : ports.get(c.to)
    if (!a && !c.from.startsWith('free:')) throw new Error(`${c.name}: unknown connection ${c.from}`)
    if (!b && !c.to.startsWith('free:')) throw new Error(`${c.name}: unknown connection ${c.to}`)
    if (!a && !b) continue
    const r = c.radius ?? insulated(c.awg)
    const v = optional(item(c.id, `${c.name}${c.later ? LATER : ''}`, `${kit.netName(c.net ?? null)}${c.awg ? `, ${c.awg} AWG` : ''}: ${c.detail ?? ''}`.trim(), 'cable', c.net ?? null), c.optional)
    for (const q of [a, b]) if (q) v.related.add(q.owner)
    const start = a?.at ?? b!.at, sd = a?.dir ?? [0, 0, 1]
    let end: Point3, ed: Point3
    if (b) { end = b.at; ed = b.dir } else { const len = Number(c.to.slice(5)) || 20; end = [start[0] + sd[0] * len, start[1] + sd[1] * len, start[2] + sd[2] * len]; ed = [-sd[0], -sd[1], -sd[2]] }
    const lift = Math.max(start[2], end[2]) + (c.lift ?? 4)
    const lead = (q: Point3, dq: Point3, k: number): Point3 => [q[0] + dq[0] * k, q[1] + dq[1] * k, q[2] + dq[2] * k]
    const pts: Point3[] = [start, lead(start, sd, 5)]
    for (const w of c.via ?? []) pts.push(w)
    if (!c.via?.length) {
      const m: Point3 = [(start[0] + end[0]) / 2, (start[1] + end[1]) / 2, lift]
      pts.push(m)
    }
    pts.push(lead(end, ed, 5), end)
    tube(pts, r, ghost(kit.netMat(c.net ?? null), c.later), v, true)
    if (c.ferrite) {
      const q = pts[Math.min(pts.length - 2, 2)]
      const ring = new THREE.Mesh(new THREE.TorusGeometry(3.2, 1.6, 10, 24), ferrite)
      ring.position.set(...q)
      attach(ring, v)
    }
    if (c.label) label(c.label, end, c.id, true)
  }
}
