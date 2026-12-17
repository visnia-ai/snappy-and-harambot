import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { PerfboardDoc, PerfboardItem, PerfboardSide } from '../types'
import { buildAssembly, type Port } from './hubAssembly'

/*
 * A Perfboard Planner layout (tools/perfboard.html's JSON, named by electronics.json's `perfboard`) in 3D, in the look
 * and with the inspection of the Harambot hub view (perfboard.ts): the piece the parts sit on, cut through its edge
 * holes' centres, its pads, the parts, the bare tracks, the insulated jumpers, the off-board leads and every solder
 * joint, each one selectable on the board or in the inspect menu (a net in the menu lights all of it).
 *
 * The layout holds holes, not heights. Those are drawn from robots/crab-hd1910-hang's CAD (out/studio/parts.json,
 * 2026-10-29): the TE 292253-3 header's housing 4.0 mm over the board with its tails 1.6 below, its pins 2.1 up, the
 * mated plug 8.0 x 6.6 x 4.6 sticking 1.5 out of it; the 8 x 16 capacitor 15.6 long; the M2.5 standoff 5 mm under the
 * board and the cheese head 1.85 tall over it. Wire diameters come from a wire's `awg` (insulation estimated at
 * 0.35 mm a side) or, without one, an estimate (insulated 1.2 mm, bare 0.6). A jumper over a screw head is drawn
 * lifted over it, a lying part resting on the jumpers under it. A picture of the layout: the planner's checks are
 * the checks.
 */

type Hole = [number, number]
type ItemType = 'port' | 'component' | 'power' | 'signal' | 'jumper' | 'lead' | 'solder' | 'board' | 'cable'
type Point3 = [number, number, number]
type Body = { rect?: [number, number, number, number]; circle?: [number, number, number] } | null
interface Inspectable {
  id: string; name: string; detail: string; type: ItemType; net: string | null; related: Set<string>; objects: THREE.Mesh[]
  optional?: boolean // not fitted yet: half opacity
}
interface Touch { id: string; what: string; net: string | null; through: boolean; end: boolean; solderedOn: PerfboardSide; bare?: number }
interface ViewState { side?: PerfboardSide; camera?: Point3; target?: Point3; zoom?: number }

// the planner's part library (tools/perfboard.html PARTS: keep the two in step): pins in pitches, bodies in mm
const PARTS: Record<string, { name: string; pins: [number, number, string][]; body: Body }> = {
  hdr3ra: { name: 'TE 292253-3, 2.0 mm right-angle header', pins: [[0, 0, '1'], [1, 0, '2'], [2, 0, '3']], body: { rect: [-1.9, 5.9, -7.1, 1.7] } },
  hdr3: { name: '2.0 mm straight header, 3 pins', pins: [[0, 0, '1'], [1, 0, '2'], [2, 0, '3']], body: { rect: [-1.0, 5.0, -1.0, 1.0] } },
  hdr2: { name: '2.0 mm straight header, 2 pins', pins: [[0, 0, '1'], [1, 0, '2']], body: { rect: [-1.0, 3.0, -1.0, 1.0] } },
  cap_lying: { name: 'capacitor 8 x 16, lying', pins: [[0, 0, '+'], [2, 0, '−']], body: { rect: [-2.0, 6.0, 1.5, 17.1] } },
  cap_stand: { name: 'capacitor 8 x 16, standing', pins: [[0, 0, '+'], [2, 0, '−']], body: { circle: [2.0, 0, 4.0] } },
  pad1: { name: 'single pin', pins: [[0, 0, '1']], body: null },
}
const T = 1.6, FACE = T / 2
const HOLE_R = 0.45, PAD_R = 0.72
const HEADER = { housing: 4.0, tail: 1.6, pin: 2.1, plug: [8.0, 6.6, 4.6], plugOut: 1.5, plugLift: 0.5 }
const SCREW_HEAD = 1.85, STANDOFF = 5.0
const NET_TOKEN: Record<string, string> = { '+': '--hp-red', '-': '--hp-black', D: '--hp-purple', '5V': '--hp-5v', TXD: '--hp-tx', RXD: '--hp-rx', SDA: '--hp-sda', SCL: '--hp-scl' }
const DIRS: [number, number][] = [[1, 0], [0, 1], [-1, 0], [0, -1], [0, 0]] // the planner's lead directions (4: off the face)

const rowName = (r: number) => { let s = ''; while (r > 0) { const m = (r - 1) % 26; s = String.fromCharCode(65 + m) + s; r = Math.floor((r - 1) / 26) } return s }
export const holeName = (c: number, r: number) => rowName(r) + c
const key = (c: number, r: number) => `${c},${r}`
function rot(u: number, v: number, a = 0): [number, number] {
  a = ((a % 360) + 360) % 360
  return a === 90 ? [-v, u] : a === 180 ? [-u, -v] : a === 270 ? [v, -u] : [u, v]
}
const awgDia = (awg: number) => 0.127 * Math.pow(92, (36 - awg) / 39)
const smooth = (t: number) => { t = THREE.MathUtils.clamp(t, 0, 1); return t * t * (3 - 2 * t) }
function holesAlong(pts: Hole[]): Hole[] {
  const out: Hole[] = [], seen = new Set<string>()
  const add = (c: number, r: number) => { if (!seen.has(key(c, r))) { seen.add(key(c, r)); out.push([c, r]) } }
  pts.forEach(([c, r], i) => {
    if (i === 0) return add(c, r)
    const [c0, r0] = pts[i - 1]
    const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : Math.abs(a))
    const g = gcd(Math.abs(c - c0), Math.abs(r - r0)) || 1
    for (let k = 1; k <= g; k++) add(c0 + ((c - c0) * k) / g, r0 + ((r - r0) * k) / g)
  })
  return out
}

/** The piece the 3D view shows (the one most part pins sit on) and its size in mm. */
export function layoutPiece(doc: PerfboardDoc) {
  const p = doc.board.pitch || 2
  const pins: Hole[] = []
  for (const it of doc.items) if (it.type === 'part') for (const [u, v] of PARTS[it.kind]?.pins ?? []) {
    const [du, dv] = rot(u, v, it.rot); pins.push([it.at[0] + du, it.at[1] + dv])
  }
  const cut = !!doc.pieces?.length
  const pieces = cut ? doc.pieces! : [{ id: 'board', name: doc.board.label ?? 'board', c0: 1, c1: doc.board.cols, r0: 1, r1: doc.board.rows }]
  const count = (q: (typeof pieces)[number]) => pins.filter(([c, r]) => c >= q.c0 && c <= q.c1 && r >= q.r0 && r <= q.r1).length
  const piece = [...pieces].sort((a, b) => count(b) - count(a))[0]
  // a cut piece's edges run through its edge holes' centres; the whole board keeps its margins
  const mx = cut ? 0 : Math.max(0, ((doc.board.w ?? 0) - (doc.board.cols - 1) * p) / 2)
  const my = cut ? 0 : Math.max(0, ((doc.board.h ?? 0) - (doc.board.rows - 1) * p) / 2)
  return { piece, cut, pitch: p, w: (piece.c1 - piece.c0) * p + 2 * mx, h: (piece.r1 - piece.r0) * p + 2 * my, mx, my }
}

export function mountPerfboardLayout(root: HTMLDivElement, doc: PerfboardDoc): () => void {
  const get = <E extends HTMLElement>(selector: string): E => {
    const el = root.querySelector<E>(selector)
    if (!el) throw new Error(`Missing perfboard element: ${selector}`)
    return el
  }
  const stage = get<HTMLDivElement>('.hp-stage')
  const select = get<HTMLSelectElement>('.hp-inspect')
  const detailName = get<HTMLSpanElement>('.hp-detail-name')
  const detailText = get<HTMLSpanElement>('.hp-detail-text')
  const labelsLayer = get<HTMLDivElement>('.hp-labels')
  const loading = get<HTMLDivElement>('.hp-loading')
  const sideLabel = get<HTMLDivElement>('.hp-side')
  const storageKey = `perfboard-layout:${doc.name}:v1`
  let initial: ViewState = {}
  try { initial = JSON.parse(localStorage.getItem(storageKey) || '{}') || {} } catch { /* storage is optional */ }
  let side: PerfboardSide = initial.side === 'bottom' ? 'bottom' : 'top'
  let selectedId = 'all'
  let disposed = false, dirty = true, animationFrame = 0
  let tween: { from: THREE.Vector3; to: THREE.Vector3; fromTarget: THREE.Vector3; target: THREE.Vector3; start: number } | null = null
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const events = new AbortController()

  // ---------------------------------------------------------------------------------- scene
  const scene = new THREE.Scene()
  const camera = new THREE.OrthographicCamera(-42, 42, 29, -29, 0.1, 600)
  camera.up.set(0, 1, 0)
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
  renderer.setClearColor(0x000000, 0)
  renderer.outputColorSpace = THREE.SRGBColorSpace
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.toneMappingExposure = 1.25
  renderer.domElement.className = 'hp-canvas'
  renderer.domElement.setAttribute('role', 'img')
  renderer.domElement.setAttribute('aria-label', `${doc.name}: a rotatable perfboard with its parts, wires and solder joints. The inspect menu gives the same details.`)
  stage.prepend(renderer.domElement)
  const controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.dampingFactor = 0.12
  controls.minZoom = 0.6
  controls.maxZoom = 8
  controls.addEventListener('change', () => { dirty = true; updateSideLabel() })
  controls.addEventListener('start', () => { tween = null })
  controls.addEventListener('end', save)
  scene.add(new THREE.HemisphereLight(0xffffff, 0x6c7888, 2.0))
  for (const [x, y, z, intensity] of [[-30, 45, 70, 3.5], [40, 20, -70, 4.5], [-35, -25, -20, 1.5]]) {
    const light = new THREE.DirectionalLight(0xffffff, intensity)
    light.position.set(x, y, z)
    scene.add(light)
  }

  const probe = document.createElement('span')
  probe.style.display = 'none'
  root.append(probe)
  const pixel = document.createElement('canvas').getContext('2d', { willReadFrequently: true })!
  function colour(css: string) {
    probe.style.color = css.startsWith('--') ? `var(${css})` : css
    pixel.clearRect(0, 0, 1, 1)
    pixel.fillStyle = getComputedStyle(probe).color
    pixel.fillRect(0, 0, 1, 1)
    const d = pixel.getImageData(0, 0, 1, 1).data
    return new THREE.Color().setRGB(d[0] / 255, d[1] / 255, d[2] / 255, THREE.SRGBColorSpace)
  }
  const materials: THREE.MeshStandardMaterial[] = []
  function material(css: string, properties: THREE.MeshStandardMaterialParameters = {}) {
    const m = new THREE.MeshStandardMaterial({ color: colour(css), roughness: 0.55, ...properties })
    m.userData.css = css
    materials.push(m)
    return m
  }
  const boardMat = material('--hp-board', { roughness: 0.82 })
  const edgeMat = material('--hp-edge', { roughness: 0.85 })
  const padMat = material('--hp-gold', { metalness: 0.7, roughness: 0.43, side: THREE.DoubleSide })
  const solderMat = material('--hp-solder', { metalness: 0.85, roughness: 0.29 })
  const shellMat = material('--hp-shell', { roughness: 0.75 })
  const capMat = material('--hp-cap', { metalness: 0.18, roughness: 0.35 })
  const stripeMat = material('--hp-stripe', { metalness: 0.4, roughness: 0.45 })
  const steelMat = material('--hp-stripe', { metalness: 0.8, roughness: 0.35 })
  const netMats = new Map<string, THREE.MeshStandardMaterial>()
  function netMat(net: string | null) {
    const k = net ?? ''
    if (!netMats.has(k)) netMats.set(k, material(NET_TOKEN[k] ?? nets.find((n) => n.id === net)?.color ?? '#8a8f99', { roughness: 0.55 }))
    return netMats.get(k)!
  }
  const nets = [...doc.nets, ...(doc.assembly?.nets ?? [])]
  const netName = (net: string | null) => nets.find((n) => n.id === net)?.name ?? net ?? 'no net'
  const shrinkMat = material('--hp-shrink', { roughness: 0.9 })

  const assembly = new THREE.Group()
  scene.add(assembly)
  const items = new Map<string, Inspectable>()
  const pickables: THREE.Mesh[] = []
  const labels: { el: HTMLSpanElement; position: THREE.Vector3; id: string | null; side?: PerfboardSide }[] = []
  function item(id: string, name: string, detail: string, type: ItemType, net: string | null = null): Inspectable {
    const value: Inspectable = { id, name, detail, type, net, related: new Set(), objects: [] }
    items.set(id, value)
    return value
  }
  function attach(mesh: THREE.Mesh, value: Inspectable | null) {
    assembly.add(mesh)
    if (value) { mesh.userData.itemId = value.id; value.objects.push(mesh); pickables.push(mesh) }
    return mesh
  }
  function box(x0: number, x1: number, y0: number, y1: number, z0: number, z1: number, m: THREE.Material, value: Inspectable | null) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(Math.abs(x1 - x0), Math.abs(y1 - y0), Math.abs(z1 - z0)), m)
    mesh.position.set((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    return attach(mesh, value)
  }
  function tube(points: Point3[], radius: number, m: THREE.Material, value: Inspectable | null, smoothPath = false) {
    const v = points.map((p) => new THREE.Vector3(...p))
    let curve: THREE.Curve<THREE.Vector3>
    if (smoothPath) curve = new THREE.CatmullRomCurve3(v, false, 'centripetal', 0.2)
    else { const path = new THREE.CurvePath<THREE.Vector3>(); for (let i = 1; i < v.length; i++) path.add(new THREE.LineCurve3(v[i - 1], v[i])); curve = path }
    const length = curve.getLength()
    return attach(new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(4, Math.ceil(length / 0.4)), radius, 10, false), m), value)
  }
  function cylinder(radius: number, length: number, at: Point3, axis: 'x' | 'y' | 'z', m: THREE.Material, value: Inspectable | null, sides = 32) {
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, length, sides), m)
    if (axis === 'z') mesh.rotation.x = Math.PI / 2
    if (axis === 'x') mesh.rotation.z = Math.PI / 2
    mesh.position.set(...at)
    return attach(mesh, value)
  }
  function label(text: string, position: Point3, id: string | null, quiet = false, labelSide?: PerfboardSide) {
    const el = document.createElement('span')
    el.className = 'hp-label text-small' + (quiet ? ' quiet' : '')
    el.textContent = text
    labelsLayer.append(el)
    const entry = { el, position: new THREE.Vector3(...position), id, side: labelSide }
    // Face-specific pad annotations take priority over nearby board and connector captions.
    if (labelSide) labels.unshift(entry)
    else labels.push(entry)
  }

  // ---------------------------------------------------------------------------------- the piece
  const { piece, cut, pitch: p, w: W, h: H } = layoutPiece(doc)
  const cc = (piece.c0 + piece.c1) / 2, rc = (piece.r0 + piece.r1) / 2
  const X = (c: number) => (c - cc) * p, Y = (r: number) => (r - rc) * p
  const onPiece = (c: number, r: number) => c >= piece.c0 && c <= piece.c1 && r >= piece.r0 && r <= piece.r1
  const sign = (s: PerfboardSide | undefined) => (s === 'bottom' ? -1 : 1)
  const sideName = (s: PerfboardSide) => (s === 'top' ? 'top' : 'underside')
  const other = (s: PerfboardSide): PerfboardSide => (s === 'top' ? 'bottom' : 'top')
  const drills = doc.items.filter((i): i is Extract<PerfboardItem, { type: 'drill' }> => i.type === 'drill')
  const drilled = new Set(drills.map((d) => key(...d.at)))
  const x0 = -W / 2, x1 = W / 2, y0 = -H / 2, y1 = H / 2

  const outline = new THREE.Shape()
  if (cut) {
    // round the outline counter-clockwise, a half notch at each edge hole and a quarter one at each corner
    const nx = piece.c1 - piece.c0, ny = piece.r1 - piece.r0
    const edges: [number, number, number, number, number][] = [[x0, y0, 0, 1, 0], [x1, y0, 0.5, 0, 1], [x1, y1, 1, -1, 0], [x0, y1, 1.5, 0, -1]]
    outline.moveTo(x0 + HOLE_R, y0)
    for (const [sx, sy, a, dx, dy] of edges) {
      const n = dx ? nx : ny, ang = a * Math.PI
      for (let k = 1; k < n; k++) {
        const hx = sx + dx * k * p, hy = sy + dy * k * p
        outline.lineTo(hx - dx * HOLE_R, hy - dy * HOLE_R)
        outline.absarc(hx, hy, HOLE_R, ang + Math.PI, ang, true)
      }
      const ex = sx + dx * n * p, ey = sy + dy * n * p
      outline.lineTo(ex - dx * HOLE_R, ey - dy * HOLE_R)
      outline.absarc(ex, ey, HOLE_R, ang + Math.PI, ang + Math.PI / 2, true)
    }
  } else {
    outline.moveTo(x0, y0); outline.lineTo(x1, y0); outline.lineTo(x1, y1); outline.lineTo(x0, y1); outline.lineTo(x0, y0)
  }
  const full: Hole[] = [], half: [number, number, number][] = [], quarter: [number, number, number][] = []
  for (let c = piece.c0; c <= piece.c1; c++) for (let r = piece.r0; r <= piece.r1; r++) {
    // M2 holes in Harambot are half a pitch off-grid. Clear nearby pads too, so overlapping circular holes
    // do not break Shape triangulation or leave copper inside a fixing's drill.
    if (drilled.has(key(c, r)) || drills.some((d) => Math.hypot(X(c) - X(d.at[0]), Y(r) - Y(d.at[1])) < d.dia / 2 + PAD_R)) continue
    const ec = c === piece.c0 ? 3 : c === piece.c1 ? 1 : -1, er = r === piece.r0 ? 0 : r === piece.r1 ? 2 : -1
    if (!cut || (ec < 0 && er < 0)) {
      const hole = new THREE.Path(); hole.absarc(X(c), Y(r), HOLE_R, 0, Math.PI * 2, true); outline.holes.push(hole)
      full.push([c, r])
    } else if (ec >= 0 && er >= 0) {
      quarter.push([X(c), Y(r), (er === 0 ? (ec === 3 ? 0 : 1) : ec === 1 ? 2 : 3) * Math.PI / 2]) // the corner's quadrant
    } else half.push([X(c), Y(r), (er >= 0 ? er : ec) * Math.PI / 2])
  }
  for (const d of drills) {
    if (!onPiece(...d.at)) continue
    const hole = new THREE.Path(); hole.absarc(X(d.at[0]), Y(d.at[1]), d.dia / 2, 0, Math.PI * 2, true); outline.holes.push(hole)
  }
  const sizeText = `${W.toFixed(0)} × ${H.toFixed(0)} × ${T} mm`
  const board = item('board', `${piece.name} · ${sizeText}`, `${doc.board.label ?? 'Perfboard'} at ${p} mm pitch: columns ${piece.c0}–${piece.c1}, rows ${rowName(piece.r0)}–${rowName(piece.r1)}${cut ? ', cut through its edge holes' : ''}. ${doc.notes ?? ''}`, 'component')
  const boardGeometry = new THREE.ExtrudeGeometry(outline, { depth: T, bevelEnabled: false, curveSegments: 10 })
  boardGeometry.translate(0, 0, -FACE)
  attach(new THREE.Mesh(boardGeometry, [boardMat, edgeMat]), board)
  const matrix = new THREE.Matrix4()
  for (const [geometry, list] of [
    [new THREE.RingGeometry(HOLE_R, PAD_R, 16), full.map(([c, r]) => [X(c), Y(r), 0])],
    [new THREE.RingGeometry(HOLE_R, PAD_R, 8, 1, 0, Math.PI), half],
    [new THREE.RingGeometry(HOLE_R, PAD_R, 4, 1, 0, Math.PI / 2), quarter],
  ] as [THREE.BufferGeometry, number[][]][]) {
    if (!list.length) continue
    const rings = new THREE.InstancedMesh(geometry, padMat, list.length * 2)
    let n = 0
    for (const [x, y, a] of list) for (const z of [-FACE - 0.002, FACE + 0.002]) {
      matrix.makeRotationZ(a).setPosition(x, y, z); rings.setMatrixAt(n++, matrix)
    }
    assembly.add(rings)
  }

  // ---------------------------------------------------------------------------------- what meets in each hole
  const touches = new Map<string, Touch[]>()
  function touch(c: number, r: number, t: Touch) {
    if (!onPiece(c, r)) return
    const k = key(c, r)
    touches.set(k, [...(touches.get(k) ?? []), t])
  }
  const parts = doc.items.filter((i): i is Extract<PerfboardItem, { type: 'part' }> => i.type === 'part')
  const wires = doc.items.filter((i): i is Extract<PerfboardItem, { type: 'wire' }> => i.type === 'wire')
  const leads = doc.items.filter((i): i is Extract<PerfboardItem, { type: 'lead' }> => i.type === 'lead')
  const pinsOf = (it: (typeof parts)[number]) => (PARTS[it.kind]?.pins ?? []).map(([u, v, lab], i) => {
    const [du, dv] = rot(u, v, it.rot); return { c: it.at[0] + du, r: it.at[1] + dv, lab, net: it.pinNets?.[i] ?? null }
  })
  /** A part's body as an axis-aligned box in view mm (bodies turn in 90 degree steps). */
  function bodyBox(it: (typeof parts)[number]) {
    const b = PARTS[it.kind]?.body
    if (!b?.rect) return null
    const [bx0, bx1, by0, by1] = b.rect
    const cs = [[bx0, by0], [bx1, by1]].map(([u, v]) => rot(u, v, it.rot))
    const ox = X(it.at[0]), oy = Y(it.at[1])
    return [Math.min(cs[0][0], cs[1][0]) + ox, Math.max(cs[0][0], cs[1][0]) + ox, Math.min(cs[0][1], cs[1][1]) + oy, Math.max(cs[0][1], cs[1][1]) + oy]
  }
  const partName = (it: (typeof parts)[number]) => [it.label, it.name].filter(Boolean).join(' · ') || PARTS[it.kind]?.name || it.kind
  const wireEnds = (w: (typeof wires)[number]) => `${holeName(...w.pts[0])} → ${holeName(...w.pts[w.pts.length - 1])}`
  const wireLength = (pts: Hole[]) => pts.reduce((s, q, i) => (i ? s + Math.hypot(q[0] - pts[i - 1][0], q[1] - pts[i - 1][1]) * p : 0), 0)
  const wireKind = (w: (typeof wires)[number]) => (w.bare ? (wireLength(w.pts) > 3 * p ? 'bare rail' : 'bare bridge') : 'jumper')
  for (const it of parts) for (const pin of pinsOf(it)) {
    touch(pin.c, pin.r, { id: it.id, what: `${it.label ?? it.kind} pin ${pin.lab}`, net: pin.net, through: true, end: true, solderedOn: other(it.side ?? 'top') })
  }
  for (const w of wires) {
    const holes = holesAlong(w.pts), r = w.awg ? awgDia(w.awg) / 2 : 0.3
    holes.forEach(([c, rr], i) => {
      const end = i === 0 || i === holes.length - 1
      if (!w.bare && !end) return
      touch(c, rr, { id: w.id, what: `${netName(w.net)} ${wireKind(w)} (${wireEnds(w)})`, net: w.net, through: !w.bare, end, solderedOn: w.bare ? w.side : other(w.side), bare: w.bare ? r : undefined })
    })
  }
  for (const l of leads) touch(...l.at, { id: l.id, what: l.name ?? `${netName(l.net)} lead`, net: l.net, through: true, end: true, solderedOn: other(l.side) })

  // ---------------------------------------------------------------------------------- parts
  const lyingLift = new Map<string, number>() // a lying part rests on the insulated wires under it
  for (const it of parts) {
    const bb = bodyBox(it)
    if (!bb || it.kind !== 'cap_lying') continue
    let lift = 0
    for (const w of wires) {
      if (w.bare || w.side !== (it.side ?? 'top')) continue
      const under = holesAlong(w.pts).some(([c, r]) => X(c) > bb[0] && X(c) < bb[1] && Y(r) > bb[2] && Y(r) < bb[3])
      if (under) lift = Math.max(lift, w.awg ? awgDia(w.awg) + 0.7 : 1.2)
    }
    lyingLift.set(it.id, lift)
  }
  for (const it of parts) {
    const def = PARTS[it.kind]
    const s = sign(it.side), sd = it.side ?? 'top'
    const pins = pinsOf(it)
    const bb = bodyBox(it)
    const pinText = pins.map((q) => {
      const n = q.net ? netName(q.net) : 'no net'
      return `${n.startsWith(q.lab) ? '' : `pin ${q.lab} `}${n} at ${holeName(q.c, q.r)}`
    }).join(', ')
    if (it.kind === 'hdr3ra' && bb) {
      const [mx, my] = rot(0, -1, it.rot) // toward the mated plug
      const value = item(it.id, partName(it), `${def.name} on the ${sideName(sd)}: ${pinText}. Housing ${HEADER.housing} mm tall, the mated plug and its cable drawn to the CAD's sizes.`, 'port')
      const z0 = s * FACE, zt = s * (FACE + HEADER.housing)
      const front = mx > 0 ? bb[1] : mx < 0 ? bb[0] : my > 0 ? bb[3] : bb[2]
      const back = mx > 0 ? bb[0] : mx < 0 ? bb[1] : my > 0 ? bb[2] : bb[3]
      const along = (a: number, b: number, c0: number, c1: number, za: number, zb: number) => // a..b along the plug, c0..c1 across
        mx ? box(a, b, c0, c1, za, zb, shellMat, value) : box(c0, c1, a, b, za, zb, shellMat, value)
      const [cA, cB] = mx ? [bb[2], bb[3]] : [bb[0], bb[1]]
      const dirSign = mx || my
      along(back, front, cA, cB, z0, z0 + s * 0.6)
      along(back, front, cA, cB, zt - s * 0.6, zt)
      along(back, back + dirSign * 0.8, cA, cB, z0, zt)
      along(back, front, cA, cA + 0.7, z0, zt)
      along(back, front, cB - 0.7, cB, z0, zt)
      for (const q of pins) {
        const px = X(q.c), py = Y(q.r), zp = s * (FACE + HEADER.pin)
        tube([[px, py, -s * (FACE + HEADER.tail)], [px, py, zp], [px + mx * (Math.abs(front - (mx ? px : py)) - 0.6), py + my * (Math.abs(front - (mx ? px : py)) - 0.6), zp]], 0.25, padMat, value)
      }
      // the mated plug and the first of its cable
      const [pw, pl, ph] = HEADER.plug, mid = (cA + cB) / 2
      const pz0 = s * (FACE + HEADER.plugLift), pz1 = s * (FACE + HEADER.plugLift + ph)
      along(front + dirSign * (HEADER.plugOut - pl), front + dirSign * HEADER.plugOut, mid - pw / 2, mid + pw / 2, pz0, pz1)
      const out = front + dirSign * HEADER.plugOut
      pins.forEach((q) => {
        const across = mx ? Y(q.r) : X(q.c), zc = s * (FACE + HEADER.plugLift + ph / 2)
        const at = (d: number, z: number): Point3 => (mx ? [out + dirSign * d, across, z] : [across, out + dirSign * d, z])
        tube([at(0, zc), at(4, zc), at(9, zc - s * 0.6), at(14, zc - s * 1.4)], 0.45, netMat(q.net), value, true)
      })
      label(it.label ? `${it.label}${it.name ? ` · ${it.name.split(' · ')[0]}` : ''}` : partName(it), mx ? [out + dirSign * 18, mid, 0] : [mid, out + dirSign * 18, 0], it.id)
    } else if ((it.kind === 'cap_lying' || it.kind === 'cap_stand') && pins.length === 2) {
      const lift = lyingLift.get(it.id) ?? 0
      const tail = Math.max(0, it.leadTail ?? 1)
      const value = item(it.id, partName(it), `${def.name} on the ${sideName(sd)}: ${pinText}.${lift ? ` It rests on the jumpers under it, ${lift.toFixed(1)} mm up: solder those before it goes on, then tie it down.` : ''}${it.leadTail != null ? ` Untrimmed leads extend ${tail} mm beyond the solder face; their pad names and polarity are labelled underneath.` : ''}`, 'component')
      const [a, b] = pins.map((q) => [X(q.c), Y(q.r)] as [number, number])
      if (it.kind === 'cap_lying' && bb) {
        const alongX = bb[1] - bb[0] > bb[3] - bb[2]
        const len = alongX ? bb[1] - bb[0] : bb[3] - bb[2], R = (alongX ? bb[3] - bb[2] : bb[1] - bb[0]) / 2
        const cx = (bb[0] + bb[1]) / 2, cy = (bb[2] + bb[3]) / 2, cz = s * (FACE + lift + R)
        cylinder(R, len, [cx, cy, cz], alongX ? 'x' : 'y', capMat, value)
        // the minus stripe, along the can between its top and its minus lead's side (the cylinder's angle 0 points up,
        // +z; turned onto x, its angle pi/2 points to -y, along y to +x)
        const toward = alongX ? Math.sign(b[1] - cy) : Math.sign(b[0] - cx)
        const sideAngle = alongX ? -toward * Math.PI / 2 : toward * Math.PI / 2
        const mid = Math.atan2(Math.sin(sideAngle), s)
        const stripe = new THREE.Mesh(new THREE.CylinderGeometry(R + 0.03, R + 0.03, len * 0.96, 24, 1, true, mid - 0.45, 0.9), stripeMat)
        if (alongX) stripe.rotation.z = -Math.PI / 2
        stripe.position.set(cx, cy, cz)
        attach(stripe, value)
        // the leads leave the can's end at its axis height and bend down into their holes
        const endAt = (q: [number, number]): [number, number] => (alongX ? [Math.abs(q[0] - bb[0]) < Math.abs(q[0] - bb[1]) ? bb[0] : bb[1], q[1]] : [q[0], Math.abs(q[1] - bb[2]) < Math.abs(q[1] - bb[3]) ? bb[2] : bb[3]])
        for (const q of [a, b]) {
          const e = endAt(q)
          tube([[q[0], q[1], -s * (FACE + tail)], [q[0], q[1], cz], [e[0], e[1], cz]], 0.3, solderMat, value)
        }
        label(it.label ?? 'C', [cx, cy, s * (FACE + lift + 2 * R + 1)], it.id, false, it.leadTail != null ? sd : undefined)
      } else {
        const cx = (a[0] + b[0]) / 2, cy = (a[1] + b[1]) / 2
        cylinder(4, 16, [cx, cy, s * (FACE + 0.5 + 8)], 'z', capMat, value)
        for (const q of [a, b]) tube([[q[0], q[1], -s * (FACE + tail)], [q[0], q[1], s * (FACE + 0.6)]], 0.3, solderMat, value)
        label(it.label ?? 'C', [cx, cy, s * (FACE + 17.5)], it.id, false, it.leadTail != null ? sd : undefined)
      }
      if (it.leadTail != null) label(`${it.label ?? 'C'} · ${pins.map((q) => `${q.lab} ${holeName(q.c, q.r)}`).join(' · ')}`,
        [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, -s * (FACE + tail + 1)], it.id, false, other(sd))
    } else {
      const value = item(it.id, partName(it), `${def?.name ?? it.kind} on the ${sideName(sd)}: ${pinText}.`, 'port')
      const height = it.kind === 'pad1' ? 0 : 6
      if (bb && height) box(bb[0], bb[1], bb[2], bb[3], s * FACE, s * (FACE + 2.5), shellMat, value)
      for (const q of pins) tube([[X(q.c), Y(q.r), -s * (FACE + 1.6)], [X(q.c), Y(q.r), s * (FACE + Math.max(height, 1))]], 0.25, padMat, value)
      if (bb && it.label) label(it.label, [(bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2, s * (FACE + 3)], it.id)
    }
  }

  // ---------------------------------------------------------------------------------- drills, standoffs, screw heads
  for (const d of drills) {
    if (!onPiece(...d.at)) continue
    const x = X(d.at[0]), y = Y(d.at[1])
    const inserted = d.mount === 'm2-insert'
    const position = Number.isInteger(d.at[0]) && Number.isInteger(d.at[1]) ? holeName(...d.at) : `(${x.toFixed(1)}, ${y.toFixed(1)}) mm from the board centre`
    const what = inserted ? 'a DIN 84 M2×6 screw from the solder face into an RX-M2×4 insert in the rear shell post on the component face'
      : d.keepTop || d.keepBottom ? `an M2.5 screw from the top${d.keepBottom ? ' into a hex standoff underneath' : ''}` : 'a drilled hole'
    const value = item(d.id, `${d.label ?? 'Drill'} · ${position}`, `Drilled ${d.dia} mm at ${position}: ${what}. Wires keep ${d.keepTop ?? 0} mm from its centre on the top${d.keepBottom ? ` and ${d.keepBottom} underneath` : ''}.`, 'component')
    if (inserted) {
      cylinder(d.keepTop ?? 3, STANDOFF, [x, y, FACE + STANDOFF / 2], 'z', material('#d4ac3c', { roughness: 0.8 }), value)
      cylinder(d.keepBottom ?? 1.9, 1.3, [x, y, -FACE - 0.65], 'z', steelMat, value)
      cylinder(0.95, T + 0.2, [x, y, 0], 'z', steelMat, value)
    } else if (d.keepTop || d.keepBottom) {
      if (d.keepBottom) cylinder(d.keepBottom, STANDOFF, [x, y, -FACE - STANDOFF / 2], 'z', steelMat, value, 6)
      if (d.keepTop) cylinder(d.keepTop - 0.05, SCREW_HEAD, [x, y, FACE + SCREW_HEAD / 2], 'z', steelMat, value)
      cylinder(Math.min(1.25, d.dia / 2 - 0.05), T + 0.2, [x, y, 0], 'z', steelMat, value)
    }
    if (d.label) label(d.label, [x, y, FACE + SCREW_HEAD + 1.5], d.id, true)
  }

  // ---------------------------------------------------------------------------------- wires
  const ports = new Map<string, Port>() // where the assembly's cables start: leads' ends, splices' far ends
  const continued = new Set((doc.assembly?.cables ?? []).flatMap((c) => [c.from, c.to]).filter((e) => e.startsWith('lead:')))
  /** How far a wire on the top lifts at (x, y) to clear the screw heads there. */
  function headLift(x: number, y: number, r: number) {
    let lift = 0
    for (const d of drills) if (d.keepTop && onPiece(...d.at)) {
      const reach = d.keepTop + r, dist = Math.hypot(x - X(d.at[0]), y - Y(d.at[1]))
      lift = Math.max(lift, SCREW_HEAD * smooth((reach + 1.6 - dist) / 1.6))
    }
    return lift
  }
  function overHeads(w: (typeof wires)[number], r: number) {
    return drills.filter((d) => d.keepTop && onPiece(...d.at) && holesAlong(w.pts).some(([c, rr]) => Math.hypot(X(c) - X(d.at[0]), Y(rr) - Y(d.at[1])) < d.keepTop! + r))
  }
  function sample(pts: Point3[], step = 0.4) {
    const out: Point3[] = [pts[0]]
    for (let i = 1; i < pts.length; i++) {
      const [ax, ay, az] = pts[i - 1], [bx, by, bz] = pts[i]
      const n = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay, bz - az) / step))
      for (let k = 1; k <= n; k++) out.push([ax + ((bx - ax) * k) / n, ay + ((by - ay) * k) / n, az + ((bz - az) * k) / n])
    }
    return out
  }
  // splices off the board (the rails' tails and a supply lead): a heat-shrink sleeve, the tails in at its near end
  const splices = new Map<string, { near: Point3; far: Point3; dir: Point3; name: string; value: Inspectable }>()
  for (const sp of doc.splices ?? []) {
    const x = X(sp.at[0]), y = Y(sp.at[1]), z = -(FACE + 2.2)
    const value = item(sp.id, sp.name.split(':')[0], `${sp.name}. Heat-shrink over the joint; off the board, behind its edge (placement schematic).`, 'component', sp.net)
    cylinder(1.9, 12, [x, y, z], 'y', shrinkMat, value, 16)
    splices.set(sp.id, { near: [x, y + 6, z], far: [x, y - 6, z], dir: [0, -1, 0], name: sp.name.split(':')[0], value })
    ports.set(`splice:${sp.id}`, { at: [x, y - 6, z], dir: [0, -1, 0], owner: sp.id })
    label(sp.name.split(':')[0], [x + 5, y, z], sp.id, true)
  }
  for (const w of wires) {
    if (w.pts.length < 2) continue
    const s = sign(w.side), len = wireLength(w.pts)
    const flat: Point3[] = w.pts.map(([c, r]) => [X(c), Y(r), 0])
    if (w.bare) {
      const r = w.awg ? awgDia(w.awg) / 2 : 0.3
      const joined = holesAlong(w.pts).filter(([c, rr]) => (touches.get(key(c, rr)) ?? []).length > 1).map((h) => holeName(...h))
      const value = item(w.id, `${netName(w.net)} ${wireKind(w)} · ${wireEnds(w)}`, `Bare, on the ${sideName(w.side)}: ${len.toFixed(0)} mm${w.awg ? ` of ${w.awg} AWG` : ''}, soldered at ${joined.join(', ') || 'its ends'}.`, w.net === 'D' ? 'signal' : 'power', w.net)
      tube(flat.map(([x, y]) => [x, y, s * (FACE + r)]), r, solderMat, value)
      if (w.tail) {
        // on in its insulation past the board's edge, the way its last stretch runs, then to its splice
        const [ax, ay] = flat[flat.length - 2], [bx, by] = flat[flat.length - 1]
        const L = Math.hypot(bx - ax, by - ay) || 1, ux = (bx - ax) / L, uy = (by - ay) / L
        const out = Math.max(0, ux > 0 ? x1 - bx : ux < 0 ? bx - x0 : 0, uy > 0 ? y1 - by : uy < 0 ? by - y0 : 0) + 4
        const z = s * (FACE + r + 0.5), ri = r + 0.35
        const sp = w.tail.to ? splices.get(w.tail.to) : undefined
        const pts: Point3[] = [[bx, by, s * (FACE + r)], [bx + ux * 2, by + uy * 2, z], [bx + ux * out, by + uy * out, z]]
        if (sp) pts.push([sp.near[0] + sp.dir[0] * -6 + ux * 0, sp.near[1] + sp.dir[1] * -6, sp.near[2]], sp.near)
        else pts.push([bx + ux * (out + (w.tail.mm ?? 15)), by + uy * (out + (w.tail.mm ?? 15)), z])
        const tailValue = value
        tailValue.detail += ` It runs on in its insulation past the board's edge${sp ? `, into ${sp.name}` : ''}.`
        tube(pts, ri, netMat(w.net), tailValue, true)
        if (sp) sp.value.related.add(w.id)
      }
      continue
    }
    const r = w.awg ? (awgDia(w.awg) + 0.7) / 2 : 0.6, rc = w.awg ? awgDia(w.awg) / 2 : 0.25
    const heads = w.side === 'top' ? overHeads(w, r) : []
    const under = parts.filter((it) => it.kind === 'cap_lying' && (it.side ?? 'top') === w.side && (lyingLift.get(it.id) ?? 0) > 0 && (() => {
      const bb = bodyBox(it)!; return holesAlong(w.pts).some(([c, rr]) => X(c) > bb[0] && X(c) < bb[1] && Y(rr) > bb[2] && Y(rr) < bb[3])
    })())
    const notes = [
      ...heads.map((d) => ` It crosses the screw head at ${holeName(...d.at)}: drawn lifted over it; give it the slack for that, or route it round.`),
      ...under.map((it) => ` It runs under ${it.label ?? 'a part'}: solder it before that goes on.`),
    ]
    const value = item(w.id, `${netName(w.net)} jumper · ${wireEnds(w)}`, `Insulated, on the ${sideName(w.side)}: ${len.toFixed(0)} mm hole to hole${w.awg ? `, ${w.awg} AWG` : ' (no gauge in the layout)'}; its stripped ends through ${holeName(...w.pts[0])} and ${holeName(...w.pts[w.pts.length - 1])}, soldered on the ${sideName(other(w.side))}.${notes.join('')}`, 'jumper', w.net)
    // the insulation stops 0.9 mm short of each hole; the bare end bends down through it
    const trim = (a: Point3, b: Point3, d: number): Point3 => { const L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [a[0] + ((b[0] - a[0]) * d) / L, a[1] + ((b[1] - a[1]) * d) / L, 0] }
    const body = [trim(flat[0], flat[1], 0.9), ...flat.slice(1, -1), trim(flat[flat.length - 1], flat[flat.length - 2], 0.9)]
    const lifted = sample(body).map(([x, y]): Point3 => [x, y, s * (FACE + r + (w.side === 'top' ? headLift(x, y, r) : 0))])
    tube(lifted, r, netMat(w.net), value, true)
    for (const [hole, end] of [[flat[0], lifted[0]], [flat[flat.length - 1], lifted[lifted.length - 1]]] as [Point3, Point3][]) {
      tube([end, [hole[0], hole[1], s * (FACE + rc)], [hole[0], hole[1], -s * (FACE + 0.8)]], rc, solderMat, value)
    }
  }

  // ---------------------------------------------------------------------------------- leads off the board
  const DIR_TEXT = ['toward the last column', `toward row ${rowName(piece.r1)}`, 'toward column 1', `toward row ${rowName(piece.r0)}`, 'straight up off the face']
  // leads leaving the same way end 4 mm apart in turn, so their labels don't hide each other
  const stagger = new Map<string, number>()
  for (const d of [0, 1, 2, 3]) {
    const across = d % 2 ? (l: (typeof leads)[number]) => l.at[0] : (l: (typeof leads)[number]) => l.at[1]
    leads.filter((l) => (l.dir ?? 0) === d).sort((a, b) => across(a) - across(b)).forEach((l, i) => stagger.set(l.id, (i % 3) * 4))
  }
  for (const l of leads) {
    const s = sign(l.side), [dx, dy] = DIRS[l.dir ?? 0] ?? DIRS[0], r = 0.6, tail = 12 + (stagger.get(l.id) ?? 0)
    const x = X(l.at[0]), y = Y(l.at[1])
    const value = item(l.id, l.name ?? `${netName(l.net)} lead`, `Off-board lead, ${netName(l.net)}: soldered through ${holeName(...l.at)} on the ${sideName(other(l.side))}, leaving ${DIR_TEXT[l.dir ?? 0]}. Its far end and length aren't in the layout.`, 'lead', l.net)
    const zr = s * (FACE + 2.6)
    let route: Point3[]
    if (!dx && !dy) route = [[x, y, s * (FACE + 0.6)], [x, y, s * (FACE + 12)]]
    else {
      const toEdge = dx ? (dx > 0 ? x1 - x : x - x0) : dy > 0 ? y1 - y : y - y0
      const at = (d: number, z: number): Point3 => [x + dx * d, y + dy * d, z]
      route = [at(0, s * (FACE + 0.6)), at(0.4, s * (FACE + 1.8)), at(1.6, zr), at(toEdge, zr), at(toEdge + tail / 2, zr - s * 0.4), at(toEdge + tail, zr - s * 1.2)]
    }
    tube(route, r, netMat(l.net), value, true)
    tube([[x, y, s * (FACE + 0.6)], [x, y, -s * (FACE + 0.8)]], 0.25, solderMat, value)
    const end = route[route.length - 1]
    ports.set(`lead:${l.name ?? l.id}`, { at: end, dir: dx || dy ? [dx, dy, 0] : [0, 0, s], owner: l.id })
    if (!continued.has(`lead:${l.name ?? l.id}`)) label(l.name ?? netName(l.net), [end[0] + dx * 3, end[1] + dy * 3, dx || dy ? end[2] : end[2] + s * 2], l.id)
  }
  for (const t of doc.items) if (t.type === 'text' && !onPiece(...t.at)) label(t.text, [X(t.at[0]), Y(t.at[1]), 0], null, true)

  // ---------------------------------------------------------------------------------- solder joints
  for (const [k, list] of touches) {
    const [c, r] = k.split(',').map(Number)
    // a joint wherever a pin, a wire's end or a lead is, or two tracks cross; a bare track only lying over a hole is not
    if (!list.some((t) => t.end) && new Set(list.map((t) => t.id)).size < 2) continue
    const nets = [...new Set(list.map((t) => t.net).filter((n): n is string => !!n))]
    const short = nets.length > 1
    const sides = [...new Set(list.map((t) => t.solderedOn))]
    const value = item(`joint-${k}`, `${short ? 'SHORT' : 'Solder joint'} · ${holeName(c, r)} · ${nets.map(netName).join(' + ') || 'no net'}`,
      `${short ? `Joins ${nets.map(netName).join(' and ')}: a short. ` : ''}${[...new Set(list.map((t) => t.what))].join('; ')}. Soldered on the ${sides.map(sideName).join(' and ')}.`,
      'solder', nets.length === 1 ? nets[0] : null)
    for (const t of list) value.related.add(t.id)
    for (const sd of sides) {
      const bare = Math.max(0, ...list.filter((t) => t.solderedOn === sd && t.bare != null).map((t) => t.bare!))
      const blob = new THREE.Mesh(new THREE.SphereGeometry(Math.max(0.76, bare + 0.4), 16, 10), solderMat)
      blob.position.set(X(c), Y(r), sign(sd) * (FACE + 0.15 + bare))
      blob.scale.z = 0.5
      attach(blob, value)
    }
  }
  for (const value of items.values()) if (value.type !== 'solder') for (const j of items.values()) if (j.type === 'solder' && j.related.has(value.id)) value.related.add(j.id)

  // ---------------------------------------------------------------------------------- the boards round the hub
  if (doc.assembly) {
    buildAssembly({
      item: (id, name, detail, type, net) => item(id, name, detail, type, net ?? null),
      box, tube, cylinder, attach, label, material, netMat, netName,
      mats: { solder: solderMat, pad: padMat, shell: shellMat, steel: steelMat, board: boardMat, edge: edgeMat },
    }, doc.assembly, ports)
    // a cable is part of what it joins
    for (const c of items.values()) if (c.type === 'cable') for (const o of c.related) items.get(o)?.related.add(c.id)
  }

  // what each edge of the piece faces, outside it where no part or cable sits
  const edgeText = doc.edges ?? {}
  for (const [edge, text] of Object.entries(edgeText) as [keyof NonNullable<PerfboardDoc['edges']>, string][]) {
    if (!text) continue
    const pos: Point3 = edge === 'r0' ? [0, y0 - 3.5, 0] : edge === 'r1' ? [x1 - W * 0.18, y1 + 3.5, 0] : edge === 'c0' ? [x0 - 4, y0 + H * 0.3, 0] : [x1 + 4, y0 + H * 0.3, 0]
    label(text, pos, null, true)
  }

  // ---------------------------------------------------------------------------------- inspect menu
  const TYPE_TEXT: Record<ItemType, [string, string]> = {
    port: ['Headers', 'Where the servo chains plug in.'],
    component: ['Parts, standoffs & the board', 'What is soldered on besides the headers, the standoffs and their screws.'],
    power: ['Bare power rails & bridges', 'Bare tinned wire on the board: the power rails and the short links from the pins.'],
    signal: ['Bare data rails & bridges', 'Bare tinned wire carrying data.'],
    jumper: ['Insulated jumpers', 'Insulated wire, its stripped ends through the board.'],
    lead: ['Off-board leads', 'Wires leaving the board for the other boards.'],
    solder: ['Solder joints', 'Silver beads where a pin, a wire end or a bare track meets a pad.'],
    board: ['Boards', 'The other boards round the hub: placement schematic.'],
    cable: ['Cables between the boards', 'Leads, plugs and harnesses from board to board: routes schematic.'],
  }
  const used = new Set([...items.values()].map((i) => i.type))
  const addGroup = (labelText: string, options: [string, string][]) => {
    if (!options.length) return
    const group = document.createElement('optgroup'); group.label = labelText; group.dataset.perfboardOptions = 'true'
    for (const [value, text] of options) { const o = document.createElement('option'); o.value = value; o.textContent = text; group.append(o) }
    select.append(group)
  }
  addGroup('Nets', nets.filter((n) => [...items.values()].some((i) => i.net === n.id)).map((n) => [`net:${n.id}`, n.name]))
  addGroup('Kinds', (Object.keys(TYPE_TEXT) as ItemType[]).filter((t) => used.has(t)).map((t) => [`type:${t}`, TYPE_TEXT[t][0]]))
  for (const t of Object.keys(TYPE_TEXT) as ItemType[]) addGroup(TYPE_TEXT[t][0], [...items.values()].filter((i) => i.type === t).map((i) => [i.id, i.name]))
  const defaultName = `${doc.name} · ${sizeText}`
  const defaultText = 'Select a part, wire or silver joint, or a net in the menu, to see what it is and what it joins.'
  function matches(value: Inspectable) {
    if (selectedId === 'all') return true
    if (selectedId.startsWith('type:')) return value.type === selectedId.slice(5)
    if (selectedId.startsWith('net:')) return value.net === selectedId.slice(4)
    return value.id === selectedId || value.related.has(selectedId) || !!items.get(selectedId)?.related.has(value.id)
  }
  function inspect(id: string, persist = true) {
    const known = items.has(id) || id === 'all' || (id.startsWith('type:') && used.has(id.slice(5) as ItemType)) || (id.startsWith('net:') && nets.some((n) => n.id === id.slice(4)))
    selectedId = known ? id : 'all'
    select.value = selectedId
    const chosen = items.get(selectedId)
    const group = selectedId.startsWith('type:') ? TYPE_TEXT[selectedId.slice(5) as ItemType] : null
    const net = selectedId.startsWith('net:') ? nets.find((n) => n.id === selectedId.slice(4)) : null
    detailName.textContent = chosen?.name ?? group?.[0] ?? net?.name ?? defaultName
    detailText.textContent = chosen?.detail ?? group?.[1] ?? (net ? `Everything on ${net.name}: its tracks, jumpers, leads and joints.` : defaultText)
    for (const value of items.values()) for (const object of value.objects) {
      if (value.id === 'board') continue
      const active = matches(value)
      // a board's plate has two materials (its faces, its edge): each gets its own copy to fade
      type M = THREE.MeshStandardMaterial
      const base = (object.userData.baseMaterial ?? object.material) as M | M[]
      object.userData.baseMaterial = base
      if (!object.userData.inspectMaterial) object.userData.inspectMaterial = Array.isArray(base) ? base.map((b) => b.clone()) : base.clone()
      const copy = object.userData.inspectMaterial as M | M[]
      object.material = copy
      for (const m of Array.isArray(copy) ? copy : [copy]) {
        const see = !active || !!value.optional
        if (m.transparent !== see) { m.transparent = see; m.needsUpdate = true } // an opaque shader ignores opacity
        m.opacity = !active ? 0.16 : value.optional ? 0.5 : 1
        m.depthWrite = active && !value.optional
        m.emissive.copy(active && selectedId !== 'all' ? colour('--foreground') : new THREE.Color(0))
        m.emissiveIntensity = active && selectedId !== 'all' ? 0.12 : 0
      }
    }
    for (const l of labels) {
      const value = l.id ? items.get(l.id) : null
      l.el.style.opacity = selectedId === 'all' || (value && matches(value)) ? (value?.optional ? '0.5' : '1') : '0.3'
      l.el.classList.toggle('selected', l.id === selectedId)
    }
    dirty = true
    if (persist) save()
  }
  select.addEventListener('change', () => inspect(select.value), { signal: events.signal })
  const raycaster = new THREE.Raycaster(), pointer = new THREE.Vector2()
  let down: { x: number; y: number } | null = null
  renderer.domElement.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY } }, { signal: events.signal })
  renderer.domElement.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) { down = null; return }
    down = null
    const rect = renderer.domElement.getBoundingClientRect()
    pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1)
    raycaster.setFromCamera(pointer, camera)
    const hit = raycaster.intersectObjects(pickables, false).find((h) => {
      const m = [(h.object as THREE.Mesh).material].flat()[0] as THREE.Material
      return m.opacity > 0.2 || selectedId === 'all' // not what the selection has faded out
    })
    inspect(hit?.object.userData.itemId ?? 'all')
  }, { signal: events.signal })

  // ---------------------------------------------------------------------------------- camera and views
  const bounds = new THREE.Box3().setFromObject(assembly)
  for (const l of labels) bounds.expandByPoint(l.position) // and room for the labels
  const centre = bounds.getCenter(new THREE.Vector3()).setZ(0)
  function save() {
    try {
      localStorage.setItem(storageKey, JSON.stringify({ side, camera: camera.position.toArray(), target: controls.target.toArray(), zoom: camera.zoom }))
    } catch { /* storage is optional */ }
  }
  function view(which: PerfboardSide, animated = true) {
    side = which
    const target = centre.clone()
    const destination = target.clone().add(new THREE.Vector3(-16, -27, which === 'top' ? 84 : -84))
    for (const b of root.querySelectorAll<HTMLButtonElement>('[data-side]')) b.setAttribute('aria-pressed', String(b.dataset.side === which))
    if (animated && !reducedMotion) tween = { from: camera.position.clone(), to: destination, fromTarget: controls.target.clone(), target, start: performance.now() }
    else { camera.position.copy(destination); controls.target.copy(target); camera.zoom = 1; camera.updateProjectionMatrix(); controls.update(); dirty = true }
    updateSideLabel()
  }
  for (const b of root.querySelectorAll<HTMLButtonElement>('[data-side]')) {
    b.addEventListener('click', () => { view(b.dataset.side === 'bottom' ? 'bottom' : 'top'); save() }, { signal: events.signal })
  }
  function updateSideLabel() {
    const now: PerfboardSide = camera.position.z >= controls.target.z ? 'top' : 'bottom'
    sideLabel.textContent = (now === 'top' ? doc.sides?.top : doc.sides?.bottom) ?? (now === 'top' ? 'Top side' : 'Underside')
  }
  function resize() {
    const width = stage.clientWidth, height = stage.clientHeight
    if (!width || !height) return
    renderer.setSize(width, height, false)
    const aspect = width / height
    camera.updateMatrixWorld()
    const b = bounds.clone().applyMatrix4(camera.matrixWorldInverse)
    const c = centre.clone().applyMatrix4(camera.matrixWorldInverse)
    const span = Math.max(Math.abs(b.min.y - c.y), Math.abs(b.max.y - c.y)) + 6
    const fitted = Math.max(span, (Math.max(Math.abs(b.min.x - c.x), Math.abs(b.max.x - c.x)) + 8) / aspect)
    camera.left = -fitted * aspect; camera.right = fitted * aspect; camera.top = fitted; camera.bottom = -fitted
    camera.updateProjectionMatrix(); dirty = true
    projectLabels()
  }
  const resizeObserver = new ResizeObserver(resize)
  resizeObserver.observe(stage)
  function recolour() {
    for (const m of materials) m.color.copy(colour(m.userData.css))
    for (const value of items.values()) for (const o of value.objects) {
      const base = [o.userData.baseMaterial ?? []].flat() as THREE.MeshStandardMaterial[]
      const copy = [o.userData.inspectMaterial ?? []].flat() as THREE.MeshStandardMaterial[]
      base.forEach((b, i) => { if (b.userData.css && copy[i]) copy[i].color.copy(colour(b.userData.css)) })
    }
    dirty = true
  }
  const themeObserver = new MutationObserver(recolour)
  themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['style', 'class', 'data-theme'] })
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', recolour, { signal: events.signal })
  view(side, false)
  resize()
  if (Array.isArray(initial.camera) && initial.camera.length === 3 && initial.camera.every(Number.isFinite)) {
    camera.position.fromArray(initial.camera)
    if (Array.isArray(initial.target) && initial.target.length === 3 && initial.target.every(Number.isFinite)) controls.target.fromArray(initial.target)
    camera.zoom = typeof initial.zoom === 'number' && Number.isFinite(initial.zoom) ? THREE.MathUtils.clamp(initial.zoom, 0.6, 8) : 1
    camera.updateProjectionMatrix(); controls.update()
  }
  inspect('all', false)

  function projectLabels() {
    const width = stage.clientWidth, height = stage.clientHeight
    const placed: { left: number; right: number; top: number; bottom: number }[] = []
    const visibleSide: PerfboardSide = camera.position.z >= controls.target.z ? 'top' : 'bottom'
    for (const l of labels) {
      if (l.side && l.side !== visibleSide) { l.el.hidden = true; continue }
      const q = l.position.clone().project(camera)
      l.el.hidden = false
      const x = ((q.x + 1) * width) / 2, y = ((1 - q.y) * height) / 2
      l.el.style.left = `${x}px`; l.el.style.top = `${y}px`
      const w = l.el.offsetWidth, h = l.el.offsetHeight
      const r = { left: x - w / 2, right: x + w / 2, top: y - h / 2, bottom: y + h / 2 }
      let visible = q.z > -1 && q.z < 1 && r.left > 2 && r.right < width - 2 && r.top > 30 && r.bottom < height - 24
      if (visible && placed.some((o) => r.left < o.right + 6 && r.right > o.left - 6 && r.top < o.bottom + 3 && r.bottom > o.top - 3)) visible = false
      l.el.hidden = !visible
      if (visible) placed.push(r)
    }
  }
  function animate(now: number) {
    if (disposed) return
    animationFrame = requestAnimationFrame(animate)
    if (tween) {
      const t = THREE.MathUtils.clamp((now - tween.start) / 650, 0, 1), eased = t * t * (3 - 2 * t)
      // arc round the board instead of passing the camera through it
      const from = new THREE.Spherical().setFromVector3(tween.from.clone().sub(tween.fromTarget))
      const to = new THREE.Spherical().setFromVector3(tween.to.clone().sub(tween.target))
      let delta = to.theta - from.theta
      if (delta > Math.PI) delta -= 2 * Math.PI
      if (delta < -Math.PI) delta += 2 * Math.PI
      controls.target.lerpVectors(tween.fromTarget, tween.target, eased)
      camera.position.setFromSpherical(new THREE.Spherical(THREE.MathUtils.lerp(from.radius, to.radius, eased), THREE.MathUtils.lerp(from.phi, to.phi, eased), from.theta + delta * eased)).add(controls.target)
      dirty = true
      updateSideLabel()
      if (t === 1) { tween = null; save() }
    }
    controls.update()
    if (dirty) { renderer.render(scene, camera); projectLabels(); dirty = false }
  }
  loading.hidden = true
  animationFrame = requestAnimationFrame(animate)
  // read-only, for targeted checks in the browser (as perfboard.ts's __perfboard)
  ;(root as HTMLDivElement & { __perfboardLayout?: unknown }).__perfboardLayout = {
    items, joints: [...items.values()].filter((i) => i.type === 'solder').map((i) => i.name), selected: () => selectedId,
    /** Frame one item (its meshes' box) at a zoom: for checking a detail. */
    focus(id: string, zoom = 4, which: PerfboardSide = side) {
      const v = items.get(id)
      if (!v?.objects.length) return false
      const b = new THREE.Box3(); for (const o of v.objects) b.expandByObject(o)
      const c = b.getCenter(new THREE.Vector3())
      tween = null
      controls.target.copy(c)
      camera.position.copy(c).add(new THREE.Vector3(-16, -27, which === 'top' ? 84 : -84))
      camera.zoom = zoom; camera.updateProjectionMatrix(); controls.update(); dirty = true
      return true
    },
  }
  renderer.domElement.addEventListener('webglcontextlost', (e) => { e.preventDefault(); loading.hidden = false; loading.textContent = '3D paused. Reload to restore the board.' }, { signal: events.signal })

  return () => {
    disposed = true
    cancelAnimationFrame(animationFrame)
    events.abort()
    resizeObserver.disconnect()
    themeObserver.disconnect()
    controls.dispose()
    const geometries = new Set<THREE.BufferGeometry>(), owned = new Set<THREE.Material>(materials)
    scene.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return
      geometries.add(o.geometry)
      for (const m of Array.isArray(o.material) ? o.material : [o.material]) owned.add(m)
      for (const m of [o.userData.inspectMaterial ?? []].flat()) owned.add(m)
    })
    geometries.forEach((g) => g.dispose())
    owned.forEach((m) => m.dispose())
    renderer.dispose()
    renderer.forceContextLoss()
    renderer.domElement.remove()
    probe.remove()
    labelsLayer.replaceChildren()
    select.querySelectorAll('[data-perfboard-options]').forEach((g) => g.remove())
    delete (root as HTMLDivElement & { __perfboardLayout?: unknown }).__perfboardLayout
  }
}
