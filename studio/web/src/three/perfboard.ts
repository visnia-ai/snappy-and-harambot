import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { addElectronicsBoards } from './electronicsBoards'

/*
 * Wiring study, not manufacturing CAD or a validated assembly.
 * Sources: the hub build guide, hub_build.html, not in the repository (wire types, pin functions,
 * exposed windows, insulated crossings, three splices, 1000 uF capacitor);
 * robots/harambot-v1.1/CLAUDE.md and mico_robot.py (2026-10-29 board and mounts);
 * robots/harambot-v1.1/electronics.json (five chains, 19 servos, no tail);
 * parts/ELECTRONICS.md and PARTS.md (292253-3 2 mm headers, Waveshare D/V/G,
 * separate UBEC). The XT30 input follows the supplied guide without the
 * inline fuse proposed in the shared sheet. The older 5264/FE-URT-1 entries in the
 * robot electronics JSON are superseded for this guide-based proposal.
 * https://www.te.com/en/product-292253-3.html confirms 2 mm right-angle header.
 * https://docs.waveshare.com/Bus_Servo_Adapter_A/FAQ confirms D/V/G functions.
 *
 * NEW layout: three upper and two lower ports; one common positive rail,
 * two ground rails and two data rails. All conductor routes are explicit.
 * No crab standoff holes, no sixth/tail port. The capacitor is off-board:
 * guide's 8 mm diameter exceeds CAD's 6 mm component-height allowance.
 * Four 2.2 mm holes are 3 mm from the edges, on a 46 x 22 mm pattern.
 * Wire outside diameters, connector bodies, cut lengths and lead paths are
 * illustrative. Actual mating/polarity, battery-wall gap, crossings and
 * strain relief need physical validation. Does not modify the robot CAD.
 * Pi/bonnet drawing dimensions and the current front-chest IMU orientation come
 * from mico_robot.py and CLAUDE.md. The expanded scene is a wiring layout.
 * Pin references: raspberrypi.com/documentation/computers/raspberry-pi.html;
 * learn.adafruit.com/adafruit-9-dof-orientation-imu-fusion-breakout-bno085/pinouts.
 */


type Point2 = [number, number]
type Point3 = [number, number, number]
type Net = 'plus' | 'ground' | 'data' | '5v' | '3v3' | 'sda' | 'scl' | 'tx' | 'rx'
type ItemType = 'component' | 'port' | 'splice' | 'power' | 'signal' | 'jumper' | 'harness' | 'solder' | 'power5v' | 'i2c' | 'uart'
type Side = 'solder' | 'components'
type PickMesh = THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial | THREE.MeshStandardMaterial[]>
interface Inspectable { id: string; name: string; detail: string; type: ItemType; net: Net | null; objects: PickMesh[]; related: string[] }
interface ViewState { selectedId?: string; side?: Side; camera?: Point3; target?: Point3; zoom?: number }
interface Tween { from: THREE.Vector3; to: THREE.Vector3; fromTarget: THREE.Vector3; target: THREE.Vector3; start: number; duration: number }
interface Joint { id: string; net: Net; x: number; y: number; z: number; coordinate: string; role: string }
interface WireRoute { id: string; net: Net | null; type: ItemType; radius: number; points: Point3[] }
interface WindowRecord { id: string; net: Net; x: number; y: number; length: number }
interface CircuitPoint { net: Net; x: number; y: number; kind: string }
interface Bounds { left: number; right: number; top: number; bottom: number }
interface Port { id: string; name: string; x: number; y: number; facing: 1 | -1; count: number }
interface Connection { id: string; from: string; fromPin: string; to: string; toPin: string; net: Net; type: ItemType; gauge: string }
interface PerfboardManifest {
  version: number
  board: { width: number; height: number; thickness: number; pitch: number; mounts: Point2[]; mountDiameter: number }
  ports: Omit<Port, 'name'>[]
  joints: Joint[]; wireRoutes: WireRoute[]; windowRecords: WindowRecord[]; circuitry: CircuitPoint[]
  items: Map<string, Inspectable>
  connections: Connection[]
  boards: { id: string; width: number; height: number }[]
  project(id: string): { x: number; y: number } | null
  view(): { side: Side; selectedId: string; camera: number[]; zoom: number }
  renderInfo(): { calls: number; triangles: number }
}
interface PerfboardElement extends HTMLDivElement { __perfboard?: PerfboardManifest }

export function mountPerfboard(root: HTMLDivElement): () => void {
  const get = <T extends HTMLElement>(selector: string): T => {
    const el = root.querySelector<T>(selector)
    if (!el) throw new Error(`Missing perfboard element: ${selector}`)
    return el
  }
  const stage = get<HTMLDivElement>('.hp-stage');
  const select = get<HTMLSelectElement>('.hp-inspect');
  const detailName = get<HTMLSpanElement>('.hp-detail-name');
  const detailText = get<HTMLSpanElement>('.hp-detail-text');
  const labelsLayer = get<HTMLDivElement>('.hp-labels');
  const loading = get<HTMLDivElement>('.hp-loading');
  const storageKey = 'harambot-electronics:v2'
  let initialState: ViewState = {}
  try { initialState = JSON.parse(localStorage.getItem(storageKey) || '{}') || {} } catch { /* storage is optional */ }
  let selectedId = 'all';
  let side: Side = initialState.side === 'components' ? 'components' : 'solder';
  let disposed = false;
  let dirty = true;
  let tween: Tween | null = null;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const events = new AbortController();
  let animationFrame = 0;

  function save() {
    try {
      localStorage.setItem(storageKey, JSON.stringify({
        selectedId, side, camera: camera.position.toArray(), target: controls.target.toArray(), zoom: camera.zoom
      }))
    } catch { /* storage is optional */ }
  }

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-42, 42, 29, -29, 0.1, 600);
  camera.up.set(0, 1, 0);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.25;
  renderer.domElement.className = 'hp-canvas';
  renderer.domElement.setAttribute('role', 'img');
  renderer.domElement.setAttribute('aria-label', 'Rotatable Harambot electronics: five-port power hub, Waveshare servo adapter, Raspberry Pi 3 A+ with Adafruit bonnet, BNO085 IMU, and their power, UART and I2C wiring. Inspect menu provides connection and pin details.');
  stage.prepend(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.enablePan = true;
  controls.minZoom = 0.6;
  controls.maxZoom = 6;
  controls.target.set(14, 2, 0);
  controls.addEventListener('change', () => { dirty = true; updateSideLabel(); });
  controls.addEventListener('start', () => { tween = null; });
  controls.addEventListener('end', save);

  scene.add(new THREE.HemisphereLight(0xffffff, 0x6c7888, 2.0));
  for (const [x, y, z, intensity] of [[-30, 45, 70, 3.5], [40, 20, -70, 4.5], [-35, -25, -20, 1.5]]) {
    const light = new THREE.DirectionalLight(0xffffff, intensity);
    light.position.set(x, y, z);
    scene.add(light);
  }

  const colourCanvas = document.createElement('canvas');
  colourCanvas.width = colourCanvas.height = 1;
  const colourContext = colourCanvas.getContext('2d', { willReadFrequently: true })!;
  const colourProbe = document.createElement('span');
  colourProbe.style.display = 'none';
  root.append(colourProbe);
  function colour(token: string) {
    colourProbe.style.color = `var(${token})`;
    colourContext.clearRect(0, 0, 1, 1);
    colourContext.fillStyle = getComputedStyle(colourProbe).color;
    colourContext.fillRect(0, 0, 1, 1);
    const pixel = colourContext.getImageData(0, 0, 1, 1).data;
    return new THREE.Color().setRGB(pixel[0] / 255, pixel[1] / 255, pixel[2] / 255, THREE.SRGBColorSpace);
  }
  const materials: THREE.MeshStandardMaterial[] = [];
  function material(token: string, properties: THREE.MeshStandardMaterialParameters = {}) {
    const m = new THREE.MeshStandardMaterial({ color: colour(token), roughness: 0.55, ...properties });
    m.userData.token = token;
    materials.push(m);
    return m;
  }
  const pcbMat = material('--hp-board', { roughness: 0.82 });
  const edgeMat = material('--hp-edge', { roughness: 0.85 });
  const padMat = material('--hp-gold', { metalness: 0.7, roughness: 0.43, side: THREE.DoubleSide });
  const solderMat = material('--hp-solder', { metalness: 0.85, roughness: 0.29 });
  const redMat = material('--hp-red', { roughness: 0.52 });
  const blackMat = material('--hp-black', { roughness: 0.62 });
  const purpleMat = material('--hp-purple', { roughness: 0.55 });
  const shellMat = material('--hp-shell', { roughness: 0.75 });
  const capMat = material('--hp-cap', { metalness: 0.18, roughness: 0.35 });
  const stripeMat = material('--hp-stripe', { metalness: 0.4, roughness: 0.45 });
  const shrinkMat = material('--hp-shrink', { roughness: 0.9 });
  const xtMat = material('--hp-xt', { roughness: 0.65 });
  const bonnetMat = material('--hp-bonnet', { roughness: 0.8 });
  const imuMat = material('--hp-imu', { roughness: 0.7 });
  const traceMat = material('--hp-trace', { metalness: 0.35, roughness: 0.7 });
  const fiveVoltMat = material('--hp-5v', { roughness: 0.55 });
  const sdaMat = material('--hp-sda', { roughness: 0.55 });
  const sclMat = material('--hp-scl', { roughness: 0.55 });
  const txMat = material('--hp-tx', { roughness: 0.55 });
  const rxMat = material('--hp-rx', { roughness: 0.55 });


  const assembly = new THREE.Group();
  scene.add(assembly);
  const items = new Map<string, Inspectable>();
  const pickables: PickMesh[] = [];
  const labels: { el: HTMLSpanElement; position: THREE.Vector3; id: string }[] = [];
  const joints: Joint[] = [];
  const wireRoutes: WireRoute[] = [];
  const windowRecords: WindowRecord[] = [];
  const circuitry: CircuitPoint[] = [];
  const connections: Connection[] = [];
  let serial = 0;
  function item(id: string, name: string, detail: string, type: ItemType = 'component', net: Net | null = null, related: string[] = []): Inspectable {
    const value: Inspectable = { id, name, detail, type, net, objects: [], related };
    items.set(id, value);
    return value;
  }
  function attach(mesh: PickMesh, value: Inspectable, parent: THREE.Object3D = assembly, pickable = true) {
    parent.add(mesh);
    if (value) {
      mesh.userData.itemId = value.id;
      value.objects.push(mesh);
      if (pickable) pickables.push(mesh);
    }
    return mesh;
  }
  function box(w: number, h: number, d: number, xyz: Point3, m: THREE.MeshStandardMaterial, value: Inspectable, parent?: THREE.Object3D) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m);
    mesh.position.set(...xyz);
    return attach(mesh, value, parent);
  }
  function cylinder(radius: number, length: number, xyz: Point3, m: THREE.MeshStandardMaterial, value: Inspectable, axis: 'x' | 'y' | 'z' = 'z') {
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, length, 32), m);
    if (axis === 'z') mesh.rotation.x = Math.PI / 2;
    if (axis === 'x') mesh.rotation.z = Math.PI / 2;
    mesh.position.set(...xyz);
    return attach(mesh, value);
  }
  function line(points: Point3[], radius: number, m: THREE.MeshStandardMaterial, value: Inspectable, options: { record?: boolean } = {}) {
    const v = points.map(p => new THREE.Vector3(...p));
    const curve = v.length === 2 ? new THREE.LineCurve3(v[0], v[1]) : new THREE.CatmullRomCurve3(v, false, 'centripetal', 0.3);
    const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(4, points.length * 10), radius, 10, false), m);
    attach(mesh, value);
    if (options.record !== false) wireRoutes.push({ id: value.id, net: value.net, type: value.type, radius, points });
    return mesh;
  }
  function pointLabel(text: string, position: Point3, id: string, quiet = false) {
    const el = document.createElement('span');
    el.className = 'hp-label text-small' + (quiet ? ' quiet' : '');
    el.textContent = text;
    labelsLayer.append(el);
    labels.push({ el, position: new THREE.Vector3(...position), id });
  }

  const board = item('board', 'Power hub · 52 × 28 mm', 'Five servo chains; 2 mm perfboard pitch and four Ø2.2 mm fixings on a 46 × 22 mm grid. Solder faces the battery wall in the current CAD. Wire clearance, crossings and assembly routes remain to validate.');
  const outline = new THREE.Shape();
  const W = 26, H = 14, R = 0.65;
  outline.moveTo(-W + R, -H);
  outline.lineTo(W - R, -H); outline.quadraticCurveTo(W, -H, W, -H + R);
  outline.lineTo(W, H - R); outline.quadraticCurveTo(W, H, W - R, H);
  outline.lineTo(-W + R, H); outline.quadraticCurveTo(-W, H, -W, H - R);
  outline.lineTo(-W, -H + R); outline.quadraticCurveTo(-W, -H, -W + R, -H);
  const mounts: Point2[] = [[-23, -11], [23, -11], [-23, 11], [23, 11]];
  const pads: Point2[] = [];
  for (let column = 1;column <= 25;column++) for (let row = 1;row <= 13;row++) {
    const x = (column - 13) * 2, y = (row - 7) * 2;
    if (mounts.some(([mx, my]) => Math.hypot(x - mx, y - my) < 2.05)) continue;
    const hole = new THREE.Path(); hole.absarc(x, y, 0.4, 0, Math.PI * 2, true); outline.holes.push(hole);
    pads.push([x, y]);
  }
  for (const [x, y] of mounts) {
    const hole = new THREE.Path(); hole.absarc(x, y, 1.1, 0, Math.PI * 2, true); outline.holes.push(hole);
  }
  const boardGeometry = new THREE.ExtrudeGeometry(outline, { depth: 1.6, bevelEnabled: false, curveSegments: 12 });
  boardGeometry.translate(0, 0, -0.8);
  attach(new THREE.Mesh(boardGeometry, [pcbMat, edgeMat]), board);
  const annuli = new THREE.InstancedMesh(new THREE.RingGeometry(0.4, 0.72, 16), padMat, pads.length * 2);
  const matrix = new THREE.Matrix4(); let padIndex = 0;
  for (const [x, y] of pads) for (const z of [-0.818, 0.818]) {
    matrix.makeTranslation(x, y, z); annuli.setMatrixAt(padIndex++, matrix);
  }
  attach(annuli, board);
  for (const [x, y] of mounts) {
    const ring = new THREE.Mesh(new THREE.RingGeometry(1.1, 1.25, 32), edgeMat);
    ring.material = edgeMat.clone(); ring.material.side = THREE.DoubleSide;
    ring.position.set(x, y, -0.825); attach(ring, board);
  }

  const NET_NAME: Record<Net, string> = { plus: '+7.4 V', ground: 'GND', data: 'DATA', '5v': '+5 V', '3v3': '+3.3 V', sda: 'SDA', scl: 'SCL', tx: 'TXD', rx: 'RXD' };
  const NET_MAT: Record<Net, THREE.MeshStandardMaterial> = { plus: redMat, ground: blackMat, data: purpleMat, '5v': fiveVoltMat, '3v3': redMat, sda: sdaMat, scl: sclMat, tx: txMat, rx: rxMat };
  function padName(x: number, y: number) { return `C${Math.round(x / 2 + 13)} R${Math.round(y / 2 + 7)}`; }
  function joint(x: number, y: number, net: Net, role: string, z = -1.14, onBoard = true) {
    const id = `joint-${++serial}`;
    const coordinate = onBoard ? padName(x, y) : 'off-board';
    const value = item(id, `${NET_NAME[net]} solder · ${coordinate}`, `${role}. Tin the exposed conductor and pad; retain insulation between solder windows.`, 'solder', net);
    const blob = new THREE.Mesh(new THREE.SphereGeometry(0.76, 16, 10), solderMat);
    blob.position.set(x, y, z); blob.scale.z = 0.5;
    attach(blob, value);
    joints.push({ id, net, x, y, z, coordinate, role });
    if (onBoard) circuitry.push({ net, x, y, kind: 'joint' });
    return value;
  }
  function bridge(points: Point2[], net: Net, name: string) {
    const value = item(`bridge-${++serial}`, `${name} · solder bridge`, `${points.map(([x, y]) => padName(x, y)).join(' → ')} · ${NET_NAME[net]}. Bare tinned lead soldered at each pad; no neighbouring pins joined.`, 'solder', net);
    line(points.map(([x, y]) => [x, y, -1.18]), 0.3, solderMat, value);
    for (const [x, y] of points) joint(x, y, net, name);
    return value;
  }
  function rail(id: string, name: string, net: Net, y: number, windows: number[], type: 'power' | 'signal', end: Point3) {
    const radius = type === 'power' ? 1.0 : 0.5;
    const value = item(id, name, `${type === 'power' ? '18' : '26'} AWG silicone · ${NET_NAME[net]}. Strip 2 mm windows at ${windows.map(x => padName(x, y)).join(', ')}; leave the rest insulated. Cut length is illustrative.`, type, net);
    const sorted = [...windows].sort((a, b) => a - b);
    const z = type === 'power' ? -2.05 : -1.7;
    let cursor = -18;
    for (const x of sorted) {
      if (x - 1 > cursor) line([[cursor, y, z], [x - 1, y, z]], radius, NET_MAT[net], value);
      line([[x - 1, y, z], [x + 1, y, z]], type === 'power' ? 0.6 : 0.25, solderMat, value);
      joint(x, y, net, `${name} stripped window`, z - 0.1);
      windowRecords.push({ id, net, x, y, length: 2 });
      cursor = x + 1;
    }
    // Upper runs turn inward before the upper-right mounting hole at (23,11).
    const stop = y === 10 ? 17 : y === 12 ? 15 : 25;
    if (cursor < stop) line([[cursor, y, z], [stop, y, z]], radius, NET_MAT[net], value);
    const departure: Point3[] = y === 10 ?
      [[17, 10, z], [18, 9, -2.5], [20, 6, -2.8], [26, 6, -2.8], [30, end[1], end[2] - 0.8], end] :
      y === 12 ?
        [[15, 12, z], [17, 11, -2.5], [18, 8, -4.6], [26, 8, -4.6], [30, end[1], end[2] - 0.8], end] :
        [[25, y, z], [28, y, -2.5], [30, end[1], end[2] - 0.8], end];
    line(departure, radius, NET_MAT[net], value);
    return value;
  }

  const ports: Port[] = [
    { id: 'arm-l', name: 'Left arm', x: -12, y: 6, facing: 1, count: 3 },
    { id: 'neck', name: 'Neck', x: 0, y: 6, facing: 1, count: 3 },
    { id: 'arm-r', name: 'Right arm', x: 12, y: 6, facing: 1, count: 3 },
    { id: 'leg-l', name: 'Left leg', x: -12, y: -2, facing: -1, count: 5 },
    { id: 'leg-r', name: 'Right leg', x: 12, y: -2, facing: -1, count: 5 }
  ];

  const G_TOP = 10, G_BOTTOM = -6, D_TOP = 12, D_BOTTOM = -8, V_ROW = 2;
  rail('v-rail', '+ rail · red 18 AWG', 'plus', V_ROW, [-12, 0, 12], 'power', [32, 7, -3]);
  rail('g-top', 'Upper ground rail · black 18 AWG', 'ground', G_TOP, [-10, 2, 14], 'power', [32, 0, -3]);
  rail('g-bottom', 'Lower ground rail · black 18 AWG', 'ground', G_BOTTOM, [-14, 10], 'power', [32, 0, -3]);
  rail('d-top', 'Upper data rail · purple 26 AWG', 'data', D_TOP, [-14, -2, 10], 'signal', [32, -7, -3]);
  rail('d-bottom', 'Lower data rail · purple 26 AWG', 'data', D_BOTTOM, [-10, 14], 'signal', [32, -7, -3]);

  for (const p of ports) {
    const { x, y, facing: s } = p;
    const value = item(p.id, `${p.name} · ${p.count} servos`, `TE 292253-3 · AMP CT, 2 mm, 3 pins. Pin 1 DATA · pin 2 +7.4 V · pin 3 GND. Mirrored footprint on the lower edge; verify against the physical connector.`, 'port');
    // A simplified instructional connector, not a downloaded mechanical model.
    box(7.8, 3.8, 0.7, [x, y + s * 1.9, 1.2], shellMat, value);
    box(7.8, 3.8, 0.65, [x, y + s * 1.9, 4.45], shellMat, value);
    for (const dx of [-3.55, 3.55]) box(0.7, 3.8, 3.8, [x + dx, y + s * 1.9, 2.8], shellMat, value);
    box(7.8, 0.7, 3.8, [x, y, 2.8], shellMat, value);
    for (let pin = 1;pin <= 3;pin++) {
      const net: Net = (['data', 'plus', 'ground'] as const)[pin - 1];
      const px = x + (pin - 2) * 2 * s;
      line([[px, y, -1.45], [px, y, 2.55], [px, y + s * 3.5, 2.55]], 0.3, solderMat, value, { record: false });
      const endY = net === 'ground' ? y + s * 4 : y + s * (net === 'plus' ? -2 : 2);
      const pts: Point2[] = [[px, y]];
      for (let step = 1;step <= Math.abs((endY - y) / 2);step++) pts.push([px, y + Math.sign(endY - y) * step * 2]);
      bridge(pts, net, `${p.name} pin ${pin}`);
      const targetY = net === 'data' ? (s === 1 ? D_TOP : D_BOTTOM) : net === 'plus' ? V_ROW : (s === 1 ? G_TOP : G_BOTTOM);
      if (net !== 'ground') {
        const targetZ = net === 'plus' ? -2.05 : -1.7;
        const wire = item(`${p.id}-${net}`, `${p.name} · ${net === 'data' ? 'purple' : 'red'} 26 AWG jumper`, `${padName(px, endY)} → ${padName(px, targetY)} · ${NET_NAME[net]}. ${net === 'data' ? 'Insulated arch crosses the black ground rail without contact.' : 'Short silicone jumper from pin 2 to the common 18 AWG positive rail.'} Approx. 6 mm cut length; fit and trim in assembly.`, net === 'data' ? 'signal' : 'jumper', net);
        const route: Point3[] = net === 'data' ?
          [[px, endY, -1.3], [px, endY + s * 0.8, -3.8], [px, targetY - s * 0.8, -3.8], [px, targetY, targetZ]] :
          [[px, endY, -1.3], [px, (endY + targetY) / 2, -2.9], [px, targetY, targetZ]];
        line(route, 0.5, NET_MAT[net], wire);
      }
    }
    // The mating plug and a short representative servo cable, not full limb routing.
    const harness = item(`harness-${p.id}`, `${p.name} · AMP2.0-3P cable`, `3-conductor Feetech servo cable to a ${p.count}-servo daisy chain. Connector pitch 2 mm; use the actual servo cable, not a 2.5 mm 5264 plug. Wire gauge and full limb length must be verified on the cable in hand.`, 'harness');
    const plugY = y + s * 5.3;
    box(7.8, 3, 3.2, [x, plugY, 2.7], shellMat, harness);
    box(2.3, 1.6, 0.5, [x, plugY, 4.55], shellMat, harness);
    for (let pin = 1;pin <= 3;pin++) {
      const net: Net = (['data', 'plus', 'ground'] as const)[pin - 1], px = x + (pin - 2) * 2 * s;
      const endY = y + s * 14;
      line([[px, plugY + s * 1.2, 2.6], [px, plugY + s * 4, 2.6], [px + (x / 12) * 0.8, endY, 1.7]], 0.48, NET_MAT[net], harness);
    }
    pointLabel(`${p.name} · ${p.count}`, [s < 0 ? x + Math.sign(x) * 4 : x, y + s * 16.3, 0], p.id);
  }

  // Off-board, heat-shrunk star junctions. No direct XT30 feed to the adapter.
  for (const [net, y] of [['plus', 7], ['ground', 0], ['data', -7]] as [Net, number][]) {
    const value = item(`splice-${net}`, `${NET_NAME[net]} splice · heat-shrink`, net === 'plus' ? '18 AWG positive rail + XT30 red + adapter V (26 AWG) + UBEC input red (22 AWG). 5 V output never joins this battery-voltage net.' : net === 'ground' ? 'Both 18 AWG ground rails + XT30 black + adapter G + capacitor negative + UBEC input ground.' : 'Both purple 26 AWG data rails + adapter D. Separate from power and ground.', 'splice', net);
    cylinder(1.3, 5, [32.8, y, -3], shrinkMat, value, 'x');
    pointLabel(net === 'plus' ? '+' : net === 'ground' ? '−' : 'D', [32.8, y, -5.1], value.id, true);
  }

  const input = item('xt30', 'XT30 input · +7.4 V', '18 AWG red / black pigtail to the +7.4 V and ground splices; supplied pigtail gauge may differ. XT30 is the power connector. One power source at a time.', 'power');
  box(7.5, 7.5, 4, [48, 8, -2], xtMat, input);
  for (const y of [6.2, 9.8]) {
    cylinder(1.0, 0.1, [48, y, -4.06], solderMat, input);
  }
  line([[35.3, 7, -3], [39, 7, -3], [42, 9.5, -2], [44.2, 9.5, -2]], 1.0, redMat, input);
  line([[35.3, 0, -3], [40, 0, -3], [42, 6.2, -2], [44.2, 6.2, -2]], 1.0, blackMat, input);
  pointLabel('XT30', [48, 15, -2], input.id);

  const ubec = item('ubec', 'UBEC input · red / black 22 AWG', 'Input: battery +7.4 V and GND from their splices. Set the regulator to 5 V; its separate 5 V / GND output goes to the Pi bonnet. Shown off-board; body and lead lengths are schematic.', 'component');
  box(10, 7, 3.5, [47, -17, -2.5], shrinkMat, ubec);
  line([[35.3, 7, -3], [39, 5, -7], [40, -10, -6], [42, -15.5, -2.5]], 0.72, redMat, ubec);
  line([[35.3, 0, -3], [37, -3, -7], [38, -12, -6], [42, -18.5, -2.5]], 0.72, blackMat, ubec);
  pointLabel('UBEC → 5 V', [48, -24, -2.5], ubec.id);

  const adapter = item('adapter', 'Waveshare servo adapter', 'Bus Servo Adapter (A). Converts the Pi’s UART TX/RX into the servos’ shared half-duplex TTL DATA signal. D purple → data splice · V red → battery + splice · G black → ground splice (3 × 26 AWG). Servo power comes directly from the hub. UART mode A; its DC jack and power terminal stay unused. Board shape is schematic.', 'signal');
  box(9, 5.5, 1.2, [46, 27, -2], pcbMat, adapter);
  box(6.5, 2.0, 2.0, [46, 25.3, -0.4], shellMat, adapter);
  for (const [net, px, startY] of [['data', 44, -7], ['plus', 46, 7], ['ground', 48, 0]] as [Net, number, number][]) {
    line([[35.3, startY, -3], [37, startY + 2, -7.5], [39 + (px - 44) / 2, 19, -7.5], [px, 24, -1.2]], 0.5, NET_MAT[net], adapter);
  }
  pointLabel('Waveshare servo adapter', [46, 33, -2], adapter.id);

  const cap = item('capacitor', '1000 µF · 16 V low-ESR', 'Guide capacitor: Ø8 × 16 mm. Shown off-board because its diameter exceeds the CAD’s 6 mm component allowance. Positive → + splice; striped negative → ground splice. Placement and strain relief remain to validate.', 'component');
  cylinder(4, 16, [2, -19, 4.8], capMat, cap, 'x');
  for (const x of [-6.05, 10.05]) cylinder(3.9, 0.12, [x, -19, 4.8], stripeMat, cap, 'x');
  // Negative band is near the right-hand end. Both leads exit at that end.
  cylinder(4.03, 2.0, [8.6, -19, 4.8], stripeMat, cap, 'x');
  const capPositive = item('cap-plus', 'Capacitor + · red 26 AWG', 'Unstriped positive lead → +7.4 V splice. The 16 V capacitor is across battery power and ground, never on DATA. Schematic off-board placement.', 'jumper', 'plus');
  const capNegative = item('cap-minus', 'Capacitor − · black 26 AWG', 'Striped negative lead → ground splice. Keep both capacitor leads insulated outside their solder joints. Schematic off-board placement.', 'jumper', 'ground');
  line([[10.1, -20, 4.6], [13, -20, 4.6], [14, -19, 1]], 0.3, solderMat, capPositive);
  line([[10.1, -18, 4.6], [13, -18, 4.6], [15, -17, 1]], 0.3, solderMat, capNegative);
  line([[14, -19, 1], [21, -19, -1], [25, -15, -6], [29, 4, -6], [30.3, 7, -3]], 0.5, redMat, capPositive);
  line([[15, -17, 1], [21, -16, -1], [26, -12, -5], [28, -2, -5], [30.3, 0, -3]], 0.5, blackMat, capNegative);
  pointLabel('1000 µF', [1, -27, 4.8], cap.id);

  const pi = item('pi', 'Raspberry Pi 3 Model A+', 'Head-mounted computer, 65 × 56 mm. The Adafruit bonnet plugs onto its 40-pin GPIO header. The UBEC supplies 5 V; I²C reads the chest IMU, and UART controls servos through the separate Waveshare adapter. Diagram placement is illustrative.');
  const bonnet = item('bonnet', 'Adafruit Perma-Proto bonnet', 'Passive 65 × 30 mm prototyping board on the Pi’s 40-pin header, with an 8.5 mm socket. The visible solder pads carry the same physical pin numbers as the Pi. Power: 5 V / GND; IMU: 3.3 V, GND, SDA, SCL; servo adapter: TXD, RXD, GND.', 'component', null, ['pi']);
  const imu = item('imu', 'IMU · Adafruit BNO085', 'Body orientation and angular velocity. Mounted on the front chest plate between the shoulder-pitch servos, upper STEMMA QT socket toward the neck. VIN takes 3.3 V from the bonnet; GND, SDA and SCL complete its four-wire I²C harness. Board shown 22.86 × 25.4 mm, matching the rotated CAD orientation.');
  const devices = { pi, bonnet, imu };
  const pins = addElectronicsBoards({ pcb: pcbMat, edge: edgeMat, pad: padMat, metal: solderMat, black: blackMat, shell: shellMat, bonnet: bonnetMat, imu: imuMat, trace: traceMat }, (mesh, id) => attach(mesh, devices[id]));
  pointLabel('Raspberry Pi 3 A+', [118, -11, -2], pi.id);
  pointLabel('Adafruit bonnet', [117, 58, -14], bonnet.id);
  pointLabel('IMU · BNO085', [76, -61, -2], imu.id);

  function terminal(reference: string, point: Point3, net: Net, related: string[]) {
    const id = `terminal-${++serial}`;
    const value = item(id, `${reference} · ${NET_NAME[net]}`, `${reference} · ${NET_NAME[net]}. Silver marks the conductor termination; retain insulation up to the joint. Pin numbers are physical GPIO header numbers, not BCM identifiers.`, 'solder', net, related);
    const bead = new THREE.Mesh(new THREE.SphereGeometry(.72, 12, 8), solderMat);
    bead.position.set(...point); bead.scale.z = .5;
    attach(bead, value);
    joints.push({ id, net, x: point[0], y: point[1], z: point[2], coordinate: reference, role: reference });
  }
  function connect(connection: Connection, name: string, detail: string, route: Point3[], radius: number) {
    connections.push(connection);
    const related = [connection.from, connection.to];
    if (related.includes('bonnet')) related.push('pi');
    const value = item(connection.id, name, detail, connection.type, connection.net, related);
    line(route, radius, NET_MAT[connection.net], value);
    terminal(`${connection.from === 'bonnet' ? 'Bonnet' : connection.from.toUpperCase()} ${connection.fromPin}`, route[0], connection.net, related);
    terminal(`${connection.to === 'bonnet' ? 'Bonnet' : connection.to.toUpperCase()} ${connection.toPin}`, route[route.length - 1], connection.net, related);
  }

  // Separate voltage domains: the UBEC's regulated output alone feeds the Pi's 5 V pins.
  connect({ id: 'pi-5v', from: 'ubec', fromPin: 'OUT +5 V', to: 'bonnet', toPin: 'pin 4 · 5 V', net: '5v', type: 'power5v', gauge: '22 AWG' },
    'Pi power · 5 V / 22 AWG', 'UBEC OUT +5 V → bonnet pad linked to Pi physical pin 4 (5 V). 22 AWG silicone, orange in this view to distinguish regulated 5 V from the hub’s red 7.4 V. No battery-voltage connection to the Pi.',
    [[52, -15.5, -2.5], [59, -15.5, -3], [63, -8, -5], [63, 51, -18], [80, 56, -20], pins.gpio[4]], .72);
  connect({ id: 'pi-gnd', from: 'ubec', fromPin: 'OUT GND', to: 'bonnet', toPin: 'pin 6 · GND', net: 'ground', type: 'power5v', gauge: '22 AWG' },
    'Pi power · GND / 22 AWG', 'UBEC output ground → bonnet pad linked to Pi physical pin 6 (GND). 22 AWG black silicone. This is the regulated output’s return lead; input and output are kept visually distinct.',
    [[52, -18.5, -2.5], [61, -18.5, -3], [65, -10, -5], [65, 49, -18], [82, 54, -20], pins.gpio[6]], .72);

  // Waveshare's UART header uses TXD-to-TXD and RXD-to-RXD as labelled by its maker.
  for (const [id, net, adapterPin, piPin, x] of [
    ['uart-tx', 'tx', 'TXD', 8, 44], ['uart-rx', 'rx', 'RXD', 10, 46], ['uart-gnd', 'ground', 'GND', 14, 48],
  ] as [string, Net, string, number, number][]) {
    connect({ id, from: 'adapter', fromPin: adapterPin, to: 'bonnet', toPin: `pin ${piPin}`, net, type: 'uart', gauge: '26 AWG' },
      `UART · ${adapterPin} → Pi pin ${piPin}`, `Waveshare UART ${adapterPin} → bonnet pad linked to Pi physical pin ${piPin}${net === 'tx' ? ' (GPIO14 / TXD)' : net === 'rx' ? ' (GPIO15 / RXD)' : ' (GND)'}. 26 AWG proposed lead. Waveshare mode A uses matching TXD/TXD and RXD/RXD labels; the adapter converts these two signals to the shared purple servo DATA wire.`,
      [[x, 29, -2.8], [x, 35, -5], [58 + (x - 44), 42, -14], [72 + (x - 44), 45, -20], pins.gpio[piPin]], .5);
  }

  const imuWires: { key: keyof typeof pins.imu; net: Net; pin: number; name: string; colour: string }[] = [
    { key: 'vin', net: '3v3', pin: 17, name: 'VIN · 3.3 V', colour: 'Red' },
    { key: 'ground', net: 'ground', pin: 25, name: 'GND', colour: 'Black' },
    { key: 'sda', net: 'sda', pin: 3, name: 'SDA', colour: 'Blue' },
    { key: 'scl', net: 'scl', pin: 5, name: 'SCL', colour: 'Yellow' },
  ];
  for (const [index, wire] of imuWires.entries()) {
    const start = pins.imu[wire.key];
    connect({ id: `imu-${wire.key}`, from: 'imu', fromPin: wire.name, to: 'bonnet', toPin: `pin ${wire.pin}`, net: wire.net, type: 'i2c', gauge: 'STEMMA QT cable' },
      `IMU · ${wire.name} → Pi pin ${wire.pin}`, `${wire.colour} STEMMA QT conductor: BNO085 ${wire.name} → bonnet pad linked to Pi physical pin ${wire.pin}${wire.key === 'sda' ? ' (GPIO2 / SDA)' : wire.key === 'scl' ? ' (GPIO3 / SCL)' : wire.key === 'vin' ? ' (3.3 V)' : ' (GND)'}. Four-wire I²C harness through the neck; finished length, wire gauge and flex route follow the actual cable.`,
      [start, [start[0], -20, -5], [76 + index * 1.1, -3, -8], [76 + index * 1.1, 34, -18], [84 + index * 1.1, 41, -21], pins.gpio[wire.pin]], .4);
  }

  const sceneTarget = new THREE.Box3().setFromObject(assembly).getCenter(new THREE.Vector3());

  // Permanent, sparse physical identifiers on the board; no text-heavy callouts.
  function stencil(text: string, x: number, y: number, z: number, rotation = 0) {
    const canvas = document.createElement('canvas'); canvas.width = 512; canvas.height = 64;
    const context = canvas.getContext('2d')!;
    context.font = '500 36px system-ui, sans-serif'; context.textAlign = 'center'; context.textBaseline = 'middle';
    colourProbe.style.color = 'var(--hp-mark)'; context.fillStyle = getComputedStyle(colourProbe).color;
    context.fillText(text, 256, 32);
    const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace;
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(18, 2.25), new THREE.MeshBasicMaterial({ map: texture, transparent: true, depthWrite: false, side: THREE.DoubleSide }));
    mesh.position.set(x, y, z); mesh.rotation.z = rotation;
    if (z < 0) mesh.rotation.y = Math.PI;
    assembly.add(mesh);
  }
  stencil('HARAMBOT · 5 PORT', 0, -10.8, 0.84);
  stencil('D   +   −', 0, 8, 0.84);
  stencil('2 mm · 52 × 28', 0, -11, -0.84);

  // Build native inspect choices, including all solder joints for keyboard access.
  const optionGroups: [string, (i: Inspectable) => boolean][] = [
    ['Ports & components', i => i.type === 'port' || i.type === 'component' || i.type === 'splice'],
    ['Cables', i => ['power', 'signal', 'jumper', 'harness', 'power5v', 'i2c', 'uart'].includes(i.type)],
    ['Solder joints & bridges', i => i.type === 'solder']
  ]
  for (const [label, predicate] of optionGroups) {
    const group = document.createElement('optgroup'); group.label = label; group.dataset.perfboardOptions = 'true';
    for (const entry of items.values()) if (predicate(entry)) {
      const option = document.createElement('option'); option.value = entry.id; option.textContent = entry.name; group.append(option);
    }
    select.append(group);
  }

  const groupText: Record<string, [string, string]> = {
    power: ['18 AWG · silicone power rails', 'Thick red carries +7.4 V; thick black carries GND. Silver windows expose 2 mm of conductor at each connection.'],
    signal: ['26 AWG · purple data', 'Both data rails and five data jumpers share DATA. Raised crossings pass over insulated ground rails without contact.'],
    jumper: ['26 AWG · short jumpers', 'Thin red feeds each positive pin; thin red / black connect the off-board capacitor to the two power splices.'],
    solder: ['Solder points & bridges', 'Silver beads join a pin, bare bridge or stripped wire window to its pad. Columns run left to right; rows run bottom to top on the component face.'],
    harness: ['Servo cables · AMP2.0-3P', 'Five chains: 3 + 3 + 3 + 5 + 5 = 19 servos. Purple / red / black indicate DATA / + / GND; confirm the actual cable gauge and pin order.'],
    power5v: ['Pi power · 5 V / 22 AWG', 'Regulated UBEC output: orange +5 V → Pi pin 4; black GND → pin 6, through the bonnet. The hub’s 7.4 V rail does not feed the Pi.'],
    i2c: ['IMU · STEMMA QT / I²C', 'Red 3.3 V → Pi pin 17 · black GND → pin 25 · blue SDA → pin 3 · yellow SCL → pin 5. All terminate on the bonnet’s GPIO-linked pads.'],
    uart: ['Pi ↔ Waveshare · UART', 'Bonnet / Pi physical pin 8 TXD → Waveshare TXD · pin 10 RXD → RXD · pin 14 GND → GND. These follow the Waveshare header’s matching signal labels.'],
  };
  function activeMatch(value: Inspectable) {
    if (selectedId === 'all') return true;
    if (selectedId.startsWith('type:')) return value.type === selectedId.slice(5);
    const chosen = items.get(selectedId);
    if (value.id === selectedId) return true;
    if (chosen?.type === 'component' || chosen?.id === 'adapter') return value.related.includes(chosen.id);
    if (chosen?.type === 'port') return value.id.includes(chosen.id) || value.name.startsWith(chosen.name.split(' · ')[0]);
    return false;
  }
  function inspect(id: string, persist = true) {
    selectedId = items.has(id) || id === 'all' || groupText[id.replace('type:', '')] ? id : 'all';
    select.value = selectedId;
    const group = selectedId.startsWith('type:') ? groupText[selectedId.slice(5)] : null;
    const chosen = items.get(selectedId);
    detailName.textContent = chosen?.name || group?.[0] || 'Power · UART · I²C';
    detailText.textContent = chosen?.detail || group?.[1] || 'Select a board, wire or silver joint to see its connections.';
    for (const value of items.values()) for (const object of value.objects) {
      // Keep the substrate solid so obscured wires do not pretend to run through it.
      if (value.id === 'board') continue;
      const active = activeMatch(value);
      const base = object.userData.baseMaterial || object.material;
      object.userData.baseMaterial = base;
      if (!object.userData.inspectMaterial && !Array.isArray(base)) object.userData.inspectMaterial = base.clone();
      if (object.userData.inspectMaterial) {
        const m = object.userData.inspectMaterial as THREE.MeshStandardMaterial;
        object.material = m;
        m.transparent = !active;
        m.opacity = active ? 1 : 0.16;
        m.depthWrite = active;
        m.emissive.copy(active && selectedId !== 'all' ? colour('--foreground') : new THREE.Color(0));
        m.emissiveIntensity = active && selectedId !== 'all' ? 0.12 : 0;
      }
    }
    for (const label of labels) {
      const value = items.get(label.id);
      label.el.style.opacity = selectedId === 'all' || value && activeMatch(value) ? '1' : '0.3';
      label.el.classList.toggle('selected', label.id === selectedId);
    }
    dirty = true;
    if (persist) save();
  }
  select.addEventListener('change', () => inspect(select.value), { signal: events.signal });

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let down: { x: number; y: number } | null = null;
  renderer.domElement.addEventListener('pointerdown', e => { down = { x: e.clientX, y: e.clientY }; }, { signal: events.signal });
  renderer.domElement.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) { down = null; return; }
    down = null;
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.set((e.clientX - rect.left) / rect.width * 2 - 1, -(e.clientY - rect.top) / rect.height * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
    const intersections = raycaster.intersectObjects(pickables, false);
    const hit = intersections[0];
    inspect(hit?.object.userData.itemId || 'all');
  }, { signal: events.signal });

  function view(which: Side, animated = true) {
    side = which;
    const target = sceneTarget.clone();
    const destination = target.clone().add(new THREE.Vector3(-16, -27, which === 'components' ? 84 : -84));
    for (const b of root.querySelectorAll<HTMLButtonElement>('[data-side]')) b.setAttribute('aria-pressed', String(b.dataset.side === which));
    if (animated && !reducedMotion) tween = { from: camera.position.clone(), to: destination, fromTarget: controls.target.clone(), target, start: performance.now(), duration: 650 };
    else { camera.position.copy(destination); controls.target.copy(target); camera.zoom = 1; camera.updateProjectionMatrix(); controls.update(); dirty = true; }
    updateSideLabel();
  }
  for (const b of root.querySelectorAll<HTMLButtonElement>('[data-side]')) b.addEventListener('click', () => { view(b.dataset.side === 'components' ? 'components' : 'solder'); save(); }, { signal: events.signal });
  function updateSideLabel() {
    const currentSide = camera.position.z >= controls.target.z ? 'components' : 'solder';
    get<HTMLDivElement>('.hp-side').textContent = currentSide === 'solder' ? 'Hub solder side' : 'Hub component side';
  }
  function resize() {
    const width = stage.clientWidth, height = stage.clientHeight;
    renderer.setSize(width, height, false);
    const aspect = width / height;
    camera.updateMatrixWorld()
    const bounds = new THREE.Box3().setFromObject(assembly).applyMatrix4(camera.matrixWorldInverse)
    const span = Math.max(Math.abs(bounds.min.y), Math.abs(bounds.max.y)) + 8
    const fittedSpan = Math.max(span, (Math.max(Math.abs(bounds.min.x), Math.abs(bounds.max.x)) + 9) / aspect)
    camera.left = -fittedSpan * aspect; camera.right = fittedSpan * aspect; camera.top = fittedSpan; camera.bottom = -fittedSpan;
    camera.updateProjectionMatrix(); dirty = true;
    projectLabels();
  }
  const resizeObserver = new ResizeObserver(resize); resizeObserver.observe(stage);
  const themeObserver = new MutationObserver(() => {
    for (const m of materials) m.color.copy(colour(m.userData.token));
    for (const value of items.values()) for (const object of value.objects) {
      if (object.userData.inspectMaterial && object.userData.baseMaterial?.userData.token) object.userData.inspectMaterial.color.copy(colour(object.userData.baseMaterial.userData.token));
    }
    dirty = true;
  });
  themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['style', 'class', 'data-theme'] });
  const appearance = window.matchMedia('(prefers-color-scheme: dark)');
  appearance.addEventListener('change', () => { for (const m of materials) m.color.copy(colour(m.userData.token)); dirty = true; }, { signal: events.signal });
  view(side, false); resize();
  if (Array.isArray(initialState.camera) && initialState.camera.length === 3 && initialState.camera.every(Number.isFinite)) {
    camera.position.fromArray(initialState.camera);
    if (Array.isArray(initialState.target) && initialState.target.length === 3 && initialState.target.every(Number.isFinite)) controls.target.fromArray(initialState.target);
    camera.zoom = typeof initialState.zoom === 'number' && Number.isFinite(initialState.zoom) ? THREE.MathUtils.clamp(initialState.zoom, 0.6, 6) : 1;
    camera.updateProjectionMatrix(); controls.update();
  }
  inspect(initialState.selectedId || 'all', false);

  function projectLabels() {
    const width = stage.clientWidth, height = stage.clientHeight;
    const placed: Bounds[] = [];
    for (const label of labels) {
      const p = label.position.clone().project(camera);
      // Measure even a previously hidden label; zero-width measurements cause clipping on resize.
      label.el.hidden = false;
      const x = (p.x + 1) * width / 2, y = (1 - p.y) * height / 2;
      label.el.style.left = `${x}px`; label.el.style.top = `${y}px`;
      const w = label.el.offsetWidth, h = label.el.offsetHeight;
      const bounds = { left: x - w / 2, right: x + w / 2, top: y - h / 2, bottom: y + h / 2 };
      let visible = p.z > -1 && p.z < 1 && bounds.left > 2 && bounds.right < width - 2 && bounds.top > 30 && bounds.bottom < height - 24;
      if (visible && placed.some(b => bounds.left < b.right + 6 && bounds.right > b.left - 6 && bounds.top < b.bottom + 3 && bounds.bottom > b.top - 3)) visible = false;
      label.el.hidden = !visible;
      if (visible) placed.push(bounds);
    }
  }
  function animate(now: number) {
    if (disposed) return;
    animationFrame = requestAnimationFrame(animate);
    if (tween) {
      const t = THREE.MathUtils.clamp((now - tween.start) / tween.duration, 0, 1);
      const eased = t * t * (3 - 2 * t);
      // Arc around the board instead of passing the camera through the PCB.
      const from = tween.from.clone().sub(tween.fromTarget), to = tween.to.clone().sub(tween.target);
      const fromS = new THREE.Spherical().setFromVector3(from), toS = new THREE.Spherical().setFromVector3(to);
      let delta = toS.theta - fromS.theta; if (delta > Math.PI) delta -= 2 * Math.PI; if (delta < -Math.PI) delta += 2 * Math.PI;
      const spherical = new THREE.Spherical(THREE.MathUtils.lerp(fromS.radius, toS.radius, eased), THREE.MathUtils.lerp(fromS.phi, toS.phi, eased), fromS.theta + delta * eased);
      controls.target.lerpVectors(tween.fromTarget, tween.target, eased);
      camera.position.copy(new THREE.Vector3().setFromSpherical(spherical).add(controls.target));
      dirty = true;
      if (t === 1) { tween = null; save(); }
    }
    controls.update();
    if (dirty) { renderer.render(scene, camera); projectLabels(); dirty = false; }
  }
  loading.hidden = true;
  animationFrame = requestAnimationFrame(animate);
  renderer.domElement.addEventListener('webglcontextlost', e => { e.preventDefault(); loading.hidden = false; loading.textContent = '3D paused. Reload to restore the board.'; }, { signal: events.signal });

  // Read-only model manifest for targeted verification; not the robot design checks.
  (root as PerfboardElement).__perfboard = {
    version: 2, board: { width: 52, height: 28, thickness: 1.6, pitch: 2, mounts, mountDiameter: 2.2 },
    ports: ports.map(p => ({ id: p.id, count: p.count, x: p.x, y: p.y, facing: p.facing })),
    joints, wireRoutes, windowRecords, circuitry, items, connections,
    boards: [{ id: 'board', width: 52, height: 28 }, { id: 'pi', width: 65, height: 56 }, { id: 'bonnet', width: 65, height: 30 }, { id: 'imu', width: 22.86, height: 25.4 }],
    project(id: string) { const v = items.get(id); if (!v?.objects.length) return null; const box = new THREE.Box3(); for (const o of v.objects) box.expandByObject(o); const point = box.getCenter(new THREE.Vector3()).project(camera); return { x: (point.x + 1) * stage.clientWidth / 2, y: (1 - point.y) * stage.clientHeight / 2 }; },
    view: () => ({ side, selectedId, camera: camera.position.toArray(), zoom: camera.zoom }),
    renderInfo: () => ({ calls: renderer.info.render.calls, triangles: renderer.info.render.triangles })
  };

  return () => {
    disposed = true;
    cancelAnimationFrame(animationFrame);
    events.abort();
    resizeObserver.disconnect();
    themeObserver.disconnect();
    controls.dispose();
    const geometries = new Set<THREE.BufferGeometry>();
    const ownedMaterials = new Set<THREE.Material>(materials);
    const textures = new Set<THREE.Texture>();
    scene.traverse(object => {
      if (!(object instanceof THREE.Mesh)) return;
      geometries.add(object.geometry);
      for (const m of Array.isArray(object.material) ? object.material : [object.material]) {
        ownedMaterials.add(m);
        if ('map' in m && m.map instanceof THREE.Texture) textures.add(m.map);
      }
    });
    geometries.forEach(g => g.dispose());
    ownedMaterials.forEach(m => m.dispose());
    textures.forEach(t => t.dispose());
    renderer.dispose();
    renderer.forceContextLoss();
    renderer.domElement.remove();
    colourProbe.remove();
    labelsLayer.replaceChildren();
    select.querySelectorAll('[data-perfboard-options]').forEach(group => group.remove());
    delete (root as PerfboardElement).__perfboard;
  };
}
