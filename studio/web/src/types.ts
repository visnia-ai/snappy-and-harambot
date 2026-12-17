// Shapes of the backend's JSON (studio/robot.py, studio/model_info.py, studio/runs.py, studio/policy.py).

/** A robot of the repository (/api/robots, studio.registry), for the robot menu. */
/** A robot's live camera (robot.toml [camera], studio/studio/camera.py). */
export interface CameraConfig {
  url: string
  orient: string // none | vflip | hflip | rot180 | rot90 | rot270, applied to the picture in the page
  limit_c: number // the chip temperature the feed never passes
  min_interval_s: number
}

export interface RobotEntry {
  id: string
  name: string
  project: string // relative to the repository root
  adapter: string // "robogym", "design" or module:Class
  design: string | null // its design folder (checks_config.py), relative to the repository root
  gym: string | null // its gym manifest
  camera: CameraConfig | null // its live camera (robot.toml [camera]), for the Camera tab
  hardware_status: boolean // a physical hardware probe is configured
  initial: boolean // the robot the studio opens when the URL names none
  loaded: boolean // its adapter is loaded
  error: string | null // why its adapter could not be loaded
}

export type HardwareState = 'online' | 'disconnected' | 'unavailable' | 'busy' | 'fault' | 'unverified'

export interface HardwareStatus {
  state: HardwareState
  reason?: 'corrupt_reply'
  detail?: string
}

export interface ServoStatus extends HardwareStatus {
  label: string
  position_ticks?: number
  angle_deg?: number
  load_pct?: number
  voltage_v?: number
  temperature_c?: number
  status_byte?: number
  joint?: string // Snappy: the joint it drives, from its runtime
  joint_deg?: number
  target_deg?: number
  current_ma?: number
}

/** A robot's background program ([[studio.services]] in robot.toml; studio/services.py). `panel` is sent only to a
 * page opened on the Studio machine, as it may hold a secret (a pairing code). */
export interface ServicePanel {
  title?: string
  lines?: string[]
  qr?: { modules: string[]; caption?: string }
  copy?: { label: string; text: string }
  actions?: { id: string; label: string }[]
  error?: string
}
export interface ServiceInfo {
  index: number
  name: string
  port: number | null
  running: boolean | null
  local: boolean
  panel?: ServicePanel
}
export interface ServiceActionResult {
  running: boolean
  exit: number | null
  output: string
}

export interface HardwareSnapshot {
  checked_at: string
  last_seen_at: string | null
  can_shutdown: boolean
  can_control: boolean
  can_hold_pose: boolean
  can_view_camera: boolean
  preparing_pose?: boolean
  motion?: { policies: string[] }
  pi: HardwareStatus & { hostname?: string; temperature_c?: number; uptime_s?: number; power_flags?: number; runtime?: string }
  adapter: HardwareStatus & { responding?: number; corrupt?: number; expected?: number; port?: string }
  imu: HardwareStatus & { acceleration_ms2?: [number, number, number]; gyro_rad_s?: [number, number, number]
    gravity?: [number, number, number]; rate_hz?: number }
  camera: HardwareStatus & { sensor?: string; none?: boolean } // none: the robot has no camera
  servos: Record<string, ServoStatus | undefined>
}

/** What the studio knows about the robot besides its model (/api/r/<robot>/robot, studio.robot.Robot.manifest). */
export interface RobotManifest {
  terrains?: { id: string; label: string }[]
  terrain_note?: string
  task_terrains?: Record<string, string[]>
  equipment?: { id: string; label: string; support_legs?: boolean; forward_speed?: number; turn_speed?: number }[]
  id: string
  name: string
  tasks: { id: string; label: string; description: string }[]
  targets: {
    id: string
    label: string
    resume_file: string
    remote: boolean
    where: string | null
    max_envs: number
    default_steps: number
    default_envs: number
    dry_run_flag: string | null // a remote target that can rehearse a start (print its plan, touch nothing)
    status: boolean // GET /remote/<target> shows its server (GPUs, runs)
  }[]
  default_target: string | null
  joint_groups: string[]
  body_groups?: Record<string, string[]>
  default_keyframe: string | null
  control_dt: number
  command: { labels: string[]; units: string[]; note: string } | null
  contacts: string[]
  /** Live-drive keys: held ones add `value` to command axis `axis`, pressed ones `send` a message. */
  controls: {
    keys: string[] // KeyboardEvent.key, lower case
    label: string
    group: string
    axis: number | null
    value: number
    send: Record<string, unknown> | null
    tasks: string[] // only for policies of these tasks (or skills mode); [] always
    current?: boolean // skills mode: only while the skill running is one of `tasks`
  }[]
  skills_label: string | null
  skill_tasks?: string[] // tasks whose policies live drive runs together by default, one run picked per task
  skills_sig?: string | null // changes with the skills (live frames carry the server's: an older page refetches this)
  default_skill_runs?: Record<string, string> // reviewed choices, checked against available compatible runs
  default_reward_terms: string[]
  forward_axis: [number, number, number]
  label_height: number
  has_electronics?: boolean
}

export interface BodyInfo {
  id: number
  name: string
  parent: number
  pos: number[]
  quat: number[]
  jntadr: number
  jntnum: number
  mass: number
  ipos: number[]
  inertia: number[]
  cad: { group: string | null; parts: string[] } | null
}

export const JNT_FREE = 0
export const JNT_BALL = 1
export const JNT_SLIDE = 2
export const JNT_HINGE = 3

export interface JointInfo {
  id: number
  name: string
  type: number
  body: number
  qposadr: number
  pos: number[]
  axis: number[]
  limited: boolean
  range: [number, number]
  group: string
  actuator: string | null
}

export const GEOM_SPHERE = 2
export const GEOM_CAPSULE = 3
export const GEOM_ELLIPSOID = 4
export const GEOM_CYLINDER = 5
export const GEOM_BOX = 6
export const GEOM_MESH = 7

export interface GeomInfo {
  id: number
  name: string
  body: number
  type: number
  size: number[]
  pos: number[]
  quat: number[]
  rgba: number[]
  mesh: number
  collision: boolean
}

export interface MeshInfo {
  name: string
  nvert: number
  nface: number
  offset: number
}

export interface ModelInfo {
  nq: number
  nbody: number
  qpos0: number[]
  timestep: number
  total_mass: number
  bodies: BodyInfo[]
  joints: JointInfo[]
  geoms: GeomInfo[]
  meshes: MeshInfo[]
  meshes_bytes: number
  keyframes: { name: string; qpos: number[] }[]
  reference: Record<string, { xpos: number[]; xquat: number[] }>
}

export interface RunInfo {
  name: string
  modified: number
  checkpoints: number
  compatible: boolean
  latest_steps: number | null
  has_final: boolean
  resumable: string[] // training targets that can continue this run
  has_stream: boolean
  has_metrics: boolean
  has_report?: boolean // a vetting report (servo loads, tracking per command) exists
  training: boolean
  remote?: boolean // started on a remote GPU and mirrored here (remote.json)
  has_clip?: boolean // its trainer's last stretch of every env (stream_clip.bin), replayed for a remote run
  task: string // what the run's policy does (runs/<name>/task.json), a RobotManifest task id
}

export interface VettingReport {
  robot: string
  task: string
  iteration?: number
  seconds: number
  worlds_per_command: number
  mass_kg: number
  home_height_m: number
  falls: number
  worst_joint: string
  worst_rms_over_rated: number
  commands: { label: string; tracking: number; falls: number; cost_of_transport: number | null; mech_power_w: number | null }[]
  joints: { name: string; rms_over_rated: number; peak_over_stall: number; time_over_rated: number; peak_speed_over_noload: number }[]
  feet: { name: string; duty: number; slip_mps: number }[]
}

export interface Checkpoint {
  file: string
  norm: string
  steps: number | null
  label: string
  obs_dim: number | null
  compatible: boolean
}

export interface TrainStatus {
  name: string | null
  running: boolean
  pid: number | null
  returncode: number | null
  started: number | null
  args: string[]
  log: string
  external: boolean // training not started by this studio (terminal, or before a studio restart)
  target: string | null // RobotManifest target id
  remote: string | null // where a remote target runs, e.g. "my-host GPU 0"
  dry_run?: boolean // a dry run: the log holds its plan
}

/** A remote training target's server (/remote/<target>, Robot.remote_status). */
export interface RemoteStatus {
  profile: string
  where: string
  host: string
  root: string
  gpus: { index: number; name: string; used: number; total: number; util: number }[]
  runs: {
    name: string
    run_dir: string
    gpu: number | null
    pid: number | null
    start: string | null
    user: string | null
    alive: boolean
    mine: boolean // trained on this robot
    here: boolean // mirrored into this machine's runs
  }[]
}

// ---------------------------------------------------------------------------------------------- checks
/** One finding of a check (checks/common.py Finding, as report.json has it), with its location when the check knows
 * it: `link` + `point` (mm, in that link's frame), or `frame: "world"` + `point` (world mm at the home pose). */
export interface Finding {
  id: string // "<check>:<n>" (studio/checks_view.py)
  check: string
  part: string
  message: string
  severity: string // fail | warn | info
  value: number | null
  link?: string | null
  point?: number[] | null
  frame?: string | null
}

export interface CheckResult {
  passed: boolean
  failures: number
  findings: Finding[]
  summary: Record<string, unknown>
  counts?: Record<string, number>
  time?: string // `earlier` results: when their run was
  seconds?: number | null
}

export interface ChecksReport {
  design: string
  time: string
  printer?: string
  checks: string[]
  not_run: Record<string, string>
  timing_s: Record<string, number>
  selftest?: Record<string, { ok: boolean; why: string }>
  results: Record<string, CheckResult>
}

export interface ChecksJob {
  running: boolean
  only: string[] | null
  command: string
  started: number
  ended: number | null
  returncode: number | null
  pid: number
  outcome: 'passed' | 'failures' | 'error' | null
  log: string
}

export interface ChecksState {
  available: boolean // the robot names a design folder with a checks_config.py
  design: string | null
  dir: string | null // where report.json is
  report: ChecksReport | null
  error: string | null
  earlier: Record<string, CheckResult> // results of checks the report did not run, from earlier runs
  pictures: { path: string; mtime: number; bytes: number }[]
  job: ChecksJob | null
  names: string[] // every check checks.run knows
  mtime: number | null
}

// ---------------------------------------------------------------------------------------------- build
export interface DocInfo {
  path: string // relative to the design folder
  title: string
  bytes: number
  mtime: number
}

export interface PricedItem {
  key?: string
  name: string
  qty: number
  unit_eur: number
  line_eur: number
  shop: string
  url: string
  availability: string
  verified?: boolean
  notes: string
  category?: string
}

export interface ModelSource {
  kind: string
  url?: string
  file?: string
  note?: string
  author?: string
  standard?: string
  searched?: string
}

export interface BomInfo {
  priced: {
    categories: { name: string; subtotal: number; items: PricedItem[] }[]
    total_eur: number
    total_note?: string
    footnote?: string
    range_note?: string
    servo_total?: number
  } | null
  priced_error: string | null
  priced_file: string | null
  lines: {
    key: string
    qty: number
    kinds: Record<string, number>
    parts: string[]
    source: ModelSource | null
    priced: PricedItem | null
  }[]
  printed: { name: string; link: string; key: string }[]
  sources_file: string | null
  sources_not_in_cad: string[]
  parts_file: string | null
  has_parts: boolean
  summary: {
    total_g?: number
    servos?: number
    servo?: Record<string, number>
    stance?: Record<string, unknown>
    issues?: unknown[]
    variant?: string
  } | null
}

/** tag -> [steps, values] */
export type Metrics = Record<string, [number[], number[]]>

export interface LiveTerrain {
  kind: string
  label: string
  soft: boolean
  infinite?: boolean
  blocks?: { position: [number, number, number]; size: [number, number, number]; yaw: number }[]
  heights?: number[]
  rows?: number
  cols?: number
  size?: [number, number]
  // static or per-reset solids of the surface (Harambot's tiled floor: tiles, grout, bumps, rugs, cables), in world
  // coordinates; quat is (w, x, y, z); size: box full sizes, sphere [radius], capsule [radius, length between caps]
  shapes?: { type: 'box' | 'sphere' | 'capsule'; position: [number, number, number]; quat: [number, number, number, number]; size: number[]; color: string }[]
}

// A task's item, as the person hands it over (robogym's [item.hand] mode): into the claw's open jaws ('between_jaws',
// grasp-carry) or held still ahead of the crab for it to take ('in_front', grasp-seek). For one held ahead: `spot`
// [ahead, right, up (m), turn (deg)] in the robot's frame where it stands, up above the floor, turn the blade's end
// toward the front; `box` the ranges training drew spots from, in the same units; `ghost` where it will be held
// (world pose, its boxes) while the person has not held it out yet.
export interface LiveItem {
  mode: 'between_jaws' | 'in_front'
  state: 'waiting' | 'in_hand' | 'held' | 'dropped'
  spot?: number[]
  box?: number[][]
  ghost?: { pos: number[]; quat: number[]; boxes: { half: number[]; pos: number[] }[] }
}

export interface LiveFrame {
  simulation_timing?: { rate_hz: number; command_delay_ms: number; body_controller?: boolean; current_limited?: boolean }
  equipment?: Record<string, boolean>
  support_leg?: 'both' | 'left' | 'right'
  body_poses?: Record<string, number[]> // optional world poses of detachable accessories
  spheres?: { position: [number, number, number]; radius: number }[] // optional physical scene props
  // optional items a task puts in the robot's world (robogym's [item]: a toy knife handed to a claw): each a free body
  // at pos, quat (w, x, y, z), made of boxes (half sizes and centres in its own frame), in metres
  items?: { pos: number[]; quat: number[]; boxes: { half: number[]; pos: number[] }[] }[]
  item?: LiveItem | null // the Policies tab's Item panel (robogym: LiveEnv.item_view)
  type: 'frame'
  qpos: number[]
  command: number[] | null
  velocity?: number[]
  contact?: number[]
  time: number
  fallen: boolean
  policy: string | null
  task: string // the single policy's task
  skill?: string | null // skills mode: the controller's state (e.g. stand, walk, getup, sitting_down)
  skill_runs?: Record<string, string> | null // skills mode: the run/checkpoint used for each task
  skills_sig?: string | null // the robot's skills now (RobotManifest.skills_sig): a page with others refetches them
  status?: string // what the policy was trained for and where it is (robogym: its command ranges, move, band)
  // the first frame of a task's env: robogym's height field (null: flat ground), or a Mico-family adapter's surface
  terrain?: TerrainView | LiveTerrain | null
}

/** A terrain's height field (robogym's Terrain): row i at y0 + i·cell, column j at x0 + j·cell, in the world frame;
 * `heights` is base64 little-endian uint16, in units of `scale` metres. */
export interface TerrainView {
  x0: number
  y0: number
  cell: number
  nrow: number
  ncol: number
  scale: number
  heights: string
}

/** One CAD part (studio/model_info.py `_parts`), geometry in its body frame. */
export interface PartInfo {
  name: string
  kind: 'printed' | 'component' | 'servo' | 'horn' | 'screw' | 'insert' | 'nut' | 'graphic' | 'cable'
  category: string
  body: number
  color: number[]
  /** Bounding-box centre in the body frame (m). */
  center: number[]
  /** Index of the part it rides on (horn -> its servo, fastener -> the part it seats on), or -1. */
  host: number
  /** Fasteners: direction they slide out, in the body frame. */
  dir: number[] | null
  length: number | null
  nvert: number
  nface: number
  offset: number
}

/** GET /api/electronics: wiring diagram and parts list (Robot.electronics). */
export interface Electronics {
  summary?: string
  /** Alternative builds (e.g. battery / wired): an item with `variants` only shows in those; without, in all. */
  variants?: { id: string; label: string; detail?: string }[]
  notes?: (string | { text: string; variants?: string[] })[]
  components: {
    id: string
    label: string
    detail?: string
    where?: string
    kind: string // power | control | actuator | sensor | display | audio
    qty?: number
    parts?: string[]
    optional?: boolean // not needed for a first build: faded in the diagram, left out of the main total
    variants?: string[]
  }[]
  connections: { from: string; to: string; kind: string; label?: string; parts?: string[]; variants?: string[] }[] // parts: wires, plugs, leads
  parts: {
    id: string
    item: string
    qty: number
    price: number | null
    shop: string
    url: string
    optional?: boolean
    variants?: string[]
    delivery?: string // when it arrives, as the shop quoted it (see delivery_checked)
  }[]
  /** When and for where the parts' delivery dates were read, e.g. "2026-10-16, to Luxembourg". */
  delivery_checked?: string
  /** The board assembly (a bench.json the robot's script writes: a GLB and pictures), relative to electronics.json. */
  bench?: string | { file: string; note?: string; build?: string }
  /** The hub's perfboard layout (tools/perfboard.html's JSON), relative to electronics.json, or it and the boards
   * round it (PerfboardAssembly): the hub view in 3D. */
  perfboard?: string | { layout: string; assembly?: string }
}

/** A Perfboard Planner layout (tools/perfboard.html, Save; GET /api/r/<robot>/electronics/perfboard). Holes are
 * [column, row] from 1; parts' pins and bodies are in the planner's library. `name` on a part, `awg` on a wire and the
 * layout's `status`, `sides` and `edges` are for the 3D view only (the planner keeps them but doesn't use them). */
export interface PerfboardDoc {
  version: number
  name: string
  notes?: string
  status?: string // a line under the 3D view
  sides?: { top?: string; bottom?: string } // what each face of the board faces
  edges?: { c0?: string; c1?: string; r0?: string; r1?: string } // what each edge of the piece faces
  board: { label?: string; cols: number; rows: number; pitch: number; w?: number; h?: number }
  pieces?: { id: string; name: string; c0: number; c1: number; r0: number; r1: number }[]
  nets: { id: string; name: string; color: string }[]
  items: PerfboardItem[]
  splices?: { id: string; net: string; name: string; at: [number, number] }[] // off the board, at grid coordinates
  assembly?: PerfboardAssembly // the boards round the hub (electronics.json's perfboard.assembly), merged by the server
}

/** The boards round a hub layout for the 3D view (three/hubAssembly.ts): parts placed in the view's mm (the hub's
 * centre at the origin, x along its columns, y along its rows, z up), headers on the bonnet by its hole names, and
 * cables between ports ('lead:<a hub lead's name>', 'splice:<id>', '<part>:<port>', or 'free:<mm>'). */
export interface PerfboardAssembly {
  note?: string
  status?: string
  nets?: { id: string; name: string; color: string }[]
  parts: {
    id: string; kind: string; name?: string; at?: [number, number, number]; rot?: number; on?: string
    detail?: string
    support?: 'harambot-carrier'
    pin1?: string // a part soldered on another (the IMU on the bonnet): the hole its first pin sits in
    gap?: number // and how far over it its board sits (mm)
    sel?: 'low' | 'high' // a microphone's channel select: low left, high right
    later?: boolean // not in this build: drawn faded, its name marked
    optional?: boolean // not fitted yet: drawn at half opacity
    headers?: { id: string; name: string; pins: string[]; toward: '+x' | '-x' | '+y' | '-y'; plug?: 'dupont' | 'jr';
      empty?: 'first' | 'last'; note?: string; later?: boolean; optional?: boolean }[]
    // insulated, on its underside; under: soldered there too, for holes a header or plug covers on top; lap: each end
    // lap-soldered onto its pad on the underside, not through the hole (Snappy's bonnet)
    links?: { id: string; name: string; from: string; to: string; net?: string | null; under?: boolean; lap?: boolean;
      later?: boolean; optional?: boolean }[]
  }[]
  cables: { id: string; name: string; from: string; to: string; net?: string | null; awg?: number; detail?: string;
    via?: [number, number, number][]; lift?: number; ferrite?: boolean; label?: string; later?: boolean
    optional?: boolean; radius?: number }[] // radius: a flat ribbon's stand-in (mm)
}

export type PerfboardSide = 'top' | 'bottom'
export type PerfboardItem =
  | { id: string; type: 'part'; kind: string; side?: PerfboardSide; at: [number, number]; rot?: number; label?: string;
      name?: string; pinNets?: (string | null)[]; leadTail?: number } // capacitor lead length beyond the solder face, mm
  | { id: string; type: 'wire'; side: PerfboardSide; bare: boolean; net: string | null; pts: [number, number][]; awg?: number;
      tail?: { to?: string; mm?: number } } // insulated on past its last hole: to a splice, or mm straight on
  | { id: string; type: 'lead'; side: PerfboardSide; at: [number, number]; dir?: number; net: string | null; name?: string }
  | { id: string; type: 'drill'; at: [number, number]; dia: number; keepBottom?: number; keepTop?: number; label?: string;
      mount?: 'm2-insert' }
  | { id: string; type: 'text'; side?: PerfboardSide; at: [number, number]; text: string; size?: number }

/** GET /api/perfboards: a robot with a perfboard layout, for the hub view's board menu. */
export interface PerfboardRef {
  rid: string
  robot: string
  label: string
}

/** GET /api/r/<robot>/electronics/bench: the board assembly, paths relative to electronics.json (for benchFile). */
export interface Bench {
  glb: string | null
  pictures: { path: string; caption: string }[]
  note?: string | null
  build?: string | null
  built?: string | null
  source?: string | null
}

/** A run's last stretch of every streamed env, written by its trainer (robogym/stream.py) for remote replay. */
export interface ServerClipMeta {
  n_envs: number
  nq: number
  row_size: number
  steps: number
  dt: number
  written_at: number
}
