// One robot in its design's colours: its CAD parts (PartsView) when the robot has a per-part export, else the
// MuJoCo meshes with their MJCF rgba (RobotView). Checks and Policies draw it this way; Assembly chooses itself, as it
// also shows collision shapes and picks bodies.

import type { MutableRefObject } from 'react'
import type * as THREE from 'three'
import type { Robot } from '../robot'
import { PartsView } from './PartsView'
import { RobotView } from './RobotView'

export interface RobotModelProps {
  robot: Robot
  /** Body poses (forwardKinematics output); only the first entry is drawn. */
  poses: MutableRefObject<Float64Array[]>
  /** Parts to mark (indices into robot.parts); ignored without a parts export. */
  highlight?: Set<number> | null
  /** Bodies to mark; with `ghost` everything else fades. */
  highlightBodies?: Set<number> | null
  ghost?: boolean
  clipping?: THREE.Plane[] | null
}

export function RobotModel({ robot, poses, highlight, highlightBodies, ghost, clipping }: RobotModelProps) {
  return robot.parts ? (
    <PartsView
      robot={robot}
      poses={poses}
      highlight={highlight}
      highlightBodies={highlightBodies}
      ghost={ghost}
      clipping={clipping}
    />
  ) : (
    <RobotView robot={robot} count={1} poses={poses} highlightBodies={highlightBodies} ghost={ghost} clipping={clipping} />
  )
}
