import { useEffect, useMemo, useRef } from 'react'
import type { Robot } from '../robot'
import type { BodyInfo } from '../types'

interface TreeProps {
  robot: Robot
  selected: number | null
  hover: number | null
  hidden: Set<number>
  onSelect: (id: number | null) => void
  onHover: (id: number | null) => void
  onToggleHidden: (id: number) => void
  /** Right-click on a body (or a group): show only these bodies and the bodies below them. */
  onSolo?: (ids: number[]) => void
}

function BodyRows({ bodies, ...props }: TreeProps & { bodies: BodyInfo[] }) {
  const { robot, selected, hover, hidden, onSelect, onHover, onToggleHidden, onSolo } = props
  const ids = new Set(bodies.map((b) => b.id))
  return (
    <ul className="tree">
      {bodies.map((b) => {
        let depth = 0
        for (let p = b.parent; ids.has(p); p = robot.model.bodies[p].parent) depth++
        return (
          <li
            key={b.id}
            className={`${b.id === selected ? 'selected' : ''} ${b.id === hover ? 'hover' : ''}`}
            style={{ paddingLeft: 6 + depth * 12 }}
            onMouseEnter={() => onHover(b.id)}
            onMouseLeave={() => onHover(null)}
            onContextMenu={(e) => {
              e.preventDefault()
              onSolo?.([b.id])
            }}
          >
            <button
              className={`eye ${hidden.has(b.id) ? 'off' : ''}`}
              aria-label={`${hidden.has(b.id) ? 'Show' : 'Hide'} ${b.name}`}
              title={hidden.has(b.id) ? 'Show' : 'Hide'}
              onClick={() => onToggleHidden(b.id)}
            >
              {hidden.has(b.id) ? '○' : '●'}
            </button>
            <button className="tree-name" aria-pressed={b.id === selected} onClick={() => onSelect(b.id === selected ? null : b.id)}>
              {b.name}
            </button>
            <span className="muted">{(b.mass * 1000).toFixed(0)} g</span>
          </li>
        )
      })}
    </ul>
  )
}

function BodyGroup({ name, bodies, ...props }: TreeProps & { name: string; bodies: BodyInfo[] }) {
  const details = useRef<HTMLDetailsElement>(null)
  // Picking a body in the viewport (or a joint slider) reveals its row in a collapsed folder.
  useEffect(() => {
    if (props.selected != null && bodies.some((b) => b.id === props.selected) && details.current) details.current.open = true
  }, [props.selected, bodies])
  const mass = bodies.reduce((sum, b) => sum + b.mass, 0)
  return (
    <details ref={details} className="body-group" open>
      <summary
        onContextMenu={(e) => {
          e.preventDefault()
          props.onSolo?.(bodies.map((b) => b.id))
        }}
      >
        <span className="body-group-name">{name}</span>
        <span className="muted">{bodies.length} · {(mass * 1000).toFixed(0)} g</span>
      </summary>
      <BodyRows bodies={bodies} {...props} />
    </details>
  )
}

export function BodyTree(props: TreeProps) {
  const { robot } = props
  const groups = useMemo(() => {
    const roots = new Map(Object.entries(robot.info.body_groups ?? {}).flatMap(([name, bodies]) => bodies.map((b) => [b, name] as const)))
    const by = new Map<string, BodyInfo[]>(Object.keys(robot.info.body_groups ?? {}).map((name) => [name, []]))
    for (const b of robot.model.bodies.slice(1)) {
      let parent = b
      while (parent.id > 0 && !roots.has(parent.name)) parent = robot.model.bodies[parent.parent]
      const name = roots.get(parent.name) ?? 'Other'
      if (!by.has(name)) by.set(name, [])
      by.get(name)!.push(b)
    }
    return [...by].filter(([, bodies]) => bodies.length > 0)
  }, [robot])

  if (!Object.keys(robot.info.body_groups ?? {}).length) return <BodyRows bodies={robot.model.bodies.slice(1)} {...props} />
  return <>{groups.map(([name, bodies]) => <BodyGroup key={name} name={name} bodies={bodies} {...props} />)}</>
}
