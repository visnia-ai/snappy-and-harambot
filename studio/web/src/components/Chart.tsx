// Small uPlot wrapper: line chart that resizes with its container, with an optional moving time marker.

import { useEffect, useRef } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'

export interface SeriesSpec {
  label: string
  color: string
  dash?: number[]
  width?: number
}

const AXIS = { stroke: '#8592a3', grid: { stroke: '#1f2733', width: 1 }, ticks: { stroke: '#1f2733', width: 1 } }

export function Chart({
  title,
  data,
  series,
  height = 170,
  xLabel = 'x',
  xFormat,
  getMarker,
}: {
  title?: string
  data: uPlot.AlignedData
  series: SeriesSpec[]
  height?: number
  xLabel?: string
  xFormat?: (v: number) => string
  /** Called every animation frame; a vertical line is drawn at the returned x. */
  getMarker?: () => number | null
}) {
  const el = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const marker = useRef<HTMLDivElement | null>(null)
  const dataRef = useRef(data)
  dataRef.current = data
  const markerFn = useRef(getMarker)
  markerFn.current = getMarker
  const key = series.map((s) => `${s.label}:${s.color}:${s.dash ?? ''}`).join('|') + `|${height}`

  useEffect(() => {
    const host = el.current!
    const opts: uPlot.Options = {
      width: Math.max(200, host.clientWidth),
      height,
      legend: { show: true },
      cursor: { drag: { x: true, y: false }, points: { size: 5 } },
      scales: { x: { time: false } },
      axes: [
        { ...AXIS, values: xFormat ? (_u, vals) => vals.map((v) => (v == null ? '' : xFormat(v))) : undefined },
        { ...AXIS, size: 52 },
      ],
      series: [
        { label: xLabel, value: xFormat ? (_u, v) => (v == null ? '-' : xFormat(v)) : undefined },
        ...series.map((s) => ({
          label: s.label,
          stroke: s.color,
          width: s.width ?? 1.5,
          dash: s.dash,
          points: { show: false },
          value: (_u: uPlot, v: number | null) => (v == null ? '-' : Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3)),
        })),
      ],
    }
    const u = new uPlot(opts, dataRef.current, host)
    plot.current = u
    const m = document.createElement('div')
    m.className = 'chart-marker'
    u.over.appendChild(m)
    marker.current = m
    const ro = new ResizeObserver(() => u.setSize({ width: Math.max(200, host.clientWidth), height }))
    ro.observe(host)
    return () => {
      ro.disconnect()
      u.destroy()
      plot.current = null
      marker.current = null
    }
  }, [key]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    plot.current?.setData(data)
  }, [data])

  useEffect(() => {
    if (!getMarker) return
    let raf = 0
    const tick = () => {
      const u = plot.current, m = marker.current
      const x = markerFn.current?.()
      if (u && m) {
        if (x == null) m.style.display = 'none'
        else {
          m.style.display = 'block'
          m.style.left = `${u.valToPos(x, 'x')}px`
        }
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [!!getMarker]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="chart">
      {title && <div className="chart-title">{title}</div>}
      <div ref={el} />
    </div>
  )
}

export const formatSteps = (v: number) =>
  Math.abs(v) >= 1e6 ? `${+(v / 1e6).toFixed(1)}M` : Math.abs(v) >= 1e3 ? `${+(v / 1e3).toFixed(0)}k` : `${v}`

export const formatSeconds = (v: number) => `${+v.toFixed(2)}s`
