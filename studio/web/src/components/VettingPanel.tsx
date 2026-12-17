import { useState } from 'react'
import { api } from '../api'
import { usePoll } from '../hooks'
import type { VettingReport } from '../types'
import { Stat } from './ui'

const pct = (x: number | null | undefined) => (x == null ? '-' : `${Math.round(x * 100)}%`)

/** A run's vetting report (robogym's report.json): how well the policy follows each command, and what that asks of
 *  each servo (RMS torque against its rating, peak against stall) and foot (slip). */
export function VettingPanel({ run, live }: { run: string; live: boolean }) {
  const [report, setReport] = useState<VettingReport | null>(null)
  const [error, setError] = useState<string | null>(null)
  usePoll(
    async () => {
      try {
        setReport(await api.report(run))
        setError(null)
      } catch (e) {
        setReport(null)
        setError(String(e))
      }
    },
    live ? 15000 : 600000,
    [run, live],
  )
  if (error) return null
  if (!report) return <div className="empty">Loading the vetting report…</div>
  const joints = [...report.joints].sort((a, b) => b.rms_over_rated - a.rms_over_rated).slice(0, 10)
  const over = report.worst_rms_over_rated > 1
  return (
    <div className="vetting">
      <div className="chart-title">
        Vetting{report.iteration ? ` (iteration ${report.iteration})` : ''}: {report.task}, {report.worlds_per_command}{' '}
        worlds × {report.seconds} s per command, noise off
      </div>
      <div className="stats-row">
        <Stat label="falls" value={report.falls} tone={report.falls ? 'bad' : 'good'} />
        <Stat label="worst servo (rms/rated)" value={pct(report.worst_rms_over_rated)} tone={over ? 'bad' : 'good'} />
        <Stat label="mass" value={`${report.mass_kg.toFixed(3)} kg`} tone="muted" />
      </div>
      <table className="vet-table">
        <thead>
          <tr>
            <th>command</th>
            <th>tracking</th>
            <th>falls</th>
            <th>cost of transport</th>
            <th>power</th>
          </tr>
        </thead>
        <tbody>
          {report.commands.map((c) => (
            <tr key={c.label}>
              <td>{c.label}</td>
              <td className={c.tracking < 0.7 ? 'bad' : c.tracking < 0.9 ? 'warn' : 'good'}>{pct(c.tracking)}</td>
              <td className={c.falls ? 'bad' : ''}>{c.falls}</td>
              <td>{c.cost_of_transport == null ? '-' : c.cost_of_transport.toFixed(1)}</td>
              <td>{c.mech_power_w == null ? '-' : `${c.mech_power_w.toFixed(2)} W`}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="chart-title">Servos: RMS torque / rated (top 10), bar at 100%</div>
      <div className="vet-bars">
        {joints.map((j) => (
          <div key={j.name} className="vet-bar" title={`peak ${pct(j.peak_over_stall)} of stall, ${pct(j.time_over_rated)} of the time over rated, peak speed ${pct(j.peak_speed_over_noload)} of no-load`}>
            <span className="vet-name">{j.name.replace(/_joint$/, '')}</span>
            <span className="vet-track">
              <span className={`vet-fill ${j.rms_over_rated > 1 ? 'bad' : ''}`} style={{ width: `${Math.min(100, j.rms_over_rated * 66.7)}%` }} />
              <span className="vet-rated" />
            </span>
            <span className="vet-value">{pct(j.rms_over_rated)}</span>
          </div>
        ))}
      </div>
      {report.feet?.length > 0 && (
        <div className="muted vet-feet">
          feet (duty, slip while down):{' '}
          {report.feet.map((f) => `${f.name} ${pct(f.duty)} ${(f.slip_mps * 100).toFixed(1)} cm/s`).join(' · ')}
        </div>
      )}
    </div>
  )
}
