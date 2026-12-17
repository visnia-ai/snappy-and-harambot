import type { HardwareSnapshot } from '../types'

// Approximate 2S curve from low-load 18650 reference data (Table 2, doi:10.3390/batteries9040214).
// The display runs from Harambot's 6.6 V runtime minimum to the pack's 8.4 V full charge.
const CHARGE_CURVE = [
  [6.60, 0],
  [6.81, 10],
  [7.02, 20],
  [7.14, 30],
  [7.39, 50],
  [7.75, 70],
  [7.91, 80],
  [8.11, 90],
  [8.40, 100],
] as const

// The servo reports PWM effort. Use low effort as a proxy for a lightly loaded rail.
const MAX_IDLE_LOAD_PCT = 5
const MAX_IDLE_VOLTAGE_V = 8.6 // Allow for the servo ADC reading slightly high.

type BatteryEstimate =
  | { state: 'available'; percent: number; volts: number }
  | { state: 'waiting' }
  | { state: 'unavailable' }

function estimatePercent(volts: number) {
  const upper = CHARGE_CURVE.findIndex(([voltage]) => volts <= voltage)
  if (upper < 0) return 100
  if (upper === 0) return 0
  const [lowVolts, lowPercent] = CHARGE_CURVE[upper - 1]
  const [highVolts, highPercent] = CHARGE_CURVE[upper]
  const fraction = (volts - lowVolts) / (highVolts - lowVolts)
  const percent = lowPercent + fraction * (highPercent - lowPercent)
  return Math.round(percent / 5) * 5
}

export function estimateHarambotBattery(snapshot: HardwareSnapshot | null): BatteryEstimate {
  if (snapshot?.pi.state !== 'online') return { state: 'unavailable' }
  if (snapshot.adapter.state === 'busy') return { state: 'waiting' }

  const voltages: number[] = []
  for (const servo of Object.values(snapshot.servos)) {
    if (!servo || (servo.state !== 'online' && servo.state !== 'fault') || servo.reason === 'corrupt_reply') continue
    const { load_pct: load, voltage_v: voltage } = servo
    if (load === undefined || !Number.isFinite(load)) continue
    if (Math.abs(load) > MAX_IDLE_LOAD_PCT) return { state: 'waiting' }
    if (voltage !== undefined && Number.isFinite(voltage) && voltage > 0) voltages.push(voltage)
  }
  if (!voltages.length) return { state: 'unavailable' }

  voltages.sort((a, b) => a - b)
  const middle = Math.floor(voltages.length / 2)
  const volts = voltages.length % 2 ? voltages[middle] : (voltages[middle - 1] + voltages[middle]) / 2
  if (volts > MAX_IDLE_VOLTAGE_V) return { state: 'unavailable' }
  return { state: 'available', percent: estimatePercent(volts), volts }
}
