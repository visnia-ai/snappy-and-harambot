import { useEffect, useRef, useState, type ReactNode } from 'react'
import { mountPerfboard } from '../three/perfboard'
import './perfboard.css'

/** The entire Harambot Electronics tab. The 3D view works without loading robot CAD. `switcher`: the hub view's board
 * menu (HubBoards), shown by the title. */
export default function PerfboardTab({ switcher }: { switcher?: ReactNode } = {}) {
  const root = useRef<HTMLDivElement>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!root.current) return
    try {
      return mountPerfboard(root.current)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause))
    }
  }, [])

  return (
    <div className="perfboard-tab" ref={root}>
      <div className="hp-toolbar">
        <span className="hp-title">Electronics{switcher}</span>
        <div className="hp-actions">
          <div className="hp-sides" role="group" aria-label="Hub side">
            <button type="button" data-side="solder" aria-pressed="true">Solder</button>
            <button type="button" data-side="components" aria-pressed="false">Components</button>
          </div>
          <label className="hp-sr-only" htmlFor="perfboard-inspect">Inspect a cable, component or solder joint</label>
          <select id="perfboard-inspect" className="hp-inspect" defaultValue="all">
            <option value="all">All wiring</option>
            <optgroup label="Cable types">
              <option value="type:power">18 AWG · power rails</option>
              <option value="type:signal">26 AWG · data</option>
              <option value="type:jumper">26 AWG · jumpers</option>
              <option value="type:solder">Solder points &amp; bridges</option>
              <option value="type:harness">Servo cables</option>
              <option value="type:power5v">Pi power · 5 V</option>
              <option value="type:uart">Pi ↔ Waveshare · UART</option>
              <option value="type:i2c">IMU · I²C / STEMMA QT</option>
            </optgroup>
          </select>
        </div>
      </div>
      <div className="hp-stage">
        <div className="hp-side" aria-hidden="true">Hub solder side</div>
        <div className="hp-labels" aria-hidden="true" />
        <div className="hp-loading muted">Preparing the board…</div>
        {error && <div className="hp-error" role="alert">3D view unavailable: {error}</div>}
        <div className="hp-hint" aria-hidden="true">Drag to rotate · Scroll to zoom</div>
      </div>
      <div className="hp-detail" aria-live="polite" aria-atomic="true">
        <span className="hp-detail-name">Power · UART · I²C</span>
        <span className="hp-detail-text muted">Select a board, wire or silver joint to see its connections.</span>
      </div>
      <div className="hp-foot muted">Wiring layout · placement and cable routes are schematic</div>
      <p className="hp-sr-only">
        Five servo chains share three separate circuits: purple data on pin one, red battery power on pin two,
        and black ground on pin three. Power rails use 18 AWG silicone; data and short jumpers use 26 AWG.
        Silver beads mark solder joints. The 52 by 28 by 1.6 millimetre board has four 2.2 millimetre mounting
        holes. The Pi 3 A+ and Adafruit bonnet are stacked on the GPIO header. The BNO085 on the front chest
        plate connects to the bonnet with 3.3 V, ground, SDA and SCL. The UBEC powers the Pi at 5 V, and UART
        connects the bonnet to the Waveshare servo adapter. This is a wiring layout with illustrative cable
        routes. The inspect menu provides keyboard access to every connection and solder joint.
      </p>
    </div>
  )
}
