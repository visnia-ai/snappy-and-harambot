// The Hardware tab's camera feed ([hardware_status] camera in robot.toml, studio/studio/hardware_camera.py). The Pi's
// camera runs only while a page watches, so the feed starts on request. Binary messages are JPEG pictures, drawn as
// they arrive; a text message says why the stream ended.

import { useEffect, useRef, useState } from 'react'
import { robotWs } from '../api'
import { Section } from '../components/ui'

export function HardwareCamera({ rid, online }: { rid: string; online: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [watching, setWatching] = useState(false)
  const [live, setLive] = useState(false)
  const [large, setLarge] = useState(false)
  const [message, setMessage] = useState<string | null>(null)

  useEffect(() => {
    if (!watching) return
    let open = true
    let received = 0
    let drawn = 0
    const end = (reason: string) => {
      if (!open) return
      open = false
      setMessage(reason)
      setWatching(false)
    }
    const ws = new WebSocket(robotWs('/hardware/camera', rid))
    ws.binaryType = 'blob'
    ws.onmessage = async ({ data }) => {
      if (typeof data === 'string') {
        end(JSON.parse(data).message)
        return
      }
      const order = ++received
      let picture: ImageBitmap
      try {
        picture = await createImageBitmap(data as Blob)
      } catch {
        return
      }
      const target = canvas.current
      if (open && target && order > drawn) {  // pictures decode in parallel: never draw an older one over a newer
        drawn = order
        if (target.width !== picture.width || target.height !== picture.height) {
          target.width = picture.width
          target.height = picture.height
        }
        target.getContext('2d')?.drawImage(picture, 0, 0)
        setLive(true)
      }
      picture.close()
    }
    ws.onclose = () => end('The camera feed was disconnected.')
    return () => {
      open = false
      ws.close()
      setLive(false)
    }
  }, [rid, watching])

  return (
    <Section title="Camera" right={
      <button type="button" disabled={!watching && !online} onClick={() => {
        setMessage(null)
        setWatching(!watching)
      }}>{watching ? 'Stop' : 'Start'}</button>
    }>
      {watching && (
        <button type="button" className="hardware-camera" aria-pressed={large} onClick={() => setLarge(!large)}
          aria-label={large ? 'Camera feed: show smaller' : 'Camera feed: show larger'}>
          <canvas ref={canvas} width={640} height={480} />
          {!live && <span>Starting camera…</span>}
        </button>
      )}
      {message && <p className="hardware-detail muted" role="status">{message}</p>}
    </Section>
  )
}
