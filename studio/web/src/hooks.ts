import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import type { RunInfo } from './types'

export const PALETTE = ['#4cc9f0', '#f72585', '#b5e48c', '#ffb703', '#c77dff', '#ff8fab', '#80ffdb', '#ff6b6b', '#a0c4ff', '#fdffb6']

/** Calls fn now and every `ms` while mounted (and whenever deps change). */
export function usePoll(fn: () => void | Promise<void>, ms: number, deps: unknown[]) {
  const ref = useRef(fn)
  ref.current = fn
  useEffect(() => {
    let alive = true
    const tick = async () => {
      if (!alive) return
      try {
        await ref.current()
      } catch (e) {
        console.warn(e)
      }
    }
    tick()
    const id = setInterval(tick, ms)
    return () => {
      alive = false
      clearInterval(id)
    }
  }, deps) // eslint-disable-line react-hooks/exhaustive-deps
}

export function useRuns(ms = 5000) {
  const [runs, setRuns] = useState<RunInfo[]>([])
  const [error, setError] = useState<string | null>(null)
  const refresh = useCallback(async () => {
    try {
      setRuns(await api.runs())
      setError(null)
    } catch (e) {
      setError(String(e))
    }
  }, [])
  usePoll(refresh, ms, [])
  return { runs, error, refresh }
}
