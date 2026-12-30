'use client'

import { useEffect, useRef, useState, useSyncExternalStore } from 'react'

const scriptUrl = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit'
// Below 382px the auth shell leaves less than 300px for the widget.
const narrowScreen = () => window.matchMedia('(max-width: 381px)')

interface TurnstileApi {
  render(container: HTMLElement, options: {
    sitekey: string
    size: 'compact' | 'normal'
    theme: 'dark'
    retry: 'never'
    'response-field': false
    'refresh-expired': 'auto'
    'refresh-timeout': 'manual'
    callback: (token: string) => void
    'expired-callback': () => void
    'error-callback': () => boolean
    'timeout-callback': () => void
    'unsupported-callback': () => void
  }): string
  remove(widgetId: string): void
}

declare global {
  interface Window {
    turnstile?: TurnstileApi
  }
}

// Keep one explicit loader across retries, navigation and Strict Mode remounts.
let loading: Promise<TurnstileApi> | undefined
function loadTurnstile(): Promise<TurnstileApi> {
  if (window.turnstile) return Promise.resolve(window.turnstile)
  return loading ??= new Promise<TurnstileApi>((resolve, reject) => {
    const script = document.createElement('script')
    function fail() {
      window.clearTimeout(timeout)
      script.remove()
      reject(new Error('Could not load Turnstile'))
    }
    const timeout = window.setTimeout(fail, 12000)
    script.src = scriptUrl
    script.async = true
    script.onerror = fail
    script.onload = () => {
      window.clearTimeout(timeout)
      if (window.turnstile) resolve(window.turnstile)
      else fail()
    }
    document.head.append(script)
  }).finally(() => { loading = undefined })
}

function watchWidth(change: () => void) {
  const media = narrowScreen()
  media.addEventListener('change', change)
  return () => media.removeEventListener('change', change)
}

export function Turnstile({ siteKey, onToken }: { siteKey: string; onToken: (token: string | null) => void }) {
  const container = useRef<HTMLDivElement>(null)
  const [retry, setRetry] = useState(0)
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading')
  const compact = useSyncExternalStore(watchWidth, () => narrowScreen().matches, () => false)

  useEffect(() => {
    const target = container.current
    if (!target) return
    let active = true
    let failed = false
    let widgetId: string | undefined
    let api: TurnstileApi | undefined
    onToken(null)
    setStatus('loading')

    function fail() {
      if (active) {
        failed = true
        onToken(null)
        setStatus('error')
      }
      return true
    }

    void loadTurnstile().then((loaded) => {
      if (!active) return
      api = loaded
      widgetId = loaded.render(target, {
        sitekey: siteKey,
        theme: 'dark',
        size: compact ? 'compact' : 'normal',
        'response-field': false,
        retry: 'never',
        'refresh-expired': 'auto',
        'refresh-timeout': 'manual',
        callback: (token) => { if (active && !failed) onToken(token) },
        'expired-callback': () => { if (active) onToken(null) },
        'error-callback': fail,
        'timeout-callback': fail,
        'unsupported-callback': fail,
      })
      if (!failed) setStatus('ready')
    }).catch(fail)
    return () => {
      active = false
      if (widgetId) api?.remove(widgetId)
    }
  }, [compact, onToken, retry, siteKey])

  return (
    <div>
      <div ref={container} className={status === 'ready' ? 'flex justify-center' : 'hidden'} />
      {status === 'loading' && <p role="status" className="text-sm text-white/72">Loading verification…</p>}
      {status === 'error' && (
        <div className="space-y-2 text-sm">
          <p role="alert" className="text-red-200">Verification could not complete. If you block scripts, allow challenges.cloudflare.com and try again.</p>
          <button type="button" className="font-medium text-[#f4b47e] hover:underline" onClick={() => setRetry(retry + 1)}>
            Retry verification
          </button>
        </div>
      )}
    </div>
  )
}
