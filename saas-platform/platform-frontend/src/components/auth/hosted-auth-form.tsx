'use client'

import { useCallback, useRef, useState, type FormEvent } from 'react'
import { useRouter } from 'next/navigation'
import type { SupabaseClient } from '@supabase/supabase-js'
import { Turnstile } from './turnstile'

export type AuthView = 'sign_in' | 'sign_up' | 'update_password'
type Mode = AuthView | 'forgot_password'
const labels: Record<Mode, string> = {
  sign_in: 'Sign in', sign_up: 'Sign up', forgot_password: 'Send reset link', update_password: 'Update password',
}
const inputClass = 'w-full rounded-[0.625rem] border border-white/18 bg-[#080a16]/46 px-3 py-2.5 text-sm text-[#f8f5ff] placeholder:text-white/55 focus:border-[#f4b47e] focus:outline-[#f4b47e]'
const labelClass = 'mb-1.5 block text-sm text-white/72'
const buttonClass = 'w-full rounded-[0.625rem] border px-4 py-2.5 text-sm transition-colors disabled:opacity-50'
const linkClass = 'font-medium text-[#f4b47e] hover:text-[#ffd6b0] hover:underline'

function ProviderIcon({ provider }: { provider: 'google' | 'github' }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 24 24" className="h-4 w-4">
      {provider === 'google' ? (
        <>
          <path fill="#4285f4" d="M21.8 12.2c0-.7-.1-1.4-.2-2H12V14h5.5a4.7 4.7 0 0 1-2 3.1v2.6h3.3c1.9-1.8 3-4.4 3-7.5Z" />
          <path fill="#34a853" d="M12 22c2.7 0 5-.9 6.8-2.4l-3.3-2.6A6 6 0 0 1 6.6 14H3.2v2.7A10 10 0 0 0 12 22Z" />
          <path fill="#fbbc05" d="M6.6 14a6 6 0 0 1 0-4V7.3H3.2a10 10 0 0 0 0 9.4L6.6 14Z" />
          <path fill="#ea4335" d="M12 6c1.5 0 2.8.5 3.8 1.5l2.9-2.9A9.6 9.6 0 0 0 12 2a10 10 0 0 0-8.8 5.3L6.6 10A5.9 5.9 0 0 1 12 6Z" />
        </>
      ) : (
        <path fill="currentColor" d="M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48l-.01-1.86c-2.78.6-3.37-1.18-3.37-1.18-.45-1.15-1.11-1.45-1.11-1.45-.91-.62.07-.61.07-.61 1 .07 1.53 1.03 1.53 1.03.89 1.52 2.34 1.08 2.91.83.09-.65.35-1.08.63-1.33-2.22-.25-4.56-1.11-4.56-4.94 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.65 0 0 .84-.27 2.75 1.02a9.6 9.6 0 0 1 5 0c1.91-1.29 2.75-1.02 2.75-1.02.55 1.38.2 2.4.1 2.65.64.7 1.03 1.59 1.03 2.68 0 3.84-2.34 4.69-4.57 4.94.36.31.68.92.68 1.85v2.72c0 .27.18.58.69.48A10 10 0 0 0 12 2Z" />
      )}
    </svg>
  )
}

export function HostedAuthForm({ auth, view, redirectTo, siteKey }: {
  auth: SupabaseClient['auth']; view: AuthView; redirectTo: string; siteKey?: string
}) {
  const router = useRouter()
  const [recovering, setRecovering] = useState(false)
  const [busy, setBusy] = useState<string | null>(null)
  const [feedback, setFeedback] = useState<{ text: string; error?: boolean } | null>(null)
  const emailInput = useRef<HTMLInputElement>(null)
  const pending = useRef(false)
  const token = useRef<string | null>(null)
  const generation = useRef(0)
  const [attempt, setAttempt] = useState(0)
  const [verified, setVerified] = useState(false)
  const mode = recovering ? 'forgot_password' : view
  const requiresChallenge = Boolean(siteKey && mode !== 'update_password')

  const onToken = useCallback((value: string | null) => {
    if (attempt !== generation.current) return
    token.current = value
    setVerified(Boolean(value))
  }, [attempt])

  function renewChallenge() {
    onToken(null)
    setAttempt(++generation.current)
  }

  async function run(label: string, action: () => Promise<void>) {
    pending.current = true
    setBusy(label)
    setFeedback(null)
    try {
      await action()
    } catch (error) {
      setFeedback({ text: error instanceof Error ? error.message : 'Authentication failed. Try again.', error: true })
    } finally {
      pending.current = false
      setBusy(null)
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const captchaToken = token.current ?? undefined
    if (pending.current || (requiresChallenge && !captchaToken)) return
    const fields = new FormData(event.currentTarget)
    const email = String(fields.get('email') ?? '').trim()
    const password = String(fields.get('password') ?? '')
    if (requiresChallenge) renewChallenge()
    void run(labels[mode], async () => {
      switch (mode) {
        case 'sign_in': {
          const { error } = await auth.signInWithPassword({ email, password, ...(captchaToken && { options: { captchaToken } }) })
          if (error) throw error
          break
        }
        case 'sign_up': {
          const { data, error } = await auth.signUp({ email, password, options: { emailRedirectTo: redirectTo, captchaToken } })
          if (error) throw error
          if (!data.session) setFeedback({ text: 'Check your email for a confirmation link.' })
          break
        }
        case 'forgot_password': {
          const { error } = await auth.resetPasswordForEmail(email, { redirectTo, captchaToken })
          if (error) throw error
          setFeedback({ text: 'If an account exists for that address, you’ll receive a password reset link.' })
          break
        }
        case 'update_password': {
          const { error } = await auth.updateUser({ password })
          if (error) throw error
          router.replace(redirectTo)
          break
        }
      }
    })
  }

  function switchMode() {
    renewChallenge()
    setFeedback(null)
    setRecovering(!recovering)
    if (!recovering) emailInput.current?.focus()
  }

  return (
    <div className="space-y-4">
      {mode !== 'update_password' && (
        <>
          <div className="space-y-2">
            {(['google', 'github'] as const).map((provider) => (
              <button key={provider} type="button" disabled={Boolean(busy)}
                className={`${buttonClass} flex items-center justify-center gap-2 border-white/18 bg-white/8 font-medium text-white/90 hover:bg-white/14`}
                onClick={() => {
                  if (!pending.current) void run(provider, async () => {
                    const { error } = await auth.signInWithOAuth({ provider, options: { redirectTo } })
                    if (error) throw error
                  })
                }}
              >
                <ProviderIcon provider={provider} />
                Continue with {provider === 'google' ? 'Google' : 'GitHub'}
              </button>
            ))}
          </div>
          <div className="flex items-center gap-3 text-xs text-white/62 before:h-px before:flex-1 before:bg-white/16 after:h-px after:flex-1 after:bg-white/16">
            or continue with email
          </div>
        </>
      )}
      <form onSubmit={submit} className="space-y-4" aria-label={labels[mode]}>
        {mode !== 'update_password' && (
          <div>
            <label className={labelClass} htmlFor="email">Email address</label>
            <input ref={emailInput} className={inputClass} id="email" name="email" type="email" autoComplete="email" required
              placeholder="Your email address" />
          </div>
        )}
        {mode !== 'forgot_password' && (
          <div>
            <label className={labelClass} htmlFor="password">{mode === 'update_password' ? 'New password' : 'Password'}</label>
            <input className={inputClass} id="password" name="password" type="password" required
              autoComplete={mode === 'sign_in' ? 'current-password' : 'new-password'} placeholder="Your password" />
          </div>
        )}
        {siteKey && requiresChallenge && <Turnstile key={attempt} siteKey={siteKey} onToken={onToken} />}
        <button type="submit" disabled={Boolean(busy) || (requiresChallenge && !verified)}
          className={`${buttonClass} border-[#f4b47e]/45 bg-[#f4b47e]/92 font-semibold text-[#12102a] hover:bg-[#ffd6b0]`}>
          {busy === labels[mode] ? `${busy}…` : labels[mode]}
        </button>
        {view === 'sign_in' && (
          <div className="text-center text-sm">
            <button type="button" disabled={Boolean(busy)} className={linkClass} onClick={switchMode}>
              {recovering ? 'Back to sign in' : 'Forgot your password?'}
            </button>
          </div>
        )}
      </form>
      {feedback && (
        <p role={feedback.error ? 'alert' : 'status'} className={`text-sm ${feedback.error ? 'text-red-200' : 'text-white/85'}`}>
          {feedback.text}
        </p>
      )}
    </div>
  )
}
