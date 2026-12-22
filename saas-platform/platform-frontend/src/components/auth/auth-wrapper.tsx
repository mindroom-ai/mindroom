'use client'

import { HostedAuthForm, type AuthView } from './hosted-auth-form'
import { createClient } from '@/lib/supabase/client'
import {
  getBrowserRuntimeConfig,
  isSupabaseConfigured,
  type RuntimeConfig,
} from '@/lib/runtime-config'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useRouter } from 'next/navigation'

interface AuthWrapperProps {
  view?: AuthView
  redirectTo?: string
}

function readRuntimeConfig(): RuntimeConfig | null {
  if (typeof window === 'undefined') {
    return null
  }

  try {
    return getBrowserRuntimeConfig()
  } catch {
    return null
  }
}

function LoadingAuth() {
  return (
    <div className="rounded-lg border border-white/16 bg-white/8 px-4 py-3 text-sm text-white/72">
      Loading authentication...
    </div>
  )
}

function UnavailableAuth({ view }: Pick<AuthWrapperProps, 'view'>) {
  const label = view === 'sign_up' ? 'Account signup' : view === 'update_password' ? 'Password reset' : 'Sign in'

  return (
    <div className="rounded-lg border border-[#f4b47e]/25 bg-[#f4b47e]/10 px-4 py-3 text-sm text-[#ffe4cc]">
      <p className="font-medium">{label} is not available yet.</p>
      <p className="mt-1 text-[#ffd6b0]/86">
        The hosted account backend is not configured for this deployment.
      </p>
    </div>
  )
}

function ConfiguredAuthWrapper({
  view = 'sign_in',
  redirectTo,
  runtimeConfig,
}: AuthWrapperProps & { runtimeConfig: RuntimeConfig }) {
  const [checkingSession, setCheckingSession] = useState(true)
  const [canUpdatePassword, setCanUpdatePassword] = useState(false)
  const hasRedirected = useRef(false)
  const router = useRouter()
  const supabase = useMemo(() => createClient(runtimeConfig), [runtimeConfig])
  const { auth } = supabase
  const computedRedirect = redirectTo?.startsWith('http')
    ? redirectTo
    : `${window.location.origin}${redirectTo || '/auth/callback'}`

  useEffect(() => {
    let active = true
    let pendingVerification: Promise<void> | null = null
    function redirect() {
      if (!active || hasRedirected.current) return
      hasRedirected.current = true
      setCheckingSession(true)
      router.replace(computedRedirect)
    }

    function verifySession() {
      if (!active || hasRedirected.current) return
      return pendingVerification ??= Promise.resolve()
        .then(() => auth.getUser())
        .catch(() => null)
        .then((result) => {
          if (!active || !result || result.error || !result.data.user) return
          if (view === 'update_password') setCanUpdatePassword(true)
          else redirect()
        })
        .finally(() => { pendingVerification = null })
    }

    // SIGNED_IN can be emitted for a restored local session, not just a new sign-in.
    // Do not await in the listener: getUser() can need the same auth lock.
    const { data: { subscription } } = auth.onAuthStateChange((event, session) => {
      if (event === 'SIGNED_IN' && session) void verifySession()
    })

    async function checkInitialSession() {
      try {
        const { data: { session }, error } = await auth.getSession()
        if (!error && session) await verifySession()
      } catch {
        // Let visitors sign in if the local session cannot be read.
      }
      if (active && !hasRedirected.current) setCheckingSession(false)
    }
    void checkInitialSession()

    return () => {
      active = false
      subscription.unsubscribe()
    }
  }, [auth, computedRedirect, router, view])

  if (checkingSession) return <LoadingAuth />

  if (view === 'update_password' && !canUpdatePassword) {
    return <p role="alert" className="text-sm text-red-200">Open a password reset link to set a new password.</p>
  }

  return (
    <HostedAuthForm
      key={view}
      auth={auth}
      view={view}
      redirectTo={computedRedirect}
      siteKey={runtimeConfig.turnstileSiteKey}
    />
  )
}

/** Render hosted auth once browser runtime config resolves. */
export function AuthWrapper({ view = 'sign_in', redirectTo }: AuthWrapperProps) {
  const [runtimeConfig, setRuntimeConfig] = useState<RuntimeConfig | null | undefined>(undefined)

  useEffect(() => {
    setRuntimeConfig(readRuntimeConfig())
  }, [])

  if (runtimeConfig === undefined) {
    return <LoadingAuth />
  }

  if (runtimeConfig === null || !isSupabaseConfigured(runtimeConfig)) {
    return <UnavailableAuth view={view} />
  }

  return <ConfiguredAuthWrapper view={view} redirectTo={redirectTo} runtimeConfig={runtimeConfig} />
}
