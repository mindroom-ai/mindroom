'use client'

import { Suspense, useEffect, useState } from 'react'
import Link from 'next/link'
import { useSearchParams } from 'next/navigation'
import { setSsoCookie } from '@/lib/api'
import { sanitizePostAuthRedirect } from '@/lib/auth/redirect'
import { getRuntimeConfig } from '@/lib/runtime-config'

export const dynamic = 'force-dynamic'

function CompleteInner() {
  const search = useSearchParams()
  const { platformDomain } = getRuntimeConfig()
  const next = sanitizePostAuthRedirect(search.get('next'), platformDomain)
  const requiresSsoCookie = next.startsWith('https://') &&
    new URL(next).hostname === `api.${platformDomain.trim().toLowerCase()}`
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let canceled = false
    const go = async () => {
      let cookieSet = false
      try {
        cookieSet = (await setSsoCookie()).ok
      } catch {
        // Treat a rejected request like an unsuccessful response.
      }
      if (canceled) return
      if (requiresSsoCookie && !cookieSet) {
        // Without the cookie, the API redirects back to sign-in.
        setFailed(true)
        return
      }
      window.location.href = next
    }
    void go()
    return () => {
      canceled = true
    }
  }, [next, requiresSsoCookie])

  return (
    <div className="min-h-screen flex items-center justify-center">
      <div className="text-center text-gray-600">
        {failed ? (
          <>
            <p role="alert">Could not complete sign-in for this service.</p>
            <Link href="/dashboard" className="mt-3 inline-block underline">Go to dashboard</Link>
          </>
        ) : 'Completing sign in...'}
      </div>
    </div>
  )
}

export default function AuthCompletePage() {
  return (
    <Suspense fallback={
      <div className="min-h-screen flex items-center justify-center">
        <div className="text-center text-gray-600">Completing sign in...</div>
      </div>
    }>
      <CompleteInner />
    </Suspense>
  )
}
