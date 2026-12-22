import { getServerRuntimeConfig } from '@/lib/runtime-config'
import { createServerClientSupabase } from '@/lib/supabase/server'
import { logger } from '@/lib/logger'
import { NextResponse } from 'next/server'
import { sanitizePostAuthRedirect } from '@/lib/auth/redirect'

export async function GET(request: Request) {
  const requestUrl = new URL(request.url)
  const code = requestUrl.searchParams.get('code')
  const { apiUrl, platformDomain } = getServerRuntimeConfig()
  const next = sanitizePostAuthRedirect(requestUrl.searchParams.get('next'), platformDomain)

  const publicUrl = platformDomain
    ? `https://app.${platformDomain}`
    : `https://${request.headers.get('host')}`

  if (code) {
    const supabase = await createServerClientSupabase()
    // PKCE recovery emits PASSWORD_RECOVERY during exchange rather than SIGNED_IN.
    let isRecovery = false
    const { data: { subscription } } = supabase.auth.onAuthStateChange((event) => {
      if (event === 'PASSWORD_RECOVERY') isRecovery = true
    })
    const { error } = await supabase.auth.exchangeCodeForSession(code).finally(() => subscription.unsubscribe())

    if (!error) {
      if (isRecovery) {
        const resetUrl = new URL('/auth/reset-password', publicUrl)
        resetUrl.searchParams.set('next', next)
        return NextResponse.redirect(resetUrl)
      }

      // Get the session to make API call
      const { data: { session } } = await supabase.auth.getSession()

      if (session && next.startsWith('/admin')) {
        // Check if user is admin via API
        try {
          const response = await fetch(`${apiUrl}/my/account/admin-status`, {
            headers: {
              'Authorization': `Bearer ${session.access_token}`,
              'Content-Type': 'application/json',
            },
          })

          if (response.ok) {
            const data = await response.json()

            // If user is admin and was trying to go to admin, redirect there
            if (data.is_admin) {
              // Use normal admin redirect
              return NextResponse.redirect(new URL(next, publicUrl))
            }
          }
        } catch (err) {
          logger.error('Error checking admin status:', err)
        }
      }
    }
  }

  // Redirect to a client page that sets the SSO cookie before navigating to `next`
  const completeUrl = new URL('/auth/complete', publicUrl)
  completeUrl.searchParams.set('next', next)
  return NextResponse.redirect(completeUrl)
}
