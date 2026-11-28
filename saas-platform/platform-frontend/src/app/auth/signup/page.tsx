import { AuthShell } from '@/components/auth/auth-shell'
import { AuthWrapper } from '@/components/auth/auth-wrapper'
import { authPageRedirect } from '@/lib/auth/redirect'
import { getServerRuntimeConfig } from '@/lib/runtime-config'
import { headers } from 'next/headers'
import Link from 'next/link'

export default async function SignupPage({ searchParams }: { searchParams: Promise<{ plan?: string; redirect_to?: string }> }) {
  const { plan, redirect_to } = await searchParams
  // Without an auth continuation, keep the plan picked on the landing page preselected.
  let redirectTo = plan
    ? `/auth/callback?next=${encodeURIComponent(`/dashboard/billing/upgrade?plan=${encodeURIComponent(plan)}`)}`
    : undefined
  let switchHref = '/auth/login'

  if (redirect_to) {
    const { platformDomain } = getServerRuntimeConfig({ requireSupabase: false })
    const { nextTarget, switchQuery } = authPageRedirect(redirect_to, platformDomain)
    const host = (await headers()).get('host')
    const base = platformDomain ? `https://app.${platformDomain}` : (host ? `https://${host}` : '')
    redirectTo = `${base}/auth/callback?next=${encodeURIComponent(nextTarget)}`
    switchHref += switchQuery
  }

  return (
    <AuthShell
      title="Create your MindRoom"
      subtitle="Start with a hosted workspace and bring agents into rooms."
      switchText="Already have an account?"
      switchHref={switchHref}
      switchLabel="Sign in"
      footer={(
        <>
          By signing up, you agree to our{' '}
          <Link href="/terms" className="text-[#f4b47e] transition-colors hover:text-[#ffd6b0]">
            Terms of Service
          </Link>{' '}
          and{' '}
          <Link href="/privacy" className="text-[#f4b47e] transition-colors hover:text-[#ffd6b0]">
            Privacy Policy
          </Link>
          .
        </>
      )}
    >
      <AuthWrapper view="sign_up" redirectTo={redirectTo} />
    </AuthShell>
  )
}
