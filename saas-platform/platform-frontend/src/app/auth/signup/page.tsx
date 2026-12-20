import { AuthShell } from '@/components/auth/auth-shell'
import { AuthWrapper } from '@/components/auth/auth-wrapper'
import { authPageRedirect } from '@/lib/auth/redirect'
import { getServerRuntimeConfig } from '@/lib/runtime-config'
import { headers } from 'next/headers'
import Link from 'next/link'

export default async function SignupPage({ searchParams }: { searchParams: Promise<{ plan?: string; redirect_to?: string }> }) {
  const { redirect_to } = await searchParams
  const { platformDomain } = getServerRuntimeConfig({ requireSupabase: false })
  const { nextTarget, switchQuery } = authPageRedirect(redirect_to, platformDomain)

  if (!switchQuery) {
    return (
      <AuthShell
        title="Hosted MindRoom"
        subtitle="Hosted MindRoom isn’t accepting new customers."
        switchText="Already a customer?"
        switchHref="/auth/login"
        switchLabel="Sign in"
      >
        <Link href="/#self-host" className="block rounded-lg bg-white/10 py-3 text-center font-medium hover:bg-white/15">
          Self-host MindRoom
        </Link>
      </AuthShell>
    )
  }

  const host = (await headers()).get('host')
  const base = platformDomain ? `https://app.${platformDomain}` : (host ? `https://${host}` : '')
  const redirectTo = `${base}/auth/callback?next=${encodeURIComponent(nextTarget)}`

  return (
    <AuthShell
      title="Join a workspace"
      subtitle="Create an account with the email address your invitation was sent to."
      switchText="Already have an account?"
      switchHref={`/auth/login${switchQuery}`}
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
