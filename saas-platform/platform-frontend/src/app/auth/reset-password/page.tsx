import { AuthShell } from '@/components/auth/auth-shell'
import { AuthWrapper } from '@/components/auth/auth-wrapper'
import { authPageRedirect } from '@/lib/auth/redirect'
import { getServerRuntimeConfig } from '@/lib/runtime-config'

export default async function ResetPasswordPage({ searchParams }: { searchParams: Promise<{ next?: string }> }) {
  const { platformDomain } = getServerRuntimeConfig({ requireSupabase: false })
  const { nextTarget, switchQuery } = authPageRedirect((await searchParams).next, platformDomain)

  return (
    <AuthShell
      title="Reset your password"
      subtitle="Choose a new password for your MindRoom account."
      switchText="Back to"
      switchHref={`/auth/login${switchQuery}`}
      switchLabel="sign in"
    >
      <AuthWrapper view="update_password" redirectTo={`/auth/complete?next=${encodeURIComponent(nextTarget)}`} />
    </AuthShell>
  )
}
