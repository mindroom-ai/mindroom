import { PlausibleAnalytics } from '@/components/PlausibleAnalytics'

export default function PrivacyPage() {
  return (
    <main className="max-w-3xl px-6 py-12 mx-auto space-y-6">
      <PlausibleAnalytics />
      <header className="space-y-2">
        <p className="text-sm text-muted-foreground">Last reviewed: November 28, 2026</p>
        <h1 className="text-3xl font-semibold">MindRoom Privacy Notice</h1>
        <p className="text-base text-muted-foreground">
          This hosted control-plane notice supplements the canonical MindRoom privacy policy.
        </p>
      </header>
      <section className="space-y-3">
        <h2 className="text-xl font-semibold">Information We Collect</h2>
        <p>
          We process account profile and status data, subscriptions and payments, hosted instance records,
          audit events, and consent choices needed to operate the service.
        </p>
      </section>
      <section className="space-y-3">
        <h2 className="text-xl font-semibold">How Information Is Used</h2>
        <p>
          This data supports service operation, billing, security, fraud prevention, compliance, and the
          preferences you select.
        </p>
      </section>
      <section className="space-y-3">
        <h2 className="text-xl font-semibold">Google API Services</h2>
        <p>
          When you connect a Google integration, MindRoom uses your Google identity and the data you authorize,
          such as calendar events, documents, spreadsheets, or tasks, only to provide the features you request.
          Relevant results may be sent to your configured AI model provider to complete your request. MindRoom
          does not use Google user data to train AI models, sell it, or share it for advertising.
        </p>
        <p>
          For hosted connections using MindRoom&apos;s shared Google app, the platform processes the authorization
          code and exchanges or refreshes tokens on behalf of your installation. The platform relay does not
          store tokens or read your Google Workspace content. You can disconnect in MindRoom or revoke access
          in your Google Account.
        </p>
        <p>
          The MindRoom software&apos;s use and transfer of information received from Google APIs adheres to the{' '}
          <a className="text-primary" href="https://developers.google.com/terms/api-services-user-data-policy">Google API Services User Data Policy</a>,
          including the Limited Use requirements.
        </p>
      </section>
      <section className="space-y-3">
        <h2 className="text-xl font-semibold">Retention</h2>
        <p>
          Hosted cleanup schedules soft-deleted application accounts for removal after a seven-day grace
          period, and ordinary audit logs after 90 days. Some security and
          deletion audit events are excluded from ordinary audit cleanup.
        </p>
      </section>
      <section className="space-y-3">
        <h2 className="text-xl font-semibold">Third Parties</h2>
        <p>
          The hosted control plane uses Supabase for database and authentication services and Stripe for
          payment processing. Matrix homeserver and installation operators have their own data boundaries.
          Public pages of this site, not the signed-in dashboard, count page views, link clicks, downloads, and
          form submissions (never their contents) with a self-hosted instance of Plausible Analytics, which sets
          no cookies and reports only aggregate statistics.
        </p>
      </section>
      <section className="space-y-3">
        <h2 className="text-xl font-semibold">Contact</h2>
        <p>
          Read the full <a className="text-primary" href="https://docs.mindroom.chat/privacy/">MindRoom privacy policy</a>.
          For private account, privacy, or data requests, email <a className="text-primary" href="mailto:support@mindroom.chat">support@mindroom.chat</a>.
          For general policy questions, use <a className="text-primary" href="https://github.com/mindroom-ai/mindroom/issues">MindRoom GitHub issues</a> without posting personal data or private account details.
        </p>
      </section>
    </main>
  )
}
