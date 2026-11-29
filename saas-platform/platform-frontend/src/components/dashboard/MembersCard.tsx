'use client'

import { useEffect, useState, type FormEvent } from 'react'
import Link from 'next/link'
import { Copy, MailPlus } from 'lucide-react'
import { Card, CardHeader, CardSection } from '@/components/ui/Card'
import {
  inviteInstanceMember, listInstanceMembers, removeInstanceMember,
  type Instance, type InstanceMember, type InstanceMembersResponse,
} from '@/lib/api'

const activeSessionWarning = 'Future MindRoom OIDC sign-ins are blocked immediately. ' +
  'This does not terminate existing Matrix sessions or disable any local Matrix password they set. ' +
  'Ban them from shared rooms (including #lobby) in MindRoom Chat; kicking alone lets them rejoin public rooms. ' +
  'On workspaces with personal agents, they can still use an existing session to access their private Mind ' +
  "and spend the workspace's model budget until you remove or disable personal agents or reset the instance."
const mutedText = 'text-sm text-gray-600 dark:text-gray-400'

function errorDetail(error: unknown, fallback: string): string {
  if (error instanceof Error) {
    try {
      const detail = JSON.parse(error.message)?.detail
      if (typeof detail === 'string') return detail
    } catch {
      // Network errors and non-JSON responses use the local fallback.
    }
  }
  return fallback
}

export function MembersCard({ instanceId, userId }: { instanceId: Instance['instance_id']; userId: string }) {
  const [roster, setRoster] = useState<InstanceMembersResponse | null>(null)
  const [loadError, setLoadError] = useState('')
  const [loadVersion, setLoadVersion] = useState(0)
  const [email, setEmail] = useState('')
  const [busy, setBusy] = useState(false)
  const [feedback, setFeedback] = useState<{ message: string; error?: boolean } | null>(null)

  useEffect(() => {
    let current = true
    listInstanceMembers(instanceId, userId)
      .then(result => { if (current) setRoster(result) })
      .catch(error => { if (current) setLoadError(errorDetail(error, 'Could not load workspace members.')) })
    return () => { current = false }
  }, [instanceId, userId, loadVersion])

  const refreshRoster = () => {
    setRoster(null)
    setLoadError('')
    setLoadVersion(version => version + 1)
  }

  const atCapacity = !!roster && roster.max_members !== null && roster.seats_used >= roster.max_members
  const overLimit = !!roster && roster.max_members !== null && roster.active_seats > roster.max_members
  const inviteDisabled = busy || !roster?.multi_user_ready || atCapacity

  async function invite(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (inviteDisabled || !email.trim()) return
    setBusy(true)
    setFeedback(null)
    try {
      await inviteInstanceMember(instanceId, email.trim(), userId)
      setEmail('')
      setFeedback({ message: 'Seat reserved. Share the Chat login link with your invitee.' })
      refreshRoster()
    } catch (error) {
      setFeedback({ message: errorDetail(error, 'Could not invite member. Try again.'), error: true })
    } finally {
      setBusy(false)
    }
  }

  async function remove(member: InstanceMember) {
    if (busy) return
    const prompt = member.joined_at
      ? `Remove ${member.invited_email}?\n\n${activeSessionWarning}`
      : `Remove the invitation for ${member.invited_email}?`
    if (!window.confirm(prompt)) return
    setBusy(true)
    setFeedback(null)
    try {
      const result = await removeInstanceMember(instanceId, member.id, userId)
      if (!result.success) throw new Error()
      setFeedback({ message: result.active_session_warning ? `Member removed. ${activeSessionWarning}` : result.message })
      refreshRoster()
    } catch (error) {
      setFeedback({ message: errorDetail(error, 'Could not remove member. Try again.'), error: true })
    } finally {
      setBusy(false)
    }
  }

  async function copyLink(url: string) {
    try {
      await navigator.clipboard.writeText(url)
      setFeedback({ message: 'Chat login link copied.' })
    } catch {
      setFeedback({ message: 'Could not copy automatically. Select and copy the link below.', error: true })
    }
  }

  return (
    <Card>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <CardHeader>Members</CardHeader>
        {roster && (
          <span className="rounded-full bg-brand-50 px-3 py-1 text-sm font-semibold text-brand-800 dark:bg-brand-900/40 dark:text-brand-200">
            {roster.max_members === null
              ? `${roster.seats_used} seats used · Unlimited`
              : `${roster.seats_used} of ${roster.max_members} seats used`}
          </span>
        )}
      </div>
      {feedback && (
        <p role={feedback.error ? 'alert' : 'status'} className={`mt-3 text-sm ${feedback.error ? 'text-red-700 dark:text-red-300' : 'text-gray-700 dark:text-gray-200'}`}>
          {feedback.message}
        </p>
      )}
      {loadError ? (
        <div className="mt-3 flex flex-wrap items-center gap-3 text-sm">
          <p role="alert" className="text-red-700 dark:text-red-300">{loadError}</p>
          <button type="button" onClick={refreshRoster} className="font-medium underline">Try again</button>
        </div>
      ) : !roster && <p className={`mt-3 ${mutedText}`}>Loading members…</p>}
      {roster && (
        <>
          {overLimit && (
            <p role="alert" className="mt-4 rounded-lg bg-amber-50 p-3 text-sm text-amber-900 dark:bg-amber-900/25 dark:text-amber-200">
              Your workspace exceeds your plan&apos;s seat limit — remove extra members or upgrade so non-owner members can sign in again.
            </p>
          )}
          {!roster.multi_user_ready && (
            <p className="mt-4 rounded-lg bg-amber-50 p-3 text-sm text-amber-900 dark:bg-amber-900/25 dark:text-amber-200">
              Update or re-provision this instance to enable member invites.
            </p>
          )}
          <CardSection className="space-y-3">
            <h3 className="font-semibold">Invite by email</h3>
            <p className={mutedText}>Pending invites reserve a seat. Share the Chat login link so invitees can sign in with the email you invited.</p>
            <p className={mutedText}>Personal agents share one sandbox runner per workspace—only invite people you trust with workspace files.</p>
            {roster.max_members === 1 ? (
              <Link href="/dashboard/billing/upgrade" className="inline-block text-sm font-medium text-brand-700 underline dark:text-brand-300">
                Upgrade to Hobby ($20/mo) for up to 5 seats (including you).
              </Link>
            ) : atCapacity && !overLimit && <p className={mutedText}>All seats are reserved.</p>}
            <form onSubmit={invite} className="flex flex-wrap items-center gap-2">
              <input
                aria-label="Email address"
                type="email"
                name="email"
                placeholder="Email address"
                required
                value={email}
                disabled={inviteDisabled}
                onChange={event => setEmail(event.target.value)}
                className="min-w-40 flex-1 rounded-lg border border-gray-300 bg-transparent px-3 py-2 text-sm disabled:opacity-50 dark:border-gray-600"
              />
              <button type="submit" disabled={inviteDisabled} className="inline-flex items-center gap-2 rounded-lg bg-brand-700 px-4 py-2 text-sm font-semibold text-white hover:bg-brand-800 disabled:opacity-50">
                <MailPlus className="h-4 w-4" /> Invite
              </button>
            </form>
          </CardSection>
          <CardSection>
            <h3 className="mb-2 font-semibold">Chat login link</h3>
            <div className="flex flex-wrap items-center gap-2">
              <input aria-label="Chat login link" readOnly value={roster.chat_login_url} onFocus={event => event.target.select()}
                className="min-w-40 flex-1 rounded-lg border border-gray-300 bg-transparent px-3 py-2 font-mono text-sm dark:border-gray-600" />
              <button type="button" onClick={() => copyLink(roster.chat_login_url)} aria-label="Copy Chat login link"
                className="inline-flex items-center gap-2 rounded-lg border border-gray-300 px-4 py-2 text-sm font-medium hover:bg-gray-50 dark:border-gray-600 dark:hover:bg-gray-700">
                <Copy className="h-4 w-4" /> Copy
              </button>
            </div>
          </CardSection>
          <CardSection>
            <h3 className="mb-2 font-semibold">Workspace roster</h3>
            <ul className="divide-y divide-gray-200 dark:divide-gray-700">
              {roster.members.filter(member => member.status !== 'revoked').map(member => (
                <li key={member.id} className="flex flex-wrap items-center gap-x-4 gap-y-2 py-3">
                  <div className="min-w-0 flex-1 break-all">
                    <p className="font-medium">{member.invited_email}</p>
                    <p className={`font-mono ${mutedText}`}>
                      {member.status === 'invited' ? 'Handle assigned on first sign-in' : member.matrix_user_id}
                    </p>
                  </div>
                  <span className="rounded-full bg-gray-100 px-2.5 py-1 text-xs font-medium text-gray-700 dark:bg-gray-700 dark:text-gray-200">
                    {member.role === 'owner' ? 'Owner' : member.status === 'active' ? 'Active' : 'Invited'}
                  </span>
                  {member.role !== 'owner' && (
                    <button type="button" disabled={busy} onClick={() => remove(member)} aria-label={`Remove ${member.invited_email}`}
                      className="rounded-lg border border-red-200 px-3 py-1.5 text-sm font-medium text-red-700 hover:bg-red-50 disabled:opacity-50 dark:border-red-800 dark:text-red-300 dark:hover:bg-red-900/30">
                      Remove
                    </button>
                  )}
                </li>
              ))}
            </ul>
            <p className={`mt-3 ${mutedText}`}>
              Invited members join <strong>#lobby</strong> and automatically get their own private Mind agent and personal room on personal-agent workspaces.
              Any existing <strong>#personal</strong> room stays invite-only by default.
              Create a shared room in MindRoom Chat to collaborate together.
            </p>
          </CardSection>
        </>
      )}
    </Card>
  )
}
