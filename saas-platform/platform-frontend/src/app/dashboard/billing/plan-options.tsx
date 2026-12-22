import Link from 'next/link'
import { useEffect, useState } from 'react'
import { listInstances, type Subscription } from '@/lib/api'
import { logger } from '@/lib/logger'
import { planState } from '@/lib/plan-state'

export function usePlanOptions(subscription: Subscription | null) {
  const state = planState(subscription)
  const owner = state === 'ended' ? subscription?.account_id : undefined
  const [checked, setChecked] = useState<{ owner: string; removed: boolean } | null>(null)

  useEffect(() => {
    if (!owner) return
    let current = true
    // Only a successful inventory can rule out recovery. Checkout decides eligibility.
    listInstances(owner)
      .then(({ instances }) => {
        if (current) setChecked({ owner, removed: instances.every(row => row.status === 'deprovisioned') })
      })
      .catch(error => {
        logger.error('Could not check for a retained workspace', error)
        if (current) setChecked({ owner, removed: false })
      })
    return () => { current = false }
  }, [owner])

  if (state === 'none') return 'paused'
  if (state !== 'ended') return 'manage'
  if (!owner) return 'recovery'
  if (checked?.owner !== owner) return 'checking'
  return checked.removed ? 'paused' : 'recovery'
}

export const recoveryMessage = 'If your workspace is still retained, you can choose a plan to request recovery.'

export function SubscriptionUnavailable() {
  return <p role="status">Could not load your subscription. Refresh the page to check your billing options.</p>
}

export function CheckoutNotice() {
  return (
    <p role="status" className="text-sm leading-6 text-gray-600 dark:text-gray-300">
      New hosted subscriptions are paused.{' '}
      <Link href="/#self-host" className="font-semibold text-brand-700 hover:underline dark:text-brand-400">
        Self-host MindRoom
      </Link>{' '}
      or <a className="underline" href="mailto:support@mindroom.chat">contact support</a> for help.
    </p>
  )
}
