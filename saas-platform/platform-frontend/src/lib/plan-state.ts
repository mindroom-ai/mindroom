import type { Subscription } from '@/hooks/useSubscription'

/**
 * Where an account stands with hosted plans: it never chose one (`none`), Stripe ended its plan so choosing a plan
 * starts a new subscription (`ended`), its plan cannot run an instance until billing is fixed in the Stripe portal
 * (`needs_billing`), or its plan runs one (`active`).
 */
export type PlanState = 'none' | 'ended' | 'needs_billing' | 'active'

type PlanFields = Pick<Subscription, 'tier' | 'can_run_instances' | 'stripe_subscription_ended'>

export function planState(subscription: PlanFields | null | undefined): PlanState {
  if (!subscription || subscription.tier === 'free') return 'none'
  if (subscription.can_run_instances) return 'active'
  return subscription.stripe_subscription_ended ? 'ended' : 'needs_billing'
}

/** The plan an account is still on, or null if it has no plan or Stripe ended it. */
export function currentPlanTier(subscription: PlanFields | null | undefined): Subscription['tier'] | null {
  const state = planState(subscription)
  return subscription && (state === 'active' || state === 'needs_billing') ? subscription.tier : null
}

/** What an account whose plan cannot run an instance does next, as a sentence opener and a button. */
export function planAction(state: Exclude<PlanState, 'active'>): { step: string; label: string; href: string } {
  if (state === 'none') return { step: 'A subscription is required', label: 'View billing', href: '/dashboard/billing' }
  return {
    step: state === 'ended' ? 'Check whether you can restore billing' : 'Add or restore billing',
    label: 'Open billing',
    href: '/dashboard/billing',
  }
}
