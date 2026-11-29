import type { PricingConfig, Subscription } from '@/lib/api'

/** The public pricing config lists plans from smallest to largest. */
export function planRank(plans: PricingConfig['plans'], plan: string): number {
  return plan === 'free' ? -1 : Object.keys(plans).indexOf(plan)
}

/** Whether choosing `candidate` would move an account on `currentTier` to a smaller plan. */
export function isDowngrade(plans: PricingConfig['plans'], currentTier: string | null, candidate: string): boolean {
  const candidateRank = planRank(plans, candidate)
  return currentTier !== null && candidateRank >= 0 && candidateRank < planRank(plans, currentTier)
}

/** Days of free trial a customer's first plan starts with, or 0 when trials are off. */
export function trialDays(pricing: Pick<PricingConfig, 'trial'>): number {
  return pricing.trial.enabled ? pricing.trial.days : 0
}

/** A subscription's recorded Stripe price per billing cycle, such as `$96/year`, with cents only when it has them. */
export function formatRecordedPrice(cents: number, billingCycle: Subscription['billing_cycle']): string {
  const dollars = cents % 100 === 0 ? String(cents / 100) : (cents / 100).toFixed(2)
  return `$${dollars}/${billingCycle === 'yearly' ? 'year' : 'month'}`
}
