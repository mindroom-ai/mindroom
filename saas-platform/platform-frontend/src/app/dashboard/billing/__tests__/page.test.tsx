import { render, screen, waitFor } from '@testing-library/react'
import '@testing-library/jest-dom'
import BillingPage from '../page'
import { getPricingConfig, listInstances } from '@/lib/api'
import { useSubscription } from '@/hooks/useSubscription'

jest.mock('@/hooks/useSubscription', () => ({
  useSubscription: jest.fn(),
}))

jest.mock('@/lib/api', () => ({
  createPortalSession: jest.fn(),
  listInstances: jest.fn(),
  getPricingConfig: jest.fn(),
}))

jest.mock('@/lib/logger', () => ({
  logger: {
    error: jest.fn(),
  },
}))

const enterprisePricing = {
  product: {
    name: 'MindRoom',
    description: 'Hosted MindRoom',
    metadata: { platform: 'saas' },
  },
  plans: {
    enterprise: {
      name: 'Enterprise',
      price_monthly: 'custom',
      price_yearly: 'custom',
      description: 'Custom enterprise plan',
      features: ['Dedicated support'],
      recommended: false,
      included_ai_budget_usd: 0,
      requires_customer_provider_keys: false,
      resource_profile: 'pro',
    },
  },
  trial: {
    enabled: false,
    days: 0,
    applicable_plans: [],
  },
  discounts: {
    annual_percentage: 20,
  },
}

const noPlanPricing = {
  ...enterprisePricing,
  trial: { enabled: false, days: 3, applicable_plans: ['byok', 'hobby', 'pro'] },
  plans: {
    free: {
      name: 'No plan',
      price_monthly: 0,
      price_yearly: 0,
      description: 'Choose a plan to run a hosted MindRoom instance',
      features: [],
      recommended: false,
      included_ai_budget_usd: 0,
      requires_customer_provider_keys: true,
      resource_profile: 'small',
    },
  },
}

describe('BillingPage', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    ;(listInstances as jest.Mock).mockResolvedValue({ instances: [{ status: 'stopped', lifecycle_stopped_at: '2026-12-01' }] })
    ;(useSubscription as jest.Mock).mockReturnValue({
      subscription: {
        tier: 'enterprise',
        status: 'active',
        stripe_subscription_id: null,
      },
      loading: false,
      refresh: jest.fn(),
    })
    ;(getPricingConfig as jest.Mock).mockResolvedValue(enterprisePricing)
  })

  it('renders enterprise custom pricing without a monthly suffix', async () => {
    render(<BillingPage />)

    await waitFor(() => {
      expect(screen.getByText('Enterprise')).toBeInTheDocument()
    })

    expect(screen.getByText('Custom')).toBeInTheDocument()
    expect(screen.queryByText('custom/month')).not.toBeInTheDocument()
  })

  it.each([
    ['the yearly price a yearly subscriber pays', { price_cents: 9600, billing_cycle: 'yearly' }, '$96/year'],
    ['the monthly price a monthly subscriber pays', { price_cents: 800, billing_cycle: 'monthly' }, '$8/month'],
    ['a recorded price with cents', { price_cents: 18240, billing_cycle: 'yearly' }, '$182.40/year'],
    ["the plan's monthly price before Stripe records one", { price_cents: null, billing_cycle: null }, '$10/month'],
  ])('shows %s', async (_case, recordedPrice, shown) => {
    ;(useSubscription as jest.Mock).mockReturnValue({
      subscription: {
        tier: 'byok',
        status: 'active',
        can_run_instances: true,
        stripe_subscription_ended: false,
        stripe_subscription_id: 'sub_123',
        ...recordedPrice,
      },
      loading: false,
      refresh: jest.fn(),
    })
    ;(getPricingConfig as jest.Mock).mockResolvedValue({
      ...enterprisePricing,
      plans: {
        byok: { ...enterprisePricing.plans.enterprise, name: 'Your own keys', price_monthly: '$10', price_yearly: '$96' },
      },
    })

    render(<BillingPage />)

    expect(await screen.findByText(shown)).toBeInTheDocument()
  })

  it('shows a load error instead of claiming a missing subscription has no plan', async () => {
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: null, loading: false })
    render(<BillingPage />)

    expect(await screen.findByText(/could not load your subscription/i)).toBeInTheDocument()
    expect(screen.queryByText('No plan')).not.toBeInTheDocument()
  })

  it('hides purchase options for an account without a plan', async () => {
    ;(useSubscription as jest.Mock).mockReturnValue({
      subscription: { tier: 'free', status: 'active', stripe_subscription_id: null },
      loading: false,
      refresh: jest.fn(),
    })
    ;(getPricingConfig as jest.Mock).mockResolvedValue(noPlanPricing)

    render(<BillingPage />)

    await waitFor(() => {
      expect(screen.getByText('No plan')).toBeInTheDocument()
    })

    expect(screen.queryByText('$0/month')).not.toBeInTheDocument()
    expect(screen.queryByText('Active')).not.toBeInTheDocument()
    expect(screen.queryByText('Plan Includes:')).not.toBeInTheDocument()
    expect(screen.getByText(/new hosted subscriptions are paused/i)).toBeInTheDocument()
    expect(screen.queryByText('Available Plans')).not.toBeInTheDocument()
    expect(screen.queryByText(/Choose a plan/i)).not.toBeInTheDocument()
    expect(screen.queryByText(/free trial/i)).not.toBeInTheDocument()
  })

  it('shows an existing trial countdown even when new trials are disabled', async () => {
    ;(useSubscription as jest.Mock).mockReturnValue({
      subscription: {
        tier: 'hobby', status: 'trialing', can_run_instances: true,
        stripe_subscription_ended: false, stripe_subscription_id: 'sub_existing_trial',
        trial_ends_at: new Date(Date.now() + 36 * 60 * 60 * 1000).toISOString(),
      },
      loading: false,
      refresh: jest.fn(),
    })
    ;(getPricingConfig as jest.Mock).mockResolvedValue(noPlanPricing)

    render(<BillingPage />)

    expect(await screen.findByText(/Free trial until:/)).toBeInTheDocument()
    expect(screen.getByText(/2 days remaining/)).toBeInTheDocument()
  })

  it.each([{ instances: [] }, { instances: [{ status: 'deprovisioned', lifecycle_stopped_at: '2026-12-01' }] }])(
    'keeps portal access without purchase prompts after an ended plan with $instances',
    async result => {
      ;(listInstances as jest.Mock).mockResolvedValue(result)
      ;(useSubscription as jest.Mock).mockReturnValue({
        subscription: { account_id: 'owner', tier: 'hobby', status: 'cancelled', stripe_subscription_ended: true, stripe_subscription_id: 'sub_123' },
        loading: false,
      })

      render(<BillingPage />)

      expect(await screen.findByRole('link', { name: 'Self-host MindRoom' })).toHaveAttribute('href', '/#self-host')
      expect(screen.getByRole('button', { name: 'Manage Subscription' })).toBeEnabled()
      expect(screen.queryByText('Available Plans')).not.toBeInTheDocument()
      expect(screen.queryByText(/Choose a plan/i)).not.toBeInTheDocument()
    }
  )

  it('lets a lapsed plan holder with a retained workspace choose their old plan again', async () => {
    ;(useSubscription as jest.Mock).mockReturnValue({
      subscription: { account_id: 'owner', tier: 'hobby', status: 'cancelled', can_run_instances: false, stripe_subscription_ended: true, stripe_subscription_id: null },
      loading: false,
      refresh: jest.fn(),
    })
    ;(getPricingConfig as jest.Mock).mockResolvedValue({
      ...enterprisePricing,
      plans: {
        byok: { ...enterprisePricing.plans.enterprise, name: 'Your own keys', price_monthly: '$10', price_yearly: '$96', features: [] },
        hobby: { ...enterprisePricing.plans.enterprise, name: 'Hobby', price_monthly: '$20', price_yearly: '$192', features: [] },
      },
    })

    render(<BillingPage />)

    expect(await screen.findByRole('button', { name: 'Choose Hobby' })).toBeInTheDocument()
    expect(listInstances).toHaveBeenCalledWith('owner')
    expect(screen.getByText(/if your workspace is still retained/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Choose Your own keys' })).toBeInTheDocument()
    expect(screen.queryByText('Contact support to downgrade')).not.toBeInTheDocument()
  })

  it('dates a paid plan cancelled after its trial by the billing period, not the old trial end', async () => {
    ;(useSubscription as jest.Mock).mockReturnValue({
      subscription: {
        tier: 'hobby',
        status: 'active',
        can_run_instances: true,
        stripe_subscription_ended: false,
        stripe_subscription_id: 'sub_123',
        trial_ends_at: '2026-09-04T12:00:00Z',
        current_period_end: '2026-11-04T12:00:00Z',
        cancelled_at: '2026-10-05T12:00:00Z',
      },
      loading: false,
      refresh: jest.fn(),
    })
    ;(getPricingConfig as jest.Mock).mockResolvedValue(enterprisePricing)

    render(<BillingPage />)

    expect(await screen.findByText(new Date('2026-11-04T12:00:00Z').toLocaleDateString())).toBeInTheDocument()
    expect(screen.queryByText(new Date('2026-09-04T12:00:00Z').toLocaleDateString())).not.toBeInTheDocument()
  })

  it('keeps conditional recovery available if the workspace lookup fails', async () => {
    ;(listInstances as jest.Mock).mockRejectedValue(new Error('offline'))
    ;(useSubscription as jest.Mock).mockReturnValue({
      subscription: { account_id: 'owner', tier: 'hobby', status: 'cancelled', can_run_instances: false, stripe_subscription_ended: true, stripe_subscription_id: 'sub_123' },
      loading: false,
      refresh: jest.fn(),
    })
    ;(getPricingConfig as jest.Mock).mockResolvedValue(enterprisePricing)

    render(<BillingPage />)

    expect(await screen.findByText(/if your workspace is still retained/i)).toBeInTheDocument()
    expect(screen.getByText('Available Plans')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Update Payment Method/ })).not.toBeInTheDocument()
  })

  it.each([
    ['unpaid', /stopped until billing is fixed/],
    ['incomplete', /A successful payment is required/],
  ])('keeps a plan with status %s current and points to billing instead of a new checkout', async (status, message) => {
    ;(useSubscription as jest.Mock).mockReturnValue({
      subscription: { tier: 'hobby', status, can_run_instances: false, stripe_subscription_ended: false, stripe_subscription_id: 'sub_123' },
      loading: false,
      refresh: jest.fn(),
    })
    ;(getPricingConfig as jest.Mock).mockResolvedValue({
      ...enterprisePricing,
      plans: {
        byok: { ...enterprisePricing.plans.enterprise, name: 'Your own keys', price_monthly: '$10', price_yearly: '$96', features: [] },
        hobby: { ...enterprisePricing.plans.enterprise, name: 'Hobby', price_monthly: '$20', price_yearly: '$192', features: [] },
      },
    })

    render(<BillingPage />)

    expect(await screen.findByText(message)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Choose Hobby' })).not.toBeInTheDocument()
    expect(screen.getByText('Contact support to downgrade')).toBeInTheDocument()
  })
})
