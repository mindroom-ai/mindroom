import { fireEvent, render, screen } from '@testing-library/react'
import '@testing-library/jest-dom'
import UpgradePage from '../page'
import { createCheckoutSession, getPricingConfig, listInstances } from '@/lib/api'
import { useSubscription } from '@/hooks/useSubscription'

jest.mock('@/hooks/useSubscription', () => ({ useSubscription: jest.fn() }))
jest.mock('@/lib/api', () => ({ getPricingConfig: jest.fn(), listInstances: jest.fn(), createCheckoutSession: jest.fn() }))
jest.mock('@/lib/logger', () => ({ logger: { error: jest.fn() } }))

const plan = (name: string, recommended: boolean) => ({
  name,
  price_monthly: '$20',
  price_yearly: '$192',
  description: name,
  features: [],
  recommended,
  included_ai_budget_usd: 0,
  requires_customer_provider_keys: false,
  resource_profile: 'small',
})

const pricing = {
  product: { name: 'MindRoom', description: 'Hosted MindRoom', metadata: { platform: 'saas' } },
  plans: { byok: plan('Your own keys', false), hobby: plan('Hobby', true), pro: plan('Pro', false) },
  trial: { enabled: true, days: 3, applicable_plans: ['hobby', 'pro'] },
  discounts: { annual_percentage: 20 },
}

const lapsedHobby = () => ({ account_id: 'owner', tier: 'hobby', status: 'cancelled', can_run_instances: false, stripe_subscription_ended: true })

describe('UpgradePage', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    ;(listInstances as jest.Mock).mockResolvedValue({ instances: [{ status: 'stopped', lifecycle_stopped_at: '2026-12-01' }] })
    window.history.pushState({}, '', '/dashboard/billing/upgrade')
    ;(getPricingConfig as jest.Mock).mockResolvedValue(pricing)
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: lapsedHobby(), loading: false })
  })

  it('keeps the plan a lapsed customer chose when the subscription refreshes', async () => {
    const { rerender } = render(<UpgradePage />)

    expect(await screen.findByText(/Selected:/)).toHaveTextContent('Selected: Hobby')
    fireEvent.click(screen.getByRole('heading', { name: 'Pro' }))
    expect(screen.getByText(/Selected:/)).toHaveTextContent('Selected: Pro')

    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: lapsedHobby(), loading: false })
    rerender(<UpgradePage />)

    expect(screen.getByText(/Selected:/)).toHaveTextContent('Selected: Pro')
  })

  it("preselects a lapsed customer's own plan rather than the recommended one", async () => {
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: { account_id: 'owner', tier: 'byok', status: 'cancelled', can_run_instances: false, stripe_subscription_ended: true }, loading: false })

    render(<UpgradePage />)

    expect(await screen.findByText(/Selected:/)).toHaveTextContent('Selected: Your own keys')
  })

  it('preselects the plan named in the link', async () => {
    window.history.pushState({}, '', '/dashboard/billing/upgrade?plan=pro')

    render(<UpgradePage />)

    expect(await screen.findByText(/Selected:/)).toHaveTextContent('Selected: Pro')
  })

  it('preselects an upgrade named in the link for a running plan', async () => {
    window.history.pushState({}, '', '/dashboard/billing/upgrade?plan=pro')
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: { tier: 'hobby', status: 'active', can_run_instances: true, stripe_subscription_ended: false }, loading: false })

    render(<UpgradePage />)

    expect(await screen.findByText(/Selected:/)).toHaveTextContent('Selected: Pro')
  })

  it('offers a new plan from pricing config in the configured upgrade order', async () => {
    const { byok, hobby, pro } = pricing.plans
    ;(getPricingConfig as jest.Mock).mockResolvedValue({
      ...pricing,
      plans: { byok, hobby, family: { ...plan('Family', false), price_monthly: '$40', max_members: 8, features: ['Up to 8 members'] }, pro },
    })
    window.history.pushState({}, '', '/dashboard/billing/upgrade?plan=family')
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: { tier: 'hobby', status: 'active', can_run_instances: true, stripe_subscription_ended: false }, loading: false })

    render(<UpgradePage />)

    expect(await screen.findByText(/Selected:/)).toHaveTextContent('Selected: Family')
    expect(screen.getAllByRole('heading', { level: 3 }).map(heading => heading.textContent)).toEqual(['Your own keys', 'Hobby', 'Family', 'Pro'])
    expect(screen.getByText('Up to 8 members')).toBeInTheDocument()
  })

  it('keeps a plan with a billing problem current instead of offering it again', async () => {
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: { tier: 'hobby', status: 'unpaid', can_run_instances: false, stripe_subscription_ended: false }, loading: false })

    render(<UpgradePage />)

    expect(await screen.findByRole('heading', { name: 'Upgrade Your Plan' })).toBeInTheDocument()
    expect(screen.getByText('Currently on hobby plan. Upgrading starts the new plan today and credits the unused time of your current one.')).toBeInTheDocument()
    expect(screen.queryByText(/Selected:/)).not.toBeInTheDocument()
  })

  it('does not promise a trial to a returning customer', async () => {
    render(<UpgradePage />)

    await screen.findByText(/Selected:/)
    expect(screen.queryByText(/free trial/)).not.toBeInTheDocument()
  })

  it('does not mistake a failed subscription load for a pause', async () => {
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: null, loading: false })
    const { rerender } = render(<UpgradePage />)

    expect(await screen.findByText(/could not load your subscription/i)).toBeInTheDocument()
    expect(screen.queryByText(/subscriptions are paused/i)).not.toBeInTheDocument()

    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: lapsedHobby(), loading: false })
    rerender(<UpgradePage />)
    expect(await screen.findByText(/Selected:/)).toHaveTextContent('Hobby')
  })

  it('hides checkout for an ended plan after teardown', async () => {
    ;(listInstances as jest.Mock).mockResolvedValue({ instances: [{ status: 'deprovisioned' }] })
    render(<UpgradePage />)

    expect(await screen.findByRole('link', { name: 'Self-host MindRoom' })).toHaveAttribute('href', '/#self-host')
    expect(screen.queryByRole('button', { name: /Checkout/ })).not.toBeInTheDocument()
  })

  it('keeps recovery when a retained workspace follows a removed one', async () => {
    ;(listInstances as jest.Mock).mockResolvedValue({ instances: [{ status: 'deprovisioned' }, { status: 'stopped' }] })
    render(<UpgradePage />)

    await screen.findByText(/Selected:/)
    expect(screen.getByText(/if your workspace is still retained/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Continue to Checkout' })).toBeEnabled()
  })

  it('shows self-hosting and support when checkout reports a pause', async () => {
    ;(createCheckoutSession as jest.Mock).mockResolvedValue({ paused: true })
    render(<UpgradePage />)

    await screen.findByText(/Selected:/)
    fireEvent.click(screen.getByRole('button', { name: 'Continue to Checkout' }))

    expect(await screen.findByRole('status')).toHaveTextContent(/new hosted subscriptions are paused/i)
    expect(screen.getByRole('link', { name: 'Self-host MindRoom' })).toHaveAttribute('href', '/#self-host')
    expect(screen.getByRole('link', { name: 'contact support' })).toHaveAttribute('href', 'mailto:support@mindroom.chat')
    expect(screen.queryByRole('button', { name: /Checkout/ })).not.toBeInTheDocument()
  })

  it('does not offer checkout to a free account following a plan link', async () => {
    window.history.pushState({}, '', '/dashboard/billing/upgrade?plan=pro')
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: { tier: 'free' }, loading: false })

    render(<UpgradePage />)

    expect(await screen.findByText(/new hosted subscriptions are paused/i)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Self-host MindRoom' })).toHaveAttribute('href', '/#self-host')
    expect(listInstances).not.toHaveBeenCalled()
    expect(screen.queryByRole('heading', { name: 'Pro' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Checkout/ })).not.toBeInTheDocument()
  })
})
