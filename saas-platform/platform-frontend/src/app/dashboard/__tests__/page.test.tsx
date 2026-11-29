import { act, render, screen, waitFor } from '@testing-library/react'
import '@testing-library/jest-dom'
import DashboardPage from '../page'
import { listMyMemberships, setupAccount, type MembershipsResponse } from '@/lib/api'
import { logger } from '@/lib/logger'
import { useAuth } from '@/hooks/useAuth'
import { useInstance } from '@/hooks/useInstance'
import { useSubscription } from '@/hooks/useSubscription'

jest.mock('@/hooks/useAuth', () => ({ useAuth: jest.fn() }))
jest.mock('@/hooks/useInstance', () => ({ useInstance: jest.fn() }))
jest.mock('@/hooks/useSubscription', () => ({ useSubscription: jest.fn() }))
jest.mock('@/lib/api', () => ({
  setSsoCookie: jest.fn().mockResolvedValue(undefined),
  setupAccount: jest.fn().mockResolvedValue({ message: 'Account created' }),
  provisionInstance: jest.fn(),
  listMyMemberships: jest.fn(),
}))
jest.mock('@/lib/logger', () => ({ logger: { log: jest.fn(), warn: jest.fn(), error: jest.fn() } }))

const family: MembershipsResponse = {
  memberships: [{
    instance_id: 42, name: 'Family workspace', status: 'running', matrix_server_url: 'https://42.matrix.example.com',
    matrix_localpart: 'sam', matrix_user_id: '@sam:42.example.com', role: 'member', membership_status: 'invited',
  }],
}
const listMemberships = jest.mocked(listMyMemberships)

describe('DashboardPage', () => {
  beforeEach(() => {
    jest.useFakeTimers()
    jest.clearAllMocks()
    listMemberships.mockResolvedValue({ memberships: [] })
    ;(useAuth as jest.Mock).mockReturnValue({ user: { id: 'user-1' }, loading: false })
    ;(useInstance as jest.Mock).mockReturnValue({ instance: null, loading: false })
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: null, loading: false })
  })

  afterEach(() => {
    jest.clearAllTimers()
    jest.useRealTimers()
  })

  it('sets up the account once when a signed-in user has no subscription row', async () => {
    render(<DashboardPage />)

    await waitFor(() => {
      expect(setupAccount).toHaveBeenCalledTimes(1)
    })
  })

  it('makes shared workspaces primary for a signed-in invitee with no plan or instance', async () => {
    listMemberships.mockResolvedValue(family)
    render(<DashboardPage />)

    expect(await screen.findByText('Welcome! You have access to shared MindRoom workspaces.')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Shared Workspaces' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Want your own hosted MindRoom? Choose a plan' }))
      .toHaveAttribute('href', '/dashboard/billing/upgrade')
    expect(screen.queryByText(/currently offline/)).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Quick Actions' })).not.toBeInTheDocument()
    expect(setupAccount).not.toHaveBeenCalled()
  })

  it('shows both an owned instance and a shared workspace', async () => {
    listMemberships.mockResolvedValue(family)
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: { tier: 'hobby', can_run_instances: true }, loading: false })
    ;(useInstance as jest.Mock).mockReturnValue({ instance: { instance_id: 99, status: 'running', tier: 'hobby', frontend_url: 'https://99.example.com' }, loading: false })

    render(<DashboardPage />)

    expect(await screen.findByRole('heading', { name: 'Shared Workspaces' })).toBeInTheDocument()
    expect(screen.getByText(/Your MindRoom is.*up and running/)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Open MindRoom' })).toHaveAttribute('href', 'https://99.example.com')
  })

  it('renders the owned instance while memberships are still loading', () => {
    listMemberships.mockReturnValue(new Promise(() => {}))
    ;(useInstance as jest.Mock).mockReturnValue({ instance: { instance_id: 99, status: 'running', tier: 'hobby', frontend_url: 'https://99.example.com' }, loading: false })

    render(<DashboardPage />)

    expect(screen.getByText(/Your MindRoom is.*up and running/)).toBeInTheDocument()
    expect(listMemberships).toHaveBeenCalledWith('user-1')
    expect(screen.queryByRole('heading', { name: 'Shared Workspaces' })).not.toBeInTheDocument()
  })

  it('keeps the dashboard working when the memberships request fails', async () => {
    const failure = new Error('Memberships unavailable')
    listMemberships.mockRejectedValue(failure)
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: { tier: 'free', can_run_instances: false }, loading: false })
    render(<DashboardPage />)

    expect(await screen.findByRole('heading', { name: 'Quick Actions' })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Shared Workspaces' })).not.toBeInTheDocument()
    expect(logger.warn).toHaveBeenCalledWith('Failed to load shared workspaces', failure)
  })

  it('ignores a late result for the previously signed-in account', async () => {
    let finishPrevious!: (result: MembershipsResponse) => void
    listMemberships.mockReturnValueOnce(new Promise(resolve => { finishPrevious = resolve }))
    ;(useSubscription as jest.Mock).mockReturnValue({ subscription: { tier: 'free' }, loading: false })
    const page = render(<DashboardPage />)
    expect(listMemberships).toHaveBeenCalledWith('user-1')

    ;(useAuth as jest.Mock).mockReturnValue({ user: { id: 'user-2' }, loading: false })
    page.rerender(<DashboardPage />)
    expect(await screen.findByRole('heading', { name: 'Quick Actions' })).toBeInTheDocument()
    await act(async () => { finishPrevious(family) })
    expect(screen.queryByText('Family workspace')).not.toBeInTheDocument()
  })
})
