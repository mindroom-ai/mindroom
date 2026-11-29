import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { InstanceCard } from '../InstanceCard'
import { provisionInstance } from '@/lib/api'
import type { Instance } from '@/hooks/useInstance'

// Mock the API module
jest.mock('@/lib/api', () => ({
  provisionInstance: jest.fn()
}))

// Mock window functions
const mockAlert = jest.fn()
const mockClipboardWriteText = jest.fn()

// window.location is already mocked in jest.setup.js
const mockReload = window.location.reload as jest.Mock

window.alert = mockAlert

Object.defineProperty(navigator, 'clipboard', {
  value: { writeText: mockClipboardWriteText },
  writable: true,
  configurable: true
})

describe('InstanceCard', () => {
  const freeSubscription = {
    id: 'sub-free',
    account_id: 'acc-123',
    tier: 'free' as const,
    max_members: 1,
    status: 'active' as const,
    stripe_subscription_id: null,
    stripe_customer_id: null,
    current_period_start: null,
    current_period_end: null,
    trial_ends_at: null,
    cancelled_at: null,
    can_run_instances: false,
    stripe_subscription_ended: true,
    trial_days_remaining: null,
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  }
  const trialSubscription = {
    ...freeSubscription,
    id: 'sub-trial',
    tier: 'byok' as const,
    status: 'trialing' as const,
    trial_ends_at: new Date(Date.now() + 2 * 24 * 60 * 60 * 1000).toISOString(),
    stripe_subscription_id: 'sub_stripe_trial',
    can_run_instances: true,
    stripe_subscription_ended: false,
    trial_days_remaining: 2,
  }
  const activeSubscription = {
    ...freeSubscription,
    id: 'sub-active',
    tier: 'hobby' as const,
    max_members: 5,
    can_run_instances: true,
  }

  beforeEach(() => {
    jest.clearAllMocks()
    mockClipboardWriteText.mockResolvedValue(undefined)
    if (window.location.reload && typeof window.location.reload === 'function') {
      (window.location.reload as jest.Mock).mockClear?.()
    }
  })

  describe('No Instance State', () => {
    it('should show provision prompt when no instance exists', () => {
      render(<InstanceCard instance={null} subscription={activeSubscription} />)

      expect(screen.getByText(/No instance provisioned yet/)).toBeInTheDocument()
      expect(screen.getByText(/Click below to create your MindRoom instance/)).toBeInTheDocument()
      expect(screen.getByRole('button', { name: /Provision Instance/i })).toBeInTheDocument()
    })

    it('should handle successful provisioning', async () => {
      const consoleLogSpy = jest.spyOn(console, 'log').mockImplementation()
      const mockProvisionResult = { instance_id: 1, status: 'provisioning' }
      ;(provisionInstance as jest.Mock).mockResolvedValueOnce(mockProvisionResult)

      render(<InstanceCard instance={null} subscription={activeSubscription} />)
      const button = screen.getByRole('button', { name: /Provision Instance/i })

      await userEvent.click(button)

      // Just verify the API was called - loading state testing is brittle
      await waitFor(() => {
        expect(provisionInstance).toHaveBeenCalled()
      })

      consoleLogSpy.mockRestore()
    })

    it('should handle provisioning errors', async () => {
      const consoleSpy = jest.spyOn(console, 'error').mockImplementation()
      const error = new Error('No subscription found')
      ;(provisionInstance as jest.Mock).mockRejectedValueOnce(error)

      render(<InstanceCard instance={null} subscription={activeSubscription} />)
      const button = screen.getByRole('button', { name: /Provision Instance/i })

      await userEvent.click(button)

      await waitFor(() => {
        expect(mockAlert).toHaveBeenCalledWith(
          'Please wait for your account setup to complete, then try again.'
        )
      })

      consoleSpy.mockRestore()
    })

    it('should handle generic provisioning errors', async () => {
      const consoleSpy = jest.spyOn(console, 'error').mockImplementation()
      const error = new Error('Server error')
      ;(provisionInstance as jest.Mock).mockRejectedValueOnce(error)

      render(<InstanceCard instance={null} subscription={activeSubscription} />)
      const button = screen.getByRole('button', { name: /Provision Instance/i })

      await userEvent.click(button)

      await waitFor(() => {
        expect(mockAlert).toHaveBeenCalledWith('Failed to provision instance: Server error')
      })

      consoleSpy.mockRestore()
    })

    it('should ignore aborted requests', async () => {
      const abortError = new Error('aborted')
      abortError.name = 'AbortError'
      ;(provisionInstance as jest.Mock).mockRejectedValueOnce(abortError)

      render(<InstanceCard instance={null} subscription={activeSubscription} />)
      const button = screen.getByRole('button', { name: /Provision Instance/i })

      await userEvent.click(button)

      await waitFor(() => {
        expect(provisionInstance).toHaveBeenCalled()
      })

      // Should not show alert for aborted requests
      expect(mockAlert).not.toHaveBeenCalled()
    })

    it('should send free users to choosing a plan instead of provisioning infrastructure', async () => {
      render(<InstanceCard instance={null} subscription={freeSubscription} />)

      expect(screen.queryByRole('button', { name: /Provision Instance/i })).not.toBeInTheDocument()
      expect(screen.getByRole('link', { name: 'Choose a plan' })).toHaveAttribute(
        'href',
        '/dashboard/billing/upgrade'
      )
    })

    it('should wait for the subscription before offering a plan', () => {
      render(<InstanceCard instance={null} subscription={null} subscriptionLoading />)

      expect(screen.getByLabelText('Loading subscription')).toBeInTheDocument()
      expect(screen.queryByRole('link', { name: 'Choose a plan' })).not.toBeInTheDocument()
    })

    it('should send a lapsed plan holder to billing instead of choosing a plan', () => {
      render(
        <InstanceCard
          instance={null}
          subscription={{
            ...trialSubscription,
            tier: 'hobby',
            max_members: 5,
            status: 'cancelled',
            can_run_instances: false,
            stripe_subscription_ended: true,
            trial_days_remaining: null,
          }}
        />
      )

      expect(screen.getByRole('link', { name: 'Open billing' })).toHaveAttribute('href', '/dashboard/billing')
      expect(screen.queryByRole('link', { name: 'Choose a plan' })).not.toBeInTheDocument()
    })

    it('should show trial time remaining for trial users who can provision', () => {
      render(<InstanceCard instance={null} subscription={trialSubscription} />)

      expect(screen.getByText(/Trial: 2 days remaining/i)).toBeInTheDocument()
      expect(screen.getByRole('button', { name: /Provision Instance/i })).toBeInTheDocument()
    })

    it('should show expired trial copy when the API marks infrastructure unavailable', () => {
      render(
        <InstanceCard
          instance={null}
          subscription={{
            ...trialSubscription,
            status: 'paused',
            can_run_instances: false,
            trial_days_remaining: 0,
          }}
        />
      )

      expect(screen.getByText(/Trial expired/i)).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: /Provision Instance/i })).not.toBeInTheDocument()
    })
  })

  describe('Instance Display', () => {
    const mockInstance: Instance = {
      id: 'inst-1',
      instance_id: 1,
      subscription_id: 'sub-123',
      status: 'running',
      frontend_url: 'https://customer.mindroom.chat',
      backend_url: 'https://customer.api.mindroom.chat',
      matrix_server_url: 'https://customer.matrix.mindroom.chat',
      tier: 'pro',
      created_at: new Date().toISOString(),
      updated_at: new Date(Date.now() - 3600000).toISOString() // 1 hour ago
    }

    it('should display instance information correctly', () => {
      render(<InstanceCard instance={mockInstance} />)

      expect(screen.getByText('MindRoom Instance')).toBeInTheDocument()
      expect(screen.getByText('Running')).toBeInTheDocument()
      expect(screen.getAllByText('customer.mindroom.chat').length).toBeGreaterThan(0)
      expect(screen.getByText('customer.api.mindroom.chat')).toBeInTheDocument()
      expect(screen.getByText('Chat Interface')).toBeInTheDocument()
      expect(screen.getByRole('link', { name: /^Open chat$/i })).toBeInTheDocument()
      expect(screen.getByText('pro')).toBeInTheDocument()
      expect(screen.getByText('#1')).toBeInTheDocument()
    })

    it('should link chat access through MindRoom Chat with the homeserver prefilled', () => {
      render(<InstanceCard instance={mockInstance} />)

      const chatLink = screen.getByRole('link', { name: /Open Chat Interface/i })
      expect(chatLink).toHaveAttribute(
        'href',
        'https://chat.mindroom.chat/login/https%3A%2F%2Fcustomer.matrix.mindroom.chat/'
      )
    })

    it('should show correct status indicators', () => {
      const statuses: Array<[Instance['status'], string]> = [
        ['running', 'Running'],
        ['provisioning', 'Provisioning...'],
        ['stopped', 'Stopped'],
        ['error', 'Error'],
        ['failed', 'Error']
      ]

      statuses.forEach(([status, expectedText]) => {
        const { rerender } = render(
          <InstanceCard instance={{ ...mockInstance, status }} />
        )
        expect(screen.getByText(expectedText)).toBeInTheDocument()
        rerender(<InstanceCard instance={null} subscription={activeSubscription} />)
      })
    })

    it('should display provisioning hint and last sync info when available', () => {
      const syncedAt = new Date().toISOString()
      render(
        <InstanceCard
          instance={{
            ...mockInstance,
            status: 'provisioning',
            status_hint: 'Waiting for pods',
            kubernetes_synced_at: syncedAt,
          }}
        />
      )

      expect(screen.getByText('Provisioning...')).toBeInTheDocument()
      expect(screen.getByText('Waiting for pods')).toBeInTheDocument()
      expect(screen.getByText(/Last checked/)).toBeInTheDocument()
    })

    it('should format relative time correctly', () => {
      const testCases = [
        { offset: 30000, expected: 'just now' }, // 30 seconds
        { offset: 300000, expected: '5m ago' }, // 5 minutes
        { offset: 7200000, expected: '2h ago' }, // 2 hours
        { offset: 172800000, expected: '2d ago' } // 2 days
      ]

      testCases.forEach(({ offset, expected }) => {
        const updatedAt = new Date(Date.now() - offset).toISOString()
        const { rerender } = render(
          <InstanceCard instance={{ ...mockInstance, updated_at: updatedAt }} />
        )
        expect(screen.getByText(new RegExp(expected))).toBeInTheDocument()
        rerender(<InstanceCard instance={null} subscription={activeSubscription} />)
      })
    })

    it('should handle URL parsing errors gracefully', () => {
      const instanceWithBadUrl = {
        ...mockInstance,
        frontend_url: 'not-a-valid-url'
      }

      render(<InstanceCard instance={instanceWithBadUrl} />)

      // Should still render without crashing
      expect(screen.getByText('MindRoom Instance')).toBeInTheDocument()
      expect(screen.getByText('Open')).toBeInTheDocument()
    })

    it('should show Open MindRoom button for running instances', () => {
      render(<InstanceCard instance={mockInstance} />)

      const openButton = screen.getByRole('link', { name: /Open MindRoom/i })
      expect(openButton).toBeInTheDocument()
      expect(openButton).toHaveAttribute('href', mockInstance.frontend_url)
      expect(openButton).toHaveAttribute('target', '_blank')
      expect(openButton).toHaveClass('w-full')
    })

    it('should show Open Chat Interface button for running instances', () => {
      render(<InstanceCard instance={mockInstance} />)

      const openButton = screen.getByRole('link', { name: /Open Chat Interface/i })
      expect(openButton).toBeInTheDocument()
      expect(openButton).toHaveAttribute(
        'href',
        'https://chat.mindroom.chat/login/https%3A%2F%2Fcustomer.matrix.mindroom.chat/'
      )
      expect(openButton).toHaveAttribute('target', '_blank')
      expect(openButton).toHaveClass('w-full')
    })

    it('should keep the MindRoom action full-width when chat is unavailable', () => {
      render(<InstanceCard instance={{ ...mockInstance, matrix_server_url: null }} />)

      const openButton = screen.getByRole('link', { name: /Open MindRoom/i })
      expect(openButton).toHaveClass('w-full')
      expect(openButton.parentElement).not.toHaveClass('sm:grid-cols-2')
      expect(screen.queryByRole('link', { name: /Open Chat Interface/i })).not.toBeInTheDocument()
    })

    it('should not show Open MindRoom button for non-running instances', () => {
      const stoppedInstance = { ...mockInstance, status: 'stopped' as Instance['status'] }
      render(<InstanceCard instance={stoppedInstance} />)

      expect(screen.queryByRole('link', { name: /Open MindRoom/i })).not.toBeInTheDocument()
      expect(screen.queryByRole('link', { name: /Open Chat Interface/i })).not.toBeInTheDocument()
    })

    it('should warn when an inactive subscription paused the instance and data will be deleted', () => {
      const teardownAfter = '2026-10-27T03:00:00+00:00'
      render(
        <InstanceCard
          instance={{
            ...mockInstance,
            status: 'stopped',
            lifecycle_stopped_at: '2026-09-27T03:00:00+00:00',
            teardown_after: teardownAfter,
          }}
        />
      )

      const banner = screen.getByRole('alert')
      expect(banner).toHaveTextContent('Your instance is paused because your subscription is no longer active.')
      expect(banner).toHaveTextContent(
        `Its data will be deleted on ${new Date(teardownAfter).toLocaleDateString(undefined, { year: 'numeric', month: 'long', day: 'numeric' })} unless you resubscribe.`
      )
      expect(screen.getByRole('link', { name: 'Go to billing' })).toHaveAttribute('href', '/dashboard/billing')
    })

    it('should not show the paused banner for a manually stopped instance', () => {
      render(<InstanceCard instance={{ ...mockInstance, status: 'stopped' }} />)

      expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    })
  })

  describe('Copy to Clipboard', () => {
    const mockInstance: Instance = {
      id: 'inst-1',
      instance_id: 1,
      subscription_id: 'sub-123',
      status: 'running',
      frontend_url: 'https://customer.mindroom.chat',
      backend_url: 'https://customer.api.mindroom.chat',
      matrix_server_url: 'https://customer.matrix.mindroom.chat',
      tier: 'pro',
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString()
    }

    it('should copy domain to clipboard', async () => {
      render(<InstanceCard instance={mockInstance} />)

      const copyButtons = screen.getAllByTitle('Copy domain')
      await userEvent.click(copyButtons[0])

      expect(mockClipboardWriteText).toHaveBeenCalledWith('customer.mindroom.chat')
    })

    it('should copy frontend URL to clipboard', async () => {
      render(<InstanceCard instance={mockInstance} />)

      const copyButton = screen.getByTitle('Copy URL')
      await userEvent.click(copyButton)

      expect(mockClipboardWriteText).toHaveBeenCalledWith('https://customer.mindroom.chat')
    })

    it('should copy API URL to clipboard', async () => {
      render(<InstanceCard instance={mockInstance} />)

      const copyButton = screen.getByTitle('Copy API URL')
      await userEvent.click(copyButton)

      expect(mockClipboardWriteText).toHaveBeenCalledWith('https://customer.api.mindroom.chat')
    })

    it('should copy chat server URL to clipboard', async () => {
      render(<InstanceCard instance={mockInstance} />)

      const copyButton = screen.getByTitle('Copy chat server URL')
      await userEvent.click(copyButton)

      expect(mockClipboardWriteText).toHaveBeenCalledWith('https://customer.matrix.mindroom.chat')
    })

    it('should handle clipboard API errors gracefully', async () => {
      mockClipboardWriteText.mockRejectedValueOnce(new Error('Clipboard access denied'))

      render(<InstanceCard instance={mockInstance} />)

      const copyButton = screen.getByTitle('Copy domain')
      await userEvent.click(copyButton)

      // Should not throw or show error
      expect(mockAlert).not.toHaveBeenCalled()
    })
  })

  describe('Edge Cases', () => {
    it('should handle missing optional fields', () => {
      const minimalInstance: Instance = {
        id: 'inst-1',
        instance_id: 1,
        subscription_id: 'sub-123',
        status: 'running',
        frontend_url: null,
        backend_url: null,
        matrix_server_url: null,
        tier: null,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString()
      }

      render(<InstanceCard instance={minimalInstance} />)

      expect(screen.getByText('MindRoom Instance')).toBeInTheDocument()
      expect(screen.getByText('No plan')).toBeInTheDocument() // Default tier
      expect(screen.queryByText('Domain')).not.toBeInTheDocument()
      expect(screen.queryByText('Frontend')).not.toBeInTheDocument()
      expect(screen.queryByText('API')).not.toBeInTheDocument()
      expect(screen.queryByText('Chat Interface')).not.toBeInTheDocument()
    })

    it('should handle unknown status gracefully', () => {
      const unknownStatusInstance = {
        ...mockInstance,
        status: 'unknown-status' as any
      }

      render(<InstanceCard instance={unknownStatusInstance} />)

      expect(screen.getByText('unknown-status')).toBeInTheDocument()
    })

    it('should disable provision button while provisioning', async () => {
      ;(provisionInstance as jest.Mock).mockImplementation(
        () => new Promise(resolve => setTimeout(resolve, 1000))
      )

      render(<InstanceCard instance={null} subscription={activeSubscription} />)
      const button = screen.getByRole('button', { name: /Provision Instance/i })

      await userEvent.click(button)

      expect(button).toBeDisabled()
      expect(screen.getByText('Provisioning...')).toBeInTheDocument()
    })
  })

  const mockInstance: Instance = {
    id: 'inst-1',
    instance_id: 1,
    subscription_id: 'sub-123',
    status: 'running',
    frontend_url: 'https://customer.mindroom.chat',
    backend_url: 'https://customer.api.mindroom.chat',
    matrix_server_url: 'https://customer.matrix.mindroom.chat',
    tier: 'pro',
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString()
  }
})
