'use client'

import { useAuth } from '@/hooks/useAuth'
import { useInstance } from '@/hooks/useInstance'
import { useSubscription } from '@/hooks/useSubscription'
import { InstanceCard } from '@/components/dashboard/InstanceCard'
import { SharedWorkspacesCard } from '@/components/dashboard/SharedWorkspacesCard'
import { QuickActions } from '@/components/dashboard/QuickActions'
import { DashboardLoader } from '@/components/dashboard/DashboardLoader'
import { Card } from '@/components/ui/Card'
import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import Link from 'next/link'
import { listMyMemberships, setSsoCookie, setupAccount, type SharedWorkspace } from '@/lib/api'
import { planState } from '@/lib/plan-state'
import { logger } from '@/lib/logger'

export default function DashboardPage() {
  const { user, loading: authLoading } = useAuth()
  const { instance, loading: instanceLoading } = useInstance()
  const { subscription, loading: subscriptionLoading } = useSubscription()
  const userId = user?.id
  const [membershipResult, setMembershipResult] = useState<{ userId: string; workspaces: SharedWorkspace[] } | null>(null)
  const workspaces = membershipResult && membershipResult.userId === userId ? membershipResult.workspaces : undefined
  const noOwnedPlan = !instance && planState(subscription) === 'none'
  const sharedOnly = noOwnedPlan && !!workspaces?.length
  const [isSettingUp, setIsSettingUp] = useState(false)
  const [setupAttempted, setSetupAttempted] = useState(false)
  const router = useRouter()

  useEffect(() => {
    // Ensure API-host SSO cookie for Matrix OIDC (no-op if not logged in)
    setSsoCookie().catch((e) => logger.warn('Failed to set SSO cookie', e))
    // Refresh cookie periodically for longer hosted Matrix login sessions
    const id = setInterval(() => { setSsoCookie().catch((e) => logger.warn('Failed to refresh SSO cookie', e)) }, 15 * 60 * 1000)

    return () => clearInterval(id)
  }, [])

  useEffect(() => {
    if (authLoading || !userId) return
    let current = true
    listMyMemberships(userId)
      .then(({ memberships }) => {
        if (current) setMembershipResult({ userId, workspaces: memberships })
      })
      .catch(error => {
        if (!current) return
        logger.warn('Failed to load shared workspaces', error)
        setMembershipResult({ userId, workspaces: [] })
      })
    return () => { current = false }
  }, [authLoading, userId])

  useEffect(() => {
    // Set up the account (with no plan yet) if the user has no subscription row
    const ensureAccount = async () => {
      // Wait for membership lookup; invitees don't need a subscription of their own.
      if (
        !user ||
        instance ||
        subscription ||
        workspaces?.length !== 0 ||
        isSettingUp ||
        setupAttempted
      ) {
        return
      }

      // Wait a bit for data to load before setting up
      if (authLoading || subscriptionLoading) {
        return
      }

      logger.log('Setting up account...')
      setSetupAttempted(true)
      setIsSettingUp(true)
      try {
        const result = await setupAccount()
        logger.log('Account setup result:', result)
        // Trigger a refresh; hooks poll and will pick up the new subscription
        router.refresh()
        // Force reload after a short delay to ensure data is updated
        setTimeout(() => window.location.reload(), 2000)
      } catch (error) {
        logger.error('Error setting up account:', error)
      } finally {
        setIsSettingUp(false)
      }
    }

    ensureAccount()
  }, [authLoading, user, instance, subscriptionLoading, subscription, isSettingUp, setupAttempted, router, workspaces])

  // Only show loading if we're still loading auth AND have no cached data
  // This prevents the flash of loading screen when navigating between pages
  if (authLoading && !instance && !subscription) {
    return <DashboardLoader />
  }

  // Also show loading if auth is done but we have no user and are still loading data
  if (!authLoading && !user && (instanceLoading || subscriptionLoading)) {
    return <DashboardLoader />
  }

  // Avoid briefly showing the offline paywall while identifying invite-only accounts.
  if (userId && noOwnedPlan && (instanceLoading || subscriptionLoading || !workspaces)) {
    return <DashboardLoader />
  }

  // Show setup message only when actively setting up AND no instance exists yet
  if (isSettingUp && !subscription && !instance) {
    return <DashboardLoader message="Setting up your MindRoom account..." />
  }

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Welcome Header */}
      <Card>
        <h1 className="text-3xl font-bold bg-gradient-to-r from-gray-900 to-gray-600 dark:from-white dark:to-gray-300 bg-clip-text text-transparent">{sharedOnly ? 'Welcome! You have access to shared MindRoom workspaces.' : 'Welcome back!'}</h1>
        {!sharedOnly && (
          <p className="text-gray-600 dark:text-gray-400 mt-2 text-lg">
            Your MindRoom is {instance?.status === 'running' ? '✅ up and running' : instance?.status === 'provisioning' ? '🔄 starting up' : '⏸️ currently offline'}
          </p>
        )}
      </Card>

      {!sharedOnly && (
        <div className="grid lg:grid-cols-2 gap-6">
          <InstanceCard instance={instance} subscription={subscription} subscriptionLoading={subscriptionLoading} />
          <QuickActions subscription={subscription} subscriptionLoading={subscriptionLoading} />
        </div>
      )}
      {!!workspaces?.length && <SharedWorkspacesCard workspaces={workspaces} />}
      {sharedOnly && (
        <Link href="/dashboard/billing/upgrade" className="inline-block text-sm text-gray-600 underline underline-offset-2 hover:text-gray-900 dark:text-gray-400 dark:hover:text-gray-200">
          Want your own hosted MindRoom? Choose a plan
        </Link>
      )}
    </div>
  )
}
