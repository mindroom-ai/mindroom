'use client'

import { useEffect, useMemo, useState } from 'react'
import { useRouter } from 'next/navigation'
import { useAuth } from '@/hooks/useAuth'
import { useSubscription } from '@/hooks/useSubscription'
import { planAction, planState } from '@/lib/plan-state'
import { Loader2, RefreshCw, CheckCircle, AlertCircle, Clock, Play, Pause, ExternalLink, Server, MessageCircle, Globe } from 'lucide-react'
import { provisionInstance, startInstance, stopInstance, restartInstance as apiRestartInstance, type Instance } from '@/lib/api'
import { getCachedInstance, loadInstance } from '@/lib/instance-resource'
import { buildChatLoginUrl } from '@/lib/chat'
import { getRuntimeConfig } from '@/lib/runtime-config'
import { logger } from '@/lib/logger'
import { MembersCard } from '@/components/dashboard/MembersCard'
import { Card, CardHeader, CardSection } from '@/components/ui/Card'

type InstanceStatus = Instance['status']

export default function InstancePage() {
  const { user, loading: authLoading } = useAuth()
  const userId = user?.id ?? null
  return <InstanceDetails key={userId ?? ''} userId={userId} authLoading={authLoading} />
}

function InstanceDetails({ userId, authLoading }: { userId: string | null; authLoading: boolean }) {
  const router = useRouter()
  const { subscription, loading: subscriptionLoading } = useSubscription()
  const state = planState(subscription)
  // What the account must do before its plan can run the instance, or null while it can
  const nextStep = state === 'active' ? null : planAction(state)
  const cachedInstance = getCachedInstance(userId)
  const [instance, setInstance] = useState<Instance | null>(cachedInstance)
  const [loading, setLoading] = useState(!cachedInstance)
  const [refreshing, setRefreshing] = useState(false)
  const [actionLoading, setActionLoading] = useState<string | null>(null)
  const { platformDomain } = useMemo(() => getRuntimeConfig(), [])


  useEffect(() => {
    if (authLoading || !userId) return
    // Only fetch if no cached data, otherwise fetch silently in background
    if (!cachedInstance) {
      fetchInstance()
    } else {
      // Fetch silently in background to get fresh data
      fetchInstance(true)
    }
  }, [userId, authLoading])

  useEffect(() => {
    if (authLoading || !userId) return
    // Poll for updates while provisioning or restarting
    if (instance?.status === 'provisioning' || instance?.status === 'restarting') {
      const interval = setInterval(() => {
        fetchInstance(true)
      }, 5000) // Poll every 5 seconds

      return () => clearInterval(interval)
    }
  }, [instance?.status, userId, authLoading])

  const fetchInstance = async (silent = false) => {
    if (authLoading || !userId) return
    if (!silent) setLoading(true)

    try {
      setInstance(await loadInstance(userId))
    } catch (error) {
      logger.error('Error fetching instance:', error)
    } finally {
      setLoading(false)
    }
  }

  const handleRefresh = async () => {
    setRefreshing(true)
    await fetchInstance()
    setRefreshing(false)
  }

  const handleAction = async (action: 'start' | 'stop' | 'restart' | 'reprovision') => {
    if (!instance) return

    setActionLoading(action)

    try {
      switch (action) {
        case 'start':
          await startInstance(instance.instance_id)
          break
        case 'stop':
          await stopInstance(instance.instance_id)
          break
        case 'restart':
          await apiRestartInstance(instance.instance_id)
          break
        case 'reprovision':
          await provisionInstance()
          break
      }

      // Refresh instance status
      await fetchInstance()
    } catch (error: any) {
      // Don't show error for cancelled requests (user navigated away/refreshed)
      // Check for various abort/cancel conditions
      const isAborted =
        error?.name === 'AbortError' ||
        error?.message?.includes('aborted') ||
        error?.message?.includes('cancelled') ||
        error?.message?.includes('Failed to fetch') ||
        error?.code === 'ECONNABORTED' ||
        error?.code === 20 || // Chrome abort code
        !error?.message || // Empty errors often indicate cancellation
        error?.message === ''

      if (!isAborted) {
        logger.error(`Error performing ${action}:`, error)
        alert(`Failed to ${action} instance. Please try again.`)
      }
    } finally {
      setActionLoading(null)
    }
  }

  const getStatusIcon = (status: InstanceStatus) => {
    switch (status) {
      case 'running':
        return <CheckCircle className="w-5 h-5 text-green-500" />
      case 'provisioning':
      case 'restarting':
        return <Loader2 className="w-5 h-5 text-brand-600 dark:text-brand-400 animate-spin" />
      case 'stopped':
      case 'deprovisioned':
        return <Clock className="w-5 h-5 text-yellow-500" />
      case 'failed':
      case 'error':
        return <AlertCircle className="w-5 h-5 text-red-500" />
      default:
        return null
    }
  }

  const getStatusText = (status: InstanceStatus) => {
    switch (status) {
      case 'running':
        return 'Instance is running and accessible'
      case 'provisioning':
        return 'Setting up your MindRoom instance... This may take a few minutes.'
      case 'restarting':
        return 'Restarting your instance... This will take a moment.'
      case 'stopped':
        if (subscriptionLoading) return 'Instance is stopped.'
        if (!nextStep) return 'Instance is stopped. Start it to access your MindRoom.'
        return `Instance is stopped. ${nextStep.step} to start it again.`
      case 'failed':
        return 'Instance provisioning failed. Please contact support.'
      case 'error':
        return 'Instance not found in cluster. It may have been removed during maintenance. Please contact support to reprovision your instance.'
      case 'deprovisioned':
        if (subscriptionLoading || state === 'ended') return 'Instance has been removed.'
        if (!nextStep) return 'Instance has been removed. Click "Reprovision Instance" to set it up again.'
        return `Instance has been removed. ${nextStep.step} to set it up again.`
      default:
        return 'Unknown status'
    }
  }

  if (loading || (!instance && subscriptionLoading)) {
    return (
      <div className="flex items-center justify-center h-96">
        <Loader2 className="w-8 h-8 animate-spin text-brand-600 dark:text-brand-400" />
      </div>
    )
  }

  if (!instance) {
    return (
      <div className="max-w-4xl mx-auto">
        <Card padding="xl" className="text-center">
          <Server className="w-20 h-20 text-gray-400 dark:text-gray-500 mx-auto mb-6" />
          <CardHeader className="mb-3">No Instance Found</CardHeader>
          <p className="text-gray-600 dark:text-gray-400 mb-8 text-lg">
            You don't have a MindRoom instance yet. {nextStep ? `${nextStep.step} to run a hosted instance.` : 'Create it from the dashboard.'}
          </p>
          <button
            onClick={() => router.push(nextStep?.href ?? '/dashboard')}
            className="px-8 py-3 bg-gradient-to-r from-brand-600 to-brand-700 text-white rounded-xl font-semibold hover:shadow-lg hover:scale-105 transition-all"
          >
            {nextStep?.label ?? 'Go to dashboard'}
          </button>
        </Card>
      </div>
    )
  }

  const subdomain = instance.subdomain?.trim()
  const subdomainDisplay = subdomain
    ? platformDomain
      ? `${subdomain}.${platformDomain}`
      : subdomain
    : instance.frontend_url || instance.backend_url || '—'
  const supportSubdomain = subdomain || '—'
  const supportMailtoHref =
    `mailto:support@mindroom.chat?subject=${encodeURIComponent('Instance Error - Reprovision Request')}` +
    `&body=${encodeURIComponent(
      `My instance ID: ${String(instance.instance_id)} (subdomain: ${supportSubdomain}) is showing an error status and needs to be reprovisioned.`
    )}`

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <h1 className="text-3xl font-bold bg-gradient-to-r from-gray-900 to-gray-600 dark:from-white dark:to-gray-300 bg-clip-text text-transparent">Your MindRoom Instance</h1>
        <button
          onClick={handleRefresh}
          disabled={refreshing}
          className="flex items-center justify-center gap-2 px-5 py-2.5 border border-gray-300 dark:border-gray-600 rounded-xl hover:bg-gray-50 dark:hover:bg-gray-800 disabled:opacity-50 transition-all font-medium"
        >
          <RefreshCw className={`w-4 h-4 ${refreshing ? 'animate-spin' : ''}`} />
          <span>Refresh</span>
        </button>
      </div>

      {/* Status Card */}
      <Card>
        <div className="flex items-start justify-between mb-6">
          <div>
            <h2 className="text-xl font-bold mb-2">Instance Status</h2>
            <div className="flex items-center gap-2">
              {getStatusIcon(instance.status)}
              <span className={`
                font-medium capitalize
                ${instance.status === 'running' ? 'text-green-600' : ''}
                ${instance.status === 'provisioning' ? 'text-brand-700 dark:text-brand-300' : ''}
                ${instance.status === 'restarting' ? 'text-brand-700 dark:text-brand-300' : ''}
                ${instance.status === 'stopped' ? 'text-yellow-600' : ''}
                ${instance.status === 'deprovisioned' ? 'text-gray-600' : ''}
                ${instance.status === 'failed' ? 'text-red-600' : ''}
                ${instance.status === 'error' ? 'text-red-600' : ''}
              `}>
                {instance.status}
              </span>
            </div>
            <p className="text-sm text-gray-600 mt-2">
              {getStatusText(instance.status)}
            </p>
          </div>

          {/* Action Buttons */}
          {instance.status === 'restarting' && (
            <div className="flex items-center gap-2 text-brand-700 dark:text-brand-300">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span className="text-sm font-medium">Restarting...</span>
            </div>
          )}

          {instance.status === 'running' && (
            <div className="flex gap-2">
              <button
                onClick={() => handleAction('restart')}
                disabled={actionLoading !== null}
                className="flex items-center gap-2 px-4 py-2 border border-gray-300 rounded-lg hover:bg-gray-50 disabled:opacity-50 transition-colors"
              >
                {actionLoading === 'restart' ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <RefreshCw className="w-4 h-4" />
                )}
                Restart
              </button>
              <button
                onClick={() => handleAction('stop')}
                disabled={actionLoading !== null}
                className="flex items-center gap-2 px-4 py-2 border border-red-300 text-red-600 rounded-lg hover:bg-red-50 disabled:opacity-50 transition-colors"
              >
                {actionLoading === 'stop' ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <Pause className="w-4 h-4" />
                )}
                Stop
              </button>
            </div>
          )}

          {!subscriptionLoading && nextStep && (instance.status === 'stopped' || instance.status === 'deprovisioned') && (
            <button
              onClick={() => router.push(nextStep.href)}
              className="flex items-center gap-2 px-4 py-2 bg-brand-700 text-white rounded-lg hover:bg-brand-800 transition-colors"
            >
              {nextStep.label}
            </button>
          )}

          {!nextStep && instance.status === 'stopped' && (
            <button
              onClick={() => handleAction('start')}
              disabled={actionLoading !== null}
              className="flex items-center gap-2 px-4 py-2 bg-green-600 text-white rounded-lg hover:bg-green-700 disabled:opacity-50 transition-colors"
            >
              {actionLoading === 'start' ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Play className="w-4 h-4" />
              )}
              Start Instance
            </button>
          )}

          {!nextStep && instance.status === 'deprovisioned' && (
            <button
              onClick={() => handleAction('reprovision')}
              disabled={actionLoading !== null}
              className="flex items-center gap-2 px-4 py-2 bg-brand-700 text-white rounded-lg hover:bg-brand-800 disabled:opacity-50 transition-colors"
            >
              {actionLoading === 'reprovision' ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <RefreshCw className="w-4 h-4" />
              )}
              Reprovision Instance
            </button>
          )}

          {instance.status === 'error' && (
            <div className="flex gap-2">
              <a
                href={supportMailtoHref}
                className="flex items-center gap-2 px-4 py-2 bg-brand-700 text-white rounded-lg hover:bg-brand-800 transition-colors"
              >
                <AlertCircle className="w-4 h-4" />
                Contact Support
              </a>
              <button
                onClick={handleRefresh}
                disabled={refreshing}
                className="flex items-center gap-2 px-4 py-2 border border-gray-300 rounded-lg hover:bg-gray-50 disabled:opacity-50 transition-colors"
              >
                <RefreshCw className={`w-4 h-4 ${refreshing ? 'animate-spin' : ''}`} />
                Retry
              </button>
            </div>
          )}
        </div>

        {/* Instance Details */}
        <CardSection>
          <h3 className="font-semibold mb-4">Instance Details</h3>
          <div className="grid md:grid-cols-2 gap-4">
            <div>
              <p className="text-sm text-gray-600 dark:text-gray-400">Subdomain</p>
              <p className="font-mono text-sm">
                {subdomainDisplay}
              </p>
            </div>
            <div>
              <p className="text-sm text-gray-600 dark:text-gray-400">Created</p>
              <p className="text-sm">{instance.created_at ? new Date(instance.created_at).toLocaleString() : '—'}</p>
            </div>
            <div>
              <p className="text-sm text-gray-600 dark:text-gray-400">Last Updated</p>
              <p className="text-sm">{instance.updated_at ? new Date(instance.updated_at).toLocaleString() : '—'}</p>
            </div>
          </div>
        </CardSection>
      </Card>

      {/* Access URLs (only show when running) */}
      {instance.status === 'running' && instance.frontend_url && (
        <Card>
          <CardHeader className="mb-6">Access Your MindRoom</CardHeader>
          <div className="space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 p-5 bg-gradient-to-r from-brand-50 to-white dark:from-brand-900/20 dark:to-transparent rounded-2xl border border-brand-200/50 dark:border-brand-800/30">
              <div className="flex items-center gap-3">
                <Globe className="w-5 h-5 text-brand-700 dark:text-brand-400" />
                <div>
                  <p className="font-medium dark:text-white">MindRoom App</p>
                  <p className="text-sm text-gray-600 dark:text-gray-400 break-all">{instance.frontend_url}</p>
                </div>
              </div>
              <a
                href={instance.frontend_url}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center justify-center gap-2 px-6 py-2.5 bg-gradient-to-r from-brand-600 to-brand-700 text-white rounded-xl font-semibold hover:shadow-lg hover:scale-105 transition-all whitespace-nowrap"
              >
                Open MindRoom
                <ExternalLink className="w-4 h-4" />
              </a>
            </div>

            {instance.backend_url && (
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 p-5 bg-gray-50 dark:bg-gray-700 rounded-2xl">
                <div className="flex items-center gap-3">
                  <Server className="w-5 h-5 text-gray-600 dark:text-gray-400" />
                  <div>
                    <p className="font-medium dark:text-white">API Endpoint</p>
                    <p className="text-sm text-gray-600 dark:text-gray-400">{instance.backend_url}</p>
                  </div>
                </div>
                <a
                  href={`${instance.backend_url}/docs`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center gap-2 px-4 py-2 border border-gray-300 dark:border-gray-600 dark:text-gray-300 rounded-lg hover:bg-gray-50 dark:hover:bg-gray-600 transition-colors"
                >
                  API Docs
                  <ExternalLink className="w-4 h-4" />
                </a>
              </div>
            )}

            {instance.matrix_server_url && (
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 p-5 bg-gray-50 dark:bg-gray-700 rounded-2xl">
                <div className="flex items-center gap-3">
                  <MessageCircle className="w-5 h-5 text-gray-600 dark:text-gray-400" />
                  <div>
                    <p className="font-medium dark:text-white">Chat Interface</p>
                    <p className="text-sm text-gray-600 dark:text-gray-400">{instance.matrix_server_url}</p>
                  </div>
                </div>
                <a
                  href={buildChatLoginUrl(instance.matrix_server_url)}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center justify-center gap-2 px-4 py-2 border border-gray-300 dark:border-gray-600 dark:text-gray-300 rounded-lg hover:bg-gray-50 dark:hover:bg-gray-600 transition-colors whitespace-nowrap"
                >
                  Open Chat Interface
                  <ExternalLink className="w-4 h-4" />
                </a>
              </div>
            )}
          </div>
        </Card>
      )}

      {userId && instance.status !== 'deprovisioned' && (
        <MembersCard key={`${instance.instance_id}:${instance.status}`} instanceId={instance.instance_id} userId={userId} />
      )}
    </div>
  )
}
