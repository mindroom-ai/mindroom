import { ExternalLink, MessageCircle } from 'lucide-react'
import { Card, CardHeader, CardSection } from '@/components/ui/Card'
import type { SharedWorkspace } from '@/lib/api'
import { buildChatLoginUrl } from '@/lib/chat'

export function SharedWorkspacesCard({ workspaces }: { workspaces: SharedWorkspace[] }) {
  return (
    <Card>
      <CardHeader>Shared Workspaces</CardHeader>
      <p className="mt-2 text-sm text-gray-600 dark:text-gray-400">
        Open MindRoom Chat to join a workspace someone shared with you.
      </p>
      <CardSection>
        <ul className="space-y-3">
          {workspaces.map(workspace => {
            const invited = workspace.membership_status === 'invited'
            return (
              <li
                key={workspace.instance_id}
                className="flex flex-wrap items-center gap-4 rounded-xl bg-gray-50 p-4 dark:bg-gray-700/60"
              >
                <MessageCircle className="h-5 w-5 shrink-0 text-brand-700 dark:text-brand-300" />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                    <h3 className="break-words font-semibold">{workspace.name || `Workspace #${workspace.instance_id}`}</h3>
                    <span className={`rounded-full px-2.5 py-1 text-xs font-medium ${invited
                      ? 'bg-amber-100 text-amber-900 dark:bg-amber-900/40 dark:text-amber-100'
                      : 'bg-green-100 text-green-800 dark:bg-green-900/40 dark:text-green-100'}`}>
                      {invited ? 'Invited' : 'Active'}
                    </span>
                  </div>
                  <p className="mt-1 break-all font-mono text-sm text-gray-600 dark:text-gray-300">
                    {invited ? 'Handle assigned on first sign-in' : workspace.matrix_user_id}
                  </p>
                  {workspace.status !== 'running' && (
                    <p className="mt-1 text-xs text-gray-600 dark:text-gray-300">
                      Workspace status: {workspace.status}
                    </p>
                  )}
                </div>
                <a
                  href={`${buildChatLoginUrl(workspace.matrix_server_url)}?addAccount=1`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex shrink-0 items-center gap-2 rounded-lg bg-brand-700 px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-brand-800"
                >
                  Open Chat <ExternalLink className="h-4 w-4" />
                </a>
              </li>
            )
          })}
        </ul>
      </CardSection>
    </Card>
  )
}
