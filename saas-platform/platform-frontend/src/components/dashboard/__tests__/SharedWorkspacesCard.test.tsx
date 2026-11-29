import { render, screen, within } from '@testing-library/react'
import { SharedWorkspacesCard } from '../SharedWorkspacesCard'
import type { SharedWorkspace } from '@/lib/api'

const workspace: SharedWorkspace = {
  instance_id: 42, name: 'Family workspace', status: 'running', matrix_server_url: 'https://42.matrix.example.com',
  matrix_localpart: 'sam', matrix_user_id: '@sam:42.example.com', role: 'member', membership_status: 'invited',
}

it('shows handles only for active memberships and opens Chat on the workspace homeserver', () => {
  render(<SharedWorkspacesCard workspaces={[
    workspace,
    { ...workspace, instance_id: 81, name: null, matrix_server_url: 'https://81.matrix.example.com', matrix_user_id: '@sam:81.example.com', membership_status: 'active' },
  ]} />)

  expect(screen.getByRole('heading', { name: 'Shared Workspaces' })).toBeInTheDocument()
  const family = within(screen.getByText('Family workspace').closest('li')!)
  expect(family.getByText('Invited')).toBeInTheDocument()
  expect(family.getByText('Handle assigned on first sign-in')).toBeInTheDocument()
  expect(family.queryByText('@sam:42.example.com')).not.toBeInTheDocument()
  expect(family.getByRole('link', { name: 'Open Chat' })).toHaveAttribute('href',
    'https://chat.mindroom.chat/login/https%3A%2F%2F42.matrix.example.com/?addAccount=1')
  const other = within(screen.getByText('Workspace #81').closest('li')!)
  expect(other.getByText('Active')).toBeInTheDocument()
  expect(other.getByText('@sam:81.example.com')).toBeInTheDocument()
  expect(other.getByRole('link', { name: 'Open Chat' })).toHaveAttribute('href',
    'https://chat.mindroom.chat/login/https%3A%2F%2F81.matrix.example.com/?addAccount=1')
})
