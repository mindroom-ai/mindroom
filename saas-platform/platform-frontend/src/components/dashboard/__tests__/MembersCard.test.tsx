import { fireEvent, render, screen, within } from '@testing-library/react'
import { MembersCard } from '../MembersCard'
import { inviteInstanceMember, listInstanceMembers, removeInstanceMember, type InstanceMember, type InstanceMembersResponse } from '@/lib/api'

jest.mock('@/lib/api', () => ({
  listInstanceMembers: jest.fn(), inviteInstanceMember: jest.fn(), removeInstanceMember: jest.fn(),
}))

const chatUrl = 'https://chat.mindroom.chat/login/https%3A%2F%2F42.matrix.example.com/?addAccount=1'
const owner: InstanceMember = {
  id: 'owner', invited_email: 'alex@example.com', matrix_localpart: 'alex', matrix_user_id: '@alex:42.example.com',
  role: 'owner', status: 'active', chat_login_url: chatUrl, invited_at: '2026-11-28T12:00:00Z',
}
const sam: InstanceMember = {
  ...owner, id: 'member', invited_email: 'sam@example.com', matrix_localpart: 'sam', matrix_user_id: '@sam:42.example.com',
  role: 'member', status: 'invited',
}
const roster: InstanceMembersResponse = {
  instance_id: 42, max_members: 5, seats_used: 1, active_seats: 1, multi_user_ready: true,
  chat_login_url: chatUrl, members: [owner],
}
const list = jest.mocked(listInstanceMembers)
const invite = jest.mocked(inviteInstanceMember)
const remove = jest.mocked(removeInstanceMember)
const showCard = () => render(<MembersCard instanceId={42} userId="account-1" />)

beforeEach(() => {
  jest.resetAllMocks()
  list.mockResolvedValue(roster)
})

afterEach(() => jest.restoreAllMocks())

it('counts the owner as a seat and does not offer to remove them', async () => {
  showCard()

  expect(await screen.findByText('1 of 5 seats used')).toBeInTheDocument()
  const row = within(screen.getByText('alex@example.com').closest('li')!)
  expect(row.getByText('Owner')).toBeInTheDocument()
  expect(row.getByText('@alex:42.example.com')).toBeInTheDocument()
  expect(row.queryByRole('button', { name: /Remove/ })).not.toBeInTheDocument()
})

it('reserves a seat with an email invite and refreshes the roster', async () => {
  let completeInvite!: (member: InstanceMember) => void
  invite.mockReturnValue(new Promise(resolve => { completeInvite = resolve }))
  showCard()

  const email = await screen.findByRole('textbox', { name: 'Email address' })
  expect(screen.getByText('Personal agents share one sandbox runner per workspace—only invite people you trust with workspace files.')).toBeVisible()
  fireEvent.change(email, { target: { value: 'sam@example.com' } })
  fireEvent.click(screen.getByRole('button', { name: 'Invite' }))

  expect(invite).toHaveBeenCalledWith(42, 'sam@example.com', 'account-1')
  expect(email).toBeDisabled()
  list.mockResolvedValue({ ...roster, seats_used: 2, members: [owner, sam] })
  completeInvite(sam)

  expect(await screen.findByText('2 of 5 seats used')).toBeInTheDocument()
  expect(screen.getByText('Handle assigned on first sign-in')).toBeInTheDocument()
  expect(screen.queryByText('@sam:42.example.com')).not.toBeInTheDocument()
  expect(screen.getByText('Invited')).toBeInTheDocument()
  expect(screen.getByRole('textbox', { name: 'Email address' })).toHaveValue('')
})

it('offers a Hobby upgrade for a single-seat plan', async () => {
  list.mockResolvedValue({ ...roster, max_members: 1 })
  showCard()

  expect(await screen.findByRole('link', { name: 'Upgrade to Hobby ($20/mo) for up to 5 seats (including you).' }))
    .toHaveAttribute('href', '/dashboard/billing/upgrade')
})

it('disables inviting when pending invites reserve the remaining seats', async () => {
  list.mockResolvedValue({ ...roster, seats_used: 5 })
  showCard()

  expect(await screen.findByRole('button', { name: 'Invite' })).toBeDisabled()
  expect(screen.getByRole('textbox', { name: 'Email address' })).toBeDisabled()
  expect(screen.queryByText(/exceeds your plan/)).not.toBeInTheDocument()
})

it('warns that a downgrade below the active seat count blocks non-owner sign-ins', async () => {
  list.mockResolvedValue({ ...roster, seats_used: 6, active_seats: 6 })
  showCard()

  expect(await screen.findByRole('alert')).toHaveTextContent(/exceeds your plan's seat limit.*non-owner members can sign in again/)
})

it('keeps invitations disabled until the instance is ready', async () => {
  list.mockResolvedValue({ ...roster, multi_user_ready: false })
  showCard()

  expect(await screen.findByText('Update or re-provision this instance to enable member invites.')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'Invite' })).toBeDisabled()
})

it('shows unlimited seats and copies the workspace Chat login link', async () => {
  list.mockResolvedValue({ ...roster, max_members: null })
  const writeText = jest.fn().mockResolvedValue(undefined)
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
  showCard()

  expect(await screen.findByText('1 seats used · Unlimited')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: 'Copy Chat login link' }))
  expect(writeText).toHaveBeenCalledWith(chatUrl)
  expect(await screen.findByText('Chat login link copied.')).toBeInTheDocument()
})

it.each([
  ['active', true], ['invited', true], ['invited', false],
] as const)('gives accurate confirmation and feedback when removing a %s member (joined: %s)', async (status, joined) => {
  const removalWarning = 'Future MindRoom OIDC sign-ins are blocked immediately. ' +
    'This does not terminate existing Matrix sessions or disable any local Matrix password they set. ' +
    'Ban them from shared rooms (including #lobby) in MindRoom Chat; kicking alone lets them rejoin public rooms. ' +
    'On workspaces with personal agents, they can still use an existing session to access their private Mind ' +
    "and spend the workspace's model budget until you remove or disable personal agents or reset the instance."
  const joined_at = joined ? '2026-11-28T13:00:00Z' : null
  list.mockResolvedValueOnce({ ...roster, seats_used: 2, members: [owner, { ...sam, status, joined_at }] })
  remove.mockResolvedValue({
    success: true,
    message: joined ? 'Member revoked' : 'Invite removed',
    active_session_warning: joined ? removalWarning : null,
  })
  const confirm = jest.spyOn(window, 'confirm').mockReturnValue(true)
  showCard()

  const button = await screen.findByRole('button', { name: 'Remove sam@example.com' })
  if (status === 'active') expect(screen.getByText('@sam:42.example.com')).toBeInTheDocument()
  fireEvent.click(button)

  expect(remove).toHaveBeenCalledWith(42, sam.id, 'account-1')
  if (joined) {
    expect(confirm).toHaveBeenCalledWith(`Remove sam@example.com?\n\n${removalWarning}`)
    expect(await screen.findByRole('status')).toHaveTextContent(`Member removed. ${removalWarning}`)
  } else {
    expect(confirm).toHaveBeenCalledWith('Remove the invitation for sam@example.com?')
    expect(await screen.findByText('Invite removed')).toBeInTheDocument()
    expect(screen.getByRole('status')).not.toHaveTextContent(/existing Matrix sessions/i)
  }
  expect(await screen.findByText('1 of 5 seats used')).toBeInTheDocument()
  expect(screen.queryByText('sam@example.com')).not.toBeInTheDocument()
})
