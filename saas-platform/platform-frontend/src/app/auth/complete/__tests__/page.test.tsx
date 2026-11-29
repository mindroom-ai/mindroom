/** @jest-environment-options {"url":"https://api.mindroom.chat"} */
import { render, screen, waitFor } from '@testing-library/react'
import { useSearchParams } from 'next/navigation'
import { setSsoCookie } from '@/lib/api'
import AuthCompletePage from '../page'

jest.mock('@/lib/api', () => ({ setSsoCookie: jest.fn() }))
jest.mock('@/lib/runtime-config', () => ({
  getRuntimeConfig: () => ({ platformDomain: ' MindRoom.Chat ' }),
}))

const { ReadonlyURLSearchParams } = jest.requireActual<typeof import('next/navigation')>('next/navigation')
const mockSetSsoCookie = jest.mocked(setSsoCookie)
const failures = [
  ['HTTP failure', () => mockSetSsoCookie.mockResolvedValue({ ok: false })],
  ['rejection', () => mockSetSsoCookie.mockRejectedValue(new Error('Cookie request failed'))],
] as const

function renderContinuation(next: string) {
  // JSDOM only supports hash navigation. Start at the destination with a hash
  // so its removal records an actual assignment to the requested URL.
  window.history.replaceState(null, '', `${next}#before`)
  jest.mocked(useSearchParams).mockReturnValue(new ReadonlyURLSearchParams({ next }))
  render(<AuthCompletePage />)
}

beforeEach(() => mockSetSsoCookie.mockReset())

describe.each(['instance-sso', 'matrix-oidc'])('%s continuation', (route) => {
  const next = `https://api.mindroom.chat/${route}/authorize?state=example`

  it.each(failures)('stops and offers the dashboard on cookie %s', async (_, failCookie) => {
    failCookie()
    renderContinuation(next)

    expect(await screen.findByRole('alert')).toHaveTextContent('Could not complete sign-in')
    expect(screen.getByRole('link', { name: 'Go to dashboard' })).toHaveAttribute('href', '/dashboard')
    expect(window.location.href).toBe(`${next}#before`)
  })

  it('continues after setting the cookie', async () => {
    mockSetSsoCookie.mockResolvedValue({ ok: true })
    renderContinuation(next)

    await waitFor(() => expect(window.location.href).toBe(next))
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })
})

it.each(failures)('continues to the local dashboard on cookie %s', async (_, failCookie) => {
  failCookie()
  renderContinuation('/dashboard')

  await waitFor(() => expect(window.location.href).toBe('https://api.mindroom.chat/dashboard'))
  expect(screen.queryByRole('alert')).not.toBeInTheDocument()
})
