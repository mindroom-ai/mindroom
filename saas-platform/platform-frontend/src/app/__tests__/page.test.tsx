import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import LandingPage from '../page'

jest.mock('@/components/landing/HeroParticleBackground', () => ({
  HeroParticleBackground: () => <div data-testid="hero-particles" />,
}))

jest.mock('@/components/DarkModeToggle', () => ({
  DarkModeToggle: () => <button type="button">Toggle dark mode</button>,
}))

jest.mock('@/components/PlausibleAnalytics', () => ({
  PlausibleAnalytics: () => <div data-testid="plausible" />,
}))

jest.mock('@/hooks/useDarkMode', () => ({
  useDarkMode: () => ({ isDarkMode: false }),
}))

const mockGetSession = jest.fn()
const mockLoadInstance = jest.fn()

jest.mock('@/lib/supabase/client', () => ({
  createClient: () => ({ auth: { getSession: mockGetSession } }),
}))

jest.mock('@/lib/instance-resource', () => ({
  loadInstance: (userId: string) => mockLoadInstance(userId),
}))

beforeEach(() => {
  mockGetSession.mockResolvedValue({ data: { session: null } })
  mockLoadInstance.mockReset()
})

const hero = () => within(document.querySelector('section') as HTMLElement)
const selfHost = () => within(document.getElementById('self-host') as HTMLElement)

describe('LandingPage', () => {
  it('links to the public documentation', () => {
    render(<LandingPage />)

    const docsLinks = screen.getAllByRole('link', { name: 'Docs' })
    expect(docsLinks.length).toBeGreaterThan(0)
    expect(docsLinks[0]).toHaveAttribute('href', 'https://docs.mindroom.chat/')
  })

  it('shows the hosted own-keys, Hobby, and Pro plans', () => {
    render(<LandingPage />)

    expect(screen.getByRole('heading', { name: 'Your own keys' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Hobby' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Pro' })).toBeInTheDocument()
    expect(screen.getByText('$10')).toBeInTheDocument()
    expect(screen.getByText('$20')).toBeInTheDocument()
    expect(screen.getByText('$200')).toBeInTheDocument()
    expect(screen.getByText('Single user')).toBeInTheDocument()
    expect(screen.getByText('Up to 5 members')).toBeInTheDocument()
    expect(screen.getByText('Up to 20 members')).toBeInTheDocument()
    expect(screen.getByText('$15 of AI credit every month')).toBeInTheDocument()
    expect(screen.getByText('$150 of AI credit every month')).toBeInTheDocument()
    expect(screen.queryByText(/free for 3 days/i)).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Free' })).not.toBeInTheDocument()
    expect(screen.getAllByRole('link', { name: 'Create account' })).toHaveLength(3)
    expect(screen.getByRole('link', { name: 'Email sales@mindroom.chat' })).toHaveAttribute('href', 'mailto:sales@mindroom.chat')
    expect(screen.queryByRole('heading', { name: 'Teams' })).not.toBeInTheDocument()
  })

  it('leads with self-hosting and keeps hosted plans one click away', () => {
    render(<LandingPage />)

    const getStarted = screen.getAllByRole('link', { name: /Get started/ })
    expect(getStarted[0]).toHaveAttribute('href', 'https://docs.mindroom.chat/getting-started/')
    expect(screen.getByRole('link', { name: 'Try hosted MindRoom' })).toHaveAttribute('href', '#hosted')
    expect(screen.getByRole('heading', { name: 'Everything on your servers' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Prefer us to host it?' })).toBeInTheDocument()
  })

  it('shows the product film with the use cases', () => {
    render(<LandingPage />)

    expect(screen.getByRole('heading', { name: "Your assistant at home, your team's memory at work." })).toBeInTheDocument()
    expect(screen.getByLabelText('MindRoom product film').tagName).toBe('VIDEO')
    expect(screen.getByRole('button', { name: 'Play the MindRoom film' })).toBeInTheDocument()
  })

  it('copies the install command from the hero', async () => {
    const writeText = jest.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    render(<LandingPage />)

    fireEvent.click(hero().getByRole('button', { name: 'Copy command' }))

    expect(writeText).toHaveBeenCalledWith('uvx mindroom run')
    const copied = await screen.findByRole('button', { name: 'Copied' })
    expect(copied).toHaveTextContent('Copied')
  })

  it('switches the install card to the macOS app', async () => {
    const writeText = jest.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    render(<LandingPage />)

    fireEvent.click(selfHost().getByRole('button', { name: 'macOS app' }))

    expect(selfHost().getByRole('button', { name: 'macOS app' })).toHaveAttribute('aria-pressed', 'true')
    expect(selfHost().getByText('mindroom-ai/tap/mindroom').closest('pre')).toHaveTextContent('$ brew install --cask mindroom-ai/tap/mindroom')
    expect(selfHost().getByRole('link', { name: /Read the macOS app guide/ })).toHaveAttribute('href', 'https://docs.mindroom.chat/installation/macos-app/')
    fireEvent.click(selfHost().getByRole('button', { name: 'Copy command' }))
    expect(writeText).toHaveBeenCalledWith('brew install --cask mindroom-ai/tap/mindroom')
    expect(await selfHost().findByRole('button', { name: 'Copied' })).toBeInTheDocument()
  })

  it('puts the install card in the self-host section', () => {
    render(<LandingPage />)

    expect(selfHost().getByRole('heading', { name: 'Your computer + MindRoom Chat' })).toBeInTheDocument()
    expect(selfHost().getByRole('group', { name: 'Install with' })).toBeInTheDocument()
    expect(hero().queryByRole('group', { name: 'Install with' })).not.toBeInTheDocument()
  })

  it('selects the install command when the clipboard is refused', async () => {
    const writeText = jest.fn().mockRejectedValue(new DOMException('Denied', 'NotAllowedError'))
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    render(<LandingPage />)

    fireEvent.click(hero().getByRole('button', { name: 'Copy command' }))

    await waitFor(() => expect(window.getSelection()?.toString()).toBe('uvx mindroom run'))
    expect(hero().getByRole('button', { name: 'Copy command' })).toHaveTextContent('Copy')
  })

  it('opens a menu with every page link and closes it on Escape', () => {
    render(<LandingPage />)
    const button = screen.getByRole('button', { name: 'Menu' })

    fireEvent.click(button)

    expect(button).toHaveAttribute('aria-expanded', 'true')
    const menuElement = document.getElementById(button.getAttribute('aria-controls') ?? '')
    expect(menuElement).not.toBeNull()
    const menu = within(menuElement as HTMLElement)
    expect(menu.getAllByRole('link').map((link) => [link.textContent, link.getAttribute('href')])).toEqual([
      ['Open MindRoom Chat', 'https://chat.mindroom.chat'],
      ['Why MindRoom', '#why'],
      ['Self-host', '#self-host'],
      ['Hosted', '#hosted'],
      ['Showcase', 'https://docs.mindroom.chat/showcase/'],
      ['Docs', 'https://docs.mindroom.chat/'],
      ['GitHub', 'https://github.com/mindroom-ai/mindroom'],
      ['Sign in', '/auth/login'],
    ])

    fireEvent.keyDown(document, { key: 'Escape' })

    expect(button).toHaveAttribute('aria-expanded', 'false')
    expect(button).toHaveFocus()
    expect(document.getElementById('mobile-menu')).toBeNull()
  })

  it('closes the menu when keyboard focus moves outside it', () => {
    render(<LandingPage />)
    fireEvent.click(screen.getByRole('button', { name: 'Menu' }))

    fireEvent.focusIn(screen.getByRole('link', { name: 'Try hosted MindRoom' }))

    expect(document.getElementById('mobile-menu')).toBeNull()
  })

  it('keeps the menu open for focus and taps inside it', () => {
    render(<LandingPage />)
    fireEvent.click(screen.getByRole('button', { name: 'Menu' }))
    const menuElement = document.getElementById('mobile-menu') as HTMLElement
    const menu = within(menuElement)

    fireEvent.focusIn(menu.getByRole('link', { name: 'GitHub' }))
    fireEvent.pointerDown(menuElement)
    fireEvent.blur(menu.getByRole('link', { name: 'GitHub' }), { relatedTarget: null })

    expect(document.getElementById('mobile-menu')).not.toBeNull()
  })

  it('closes the menu after following a link', () => {
    render(<LandingPage />)
    fireEvent.click(screen.getByRole('button', { name: 'Menu' }))

    fireEvent.click(within(document.getElementById('mobile-menu') as HTMLElement).getByRole('link', { name: 'Hosted' }))

    expect(document.getElementById('mobile-menu')).toBeNull()
  })

  it('shows the product preview in the hero', () => {
    render(<LandingPage />)

    expect(hero().getByRole('img', { name: /MindRoom Chat/ })).toBeInTheDocument()
  })

  it('gives every use case a painted agent avatar', () => {
    render(<LandingPage />)

    expect(document.querySelectorAll('#use-cases img[src^="/avatars/"]')).toHaveLength(12)
  })

  it('gives every reason a painted agent avatar and a docs link', () => {
    render(<LandingPage />)

    const why = document.getElementById('why') as HTMLElement
    expect(why.querySelectorAll('img[src^="/avatars/"]')).toHaveLength(6)
    const links = within(why).getAllByRole('link')
    expect(links).toHaveLength(6)
    links.forEach((link) => expect(link.getAttribute('href')).toMatch(/^https:\/\/docs\.mindroom\.chat\/#/))
  })

  it('uses a light focus ring on the violet sections', () => {
    render(<LandingPage />)

    expect(document.getElementById('why')).toHaveClass('[--focus-ring:var(--color-brand-200)]')
    expect(screen.getByRole('heading', { name: 'Run MindRoom today.' }).closest('section')).toHaveClass('[--focus-ring:#ffffff]')
  })

  it('loads Plausible analytics', () => {
    render(<LandingPage />)

    expect(screen.getByTestId('plausible')).toBeInTheDocument()
  })

  it('links to MindRoom Chat from the header and the hero', () => {
    render(<LandingPage />)

    expect(screen.getByRole('link', { name: 'Open Chat' })).toHaveAttribute('href', 'https://chat.mindroom.chat')
    expect(screen.getByRole('link', { name: 'Open MindRoom Chat' })).toHaveAttribute('href', 'https://chat.mindroom.chat')
  })

  it('opens chat on the hosted instance server for a signed-in customer', async () => {
    mockGetSession.mockResolvedValue({ data: { session: { user: { id: 'user-1' } } } })
    mockLoadInstance.mockResolvedValue({ matrix_server_url: 'https://7.mindroom.chat' })
    render(<LandingPage />)

    const instanceChat = 'https://chat.mindroom.chat/login/https%3A%2F%2F7.mindroom.chat/'
    await waitFor(() => expect(screen.getByRole('link', { name: 'Open Chat' })).toHaveAttribute('href', instanceChat))
    expect(screen.getByRole('link', { name: 'Open MindRoom Chat' })).toHaveAttribute('href', instanceChat)
    expect(mockLoadInstance).toHaveBeenCalledWith('user-1')
  })

  it('lists the MindRoom Chat apps', () => {
    render(<LandingPage />)

    const apps = within(screen.getByRole('list', { name: 'MindRoom Chat apps' }))
    expect(apps.getByRole('link', { name: 'Web' })).toHaveAttribute('href', 'https://chat.mindroom.chat')
    expect(apps.getByRole('link', { name: 'Mac' })).toHaveAttribute('href', 'https://docs.mindroom.chat/installation/macos-app/')
    expect(apps.getByRole('link', { name: 'iPhone & iPad' })).toHaveAttribute('href', 'https://apps.apple.com/us/app/mindroom-ai/id6760272172')
    expect(apps.getByRole('link', { name: 'Android' })).toHaveAttribute('href', 'https://play.google.com/store/apps/details?id=com.mindroom_ai.app')
  })
})
