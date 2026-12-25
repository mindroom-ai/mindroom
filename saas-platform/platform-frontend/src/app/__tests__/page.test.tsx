import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import LandingPage from '../page'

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
  it('credits All Purpose in the footer', () => {
    render(<LandingPage />)

    const footer = within(document.querySelector('footer')!)
    const credit = footer.getByRole('link', { name: 'Supported by All Purpose' })
    expect(credit).toHaveAttribute('href', 'https://allpurpose.com/')
    expect(within(credit).getByRole('img', { name: 'All Purpose' })).toHaveAttribute('src', '/res/branding/all-purpose-light.svg')
  })

  it('links to the public documentation', () => {
    render(<LandingPage />)

    const docsLinks = screen.getAllByRole('link', { name: 'Docs' })
    expect(docsLinks.length).toBeGreaterThan(0)
    expect(docsLinks[0]).toHaveAttribute('href', 'https://docs.mindroom.chat/')
  })

  it('keeps sign-in at the old hosted anchor without advertising plans', () => {
    render(<LandingPage />)

    const hosted = within(document.getElementById('hosted') as HTMLElement)
    expect(hosted.getByRole('link', { name: 'Sign in' })).toHaveAttribute('href', '/auth/login')
    expect(document.querySelector('a[href="#hosted"], a[href^="/auth/signup"]')).toBeNull()
    expect(screen.queryByText(/^\$\d+$/)).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Email sales@mindroom.chat' })).toHaveAttribute('href', 'mailto:sales@mindroom.chat')
  })

  it('leads with self-hosting', () => {
    render(<LandingPage />)

    const getStarted = screen.getAllByRole('link', { name: /Get started/ })
    expect(getStarted[0]).toHaveAttribute('href', 'https://docs.mindroom.chat/getting-started/')
    expect(screen.getByRole('heading', { name: 'Everything on your servers' })).toBeInTheDocument()
  })

  it('shows the house film in the hero and the product film with the use cases', () => {
    render(<LandingPage />)

    expect(hero().getByRole('button', { name: 'Watch the film' })).toBeInTheDocument()
    const useCases = within(document.getElementById('use-cases') as HTMLElement)
    expect(useCases.getByRole('heading', { name: "Your assistant at home, your team's memory at work." })).toBeInTheDocument()
    expect(useCases.getByRole('img', { name: /MindRoom Chat/ })).toBeInTheDocument()
    expect(useCases.getByRole('button', { name: 'See the app in action' })).toBeInTheDocument()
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

    fireEvent.focusIn(hero().getByRole('link', { name: 'Open MindRoom Chat' }))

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

    fireEvent.click(within(document.getElementById('mobile-menu') as HTMLElement).getByRole('link', { name: 'Self-host' }))

    expect(document.getElementById('mobile-menu')).toBeNull()
  })

  it('shows the painted house in the hero', () => {
    render(<LandingPage />)

    expect(hero().getByRole('img', { name: /A painted house .* in the shape of the M in MindRoom’s logo/ })).toBeInTheDocument()
  })

  it('gives every use case a painted agent avatar', () => {
    render(<LandingPage />)

    for (const name of ['Personal', 'Work']) {
      const items = within(screen.getByRole('list', { name })).getAllByRole('listitem')
      expect(items).toHaveLength(6)
      for (const item of items) {
        expect(item.querySelector('img[src^="/avatars/"]')).toBeInTheDocument()
      }
    }
  })

  it('gives every reason its room painting and a docs link, in floor order', () => {
    render(<LandingPage />)

    const why = within(document.getElementById('why') as HTMLElement)
    const rooms = why.getAllByRole('article')
    expect(rooms).toHaveLength(6)
    const destinations = rooms.map((room) => {
      const painting = room.querySelector('img')
      expect(painting).toHaveAttribute('alt', '')
      expect(painting).toHaveAttribute('loading', 'lazy')
      return [painting?.getAttribute('src'), within(room).getByRole('link').getAttribute('href')]
    })
    expect(destinations).toEqual([
      ['/house/attic.avif', 'https://docs.mindroom.chat/#they-remember-and-keep-improving'],
      ['/house/workshop.avif', 'https://docs.mindroom.chat/#agents-that-know-you-and-your-work'],
      ['/house/hall.avif', 'https://docs.mindroom.chat/#works-where-you-already-are'],
      ['/house/living-room.avif', 'https://docs.mindroom.chat/#a-chat-app-built-for-agents'],
      ['/house/front-door.avif', 'https://docs.mindroom.chat/#safe-to-give-real-access'],
      ['/house/bedroom.avif', 'https://docs.mindroom.chat/#private-where-it-matters'],
    ])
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
