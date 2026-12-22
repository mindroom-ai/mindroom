import { act, fireEvent, render, screen } from '@testing-library/react'
import { DarkModeProvider, useDarkMode } from '../useDarkMode'

function Theme() {
  const { isDarkMode, setMode } = useDarkMode()
  return (
    <>
      <output>{isDarkMode ? 'Dark' : 'Light'}</output>
      <button type="button" onClick={() => setMode('light')}>Use light theme</button>
    </>
  )
}

afterEach(() => {
  jest.restoreAllMocks()
  localStorage.removeItem('darkMode')
  document.documentElement.classList.remove('dark')
})

it.each(['light', 'dark'])('never applies the system theme over an explicit %s preference', (mode) => {
  const matchMedia = jest.spyOn(window, 'matchMedia').mockReturnValue({
    matches: mode === 'light',
    addEventListener: jest.fn(),
    removeEventListener: jest.fn(),
  } as unknown as MediaQueryList)
  localStorage.setItem('darkMode', mode)
  document.documentElement.classList.toggle('dark', mode === 'dark')

  render(<DarkModeProvider><Theme /></DarkModeProvider>)

  expect(matchMedia).not.toHaveBeenCalled()
  expect(screen.getByRole('status')).toHaveTextContent(mode === 'dark' ? 'Dark' : 'Light')
  expect(document.documentElement.classList.contains('dark')).toBe(mode === 'dark')
})

it('follows system changes until the visitor chooses and saves a theme', () => {
  const mediaQuery = Object.assign(new EventTarget(), { matches: false })
  jest.spyOn(window, 'matchMedia').mockReturnValue(mediaQuery as unknown as MediaQueryList)
  render(<DarkModeProvider><Theme /></DarkModeProvider>)
  expect(screen.getByRole('status')).toHaveTextContent('Light')

  act(() => {
    mediaQuery.matches = true
    mediaQuery.dispatchEvent(new Event('change'))
  })
  expect(screen.getByRole('status')).toHaveTextContent('Dark')
  expect(document.documentElement).toHaveClass('dark')

  fireEvent.click(screen.getByRole('button', { name: 'Use light theme' }))
  expect(localStorage.getItem('darkMode')).toBe('light')
  expect(screen.getByRole('status')).toHaveTextContent('Light')
  expect(document.documentElement).not.toHaveClass('dark')
})
