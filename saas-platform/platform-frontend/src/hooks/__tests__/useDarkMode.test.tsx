import { render, screen } from '@testing-library/react'
import { DarkModeProvider, useDarkMode } from '../useDarkMode'

function Theme() {
  const { isDarkMode } = useDarkMode()
  return <output>{isDarkMode ? 'Dark' : 'Light'}</output>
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
