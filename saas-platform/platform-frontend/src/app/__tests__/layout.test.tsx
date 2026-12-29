import { renderToStaticMarkup } from 'react-dom/server'
import RootLayout from '../layout'

jest.mock('next/font/google', () => ({
  Bricolage_Grotesque: () => ({ variable: 'font-display' }),
  Hanken_Grotesk: () => ({ variable: 'font-sans' }),
  JetBrains_Mono: () => ({ variable: 'font-mono' }),
}))

it.each([
  { saved: 'light', systemDark: true, expected: false },
  { saved: 'dark', systemDark: false, expected: true },
  { saved: null, systemDark: true, expected: true },
])('sets the first-paint theme with saved=$saved and systemDark=$systemDark', ({ saved, systemDark, expected }) => {
  const markup = renderToStaticMarkup(<RootLayout>{null}</RootLayout>)
  const document = new DOMParser().parseFromString(markup, 'text/html')
  const script = document.querySelector('body > script')?.textContent
  expect(script).toBeTruthy()

  new Function('document', 'localStorage', 'matchMedia', script ?? '')(
    document,
    { getItem: (key: string) => key === 'darkMode' ? saved : null },
    (query: string) => ({ matches: query === '(prefers-color-scheme: dark)' && systemDark }),
  )

  expect(document.documentElement.classList.contains('dark')).toBe(expected)
})
