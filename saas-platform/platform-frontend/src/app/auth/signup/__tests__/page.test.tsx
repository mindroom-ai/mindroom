import { render, screen } from '@testing-library/react'
import '@testing-library/jest-dom'
import SignupPage from '../page'
import LoginPage from '../../login/page'

jest.mock('@/components/auth/auth-shell', () => ({
  AuthShell: ({ children, switchHref, switchLabel }: { children: React.ReactNode; switchHref: string; switchLabel: string }) => (
    <div>{children}<a href={switchHref}>{switchLabel}</a></div>
  ),
}))
jest.mock('@/components/auth/auth-wrapper', () => ({
  AuthWrapper: ({ redirectTo }: { redirectTo?: string }) => <output aria-label="Redirect">{redirectTo ?? 'default'}</output>,
}))

describe('SignupPage', () => {
  it('opens the upgrade page on the plan picked on the landing page after signup', async () => {
    render(await SignupPage({ searchParams: Promise.resolve({ plan: 'byok' }) }))

    const redirect = new URL(screen.getByLabelText('Redirect').textContent!, 'https://app.example.com')
    expect(redirect.pathname).toBe('/auth/callback')
    expect(redirect.searchParams.get('next')).toBe('/dashboard/billing/upgrade?plan=byok')
  })

  it('keeps the default redirect without a plan', async () => {
    render(await SignupPage({ searchParams: Promise.resolve({}) }))

    expect(screen.getByLabelText('Redirect')).toHaveTextContent('default')
  })
})

const appOrigin = 'https://app.example.com'
jest.mock('next/headers', () => ({ headers: jest.fn(async () => new Headers({ host: 'app.example.com' })) }))

beforeEach(() => { process.env.PLATFORM_DOMAIN = 'example.com' })
afterEach(() => { delete process.env.PLATFORM_DOMAIN })

it('keeps the Matrix OIDC continuation when switching Login → Sign Up → Login', async () => {
  const target = 'https://api.example.com/matrix-oidc/authorize?state=example%2Bstate&client_id=matrix'
  const login = render(await LoginPage({ searchParams: Promise.resolve({ redirect_to: target }) }))
  const signupHref = new URL(screen.getByRole('link', { name: 'Sign up' }).getAttribute('href')!, appOrigin)
  expect(signupHref.pathname).toBe('/auth/signup')
  expect(signupHref.searchParams.get('redirect_to')).toBe(target)
  login.unmount()

  render(await SignupPage({ searchParams: Promise.resolve({ redirect_to: signupHref.searchParams.get('redirect_to')!, plan: 'byok' }) }))
  const callback = new URL(screen.getByLabelText('Redirect').textContent!)
  expect(callback.origin).toBe(appOrigin)
  expect(callback.pathname).toBe('/auth/callback')
  expect(callback.searchParams.get('next')).toBe(target)
  expect(screen.getByRole('link', { name: 'Sign in' })).toHaveAttribute('href', `/auth/login?redirect_to=${encodeURIComponent(target)}`)
})

it.each([
  ['login', LoginPage, 'Sign up', '/auth/signup'],
  ['signup', SignupPage, 'Sign in', '/auth/login'],
] as const)('drops an external redirect from the %s switch link and callback', async (_, Page, switchLabel, switchPath) => {
  render(await Page({ searchParams: Promise.resolve({ redirect_to: 'https://external.example.net/continue' }) }))

  const callback = new URL(screen.getByLabelText('Redirect').textContent!)
  expect(callback.searchParams.get('next')).toBe('/dashboard')
  expect(screen.getByRole('link', { name: switchLabel })).toHaveAttribute('href', switchPath)
})
