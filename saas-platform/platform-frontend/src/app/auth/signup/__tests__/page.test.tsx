import { render, screen } from '@testing-library/react'
import '@testing-library/jest-dom'
import SignupPage from '../page'
import LoginPage from '../../login/page'

jest.mock('@/components/landing/HeroParticleBackground', () => ({ HeroParticleBackground: () => null }))
jest.mock('@/components/PlausibleAnalytics', () => ({ PlausibleAnalytics: () => null }))
jest.mock('@/components/auth/auth-wrapper', () => ({
  AuthWrapper: ({ redirectTo }: { redirectTo?: string }) => <output aria-label="Redirect">{redirectTo ?? 'default'}</output>,
}))

describe('SignupPage', () => {
  it.each([undefined, 'byok', 'hobby', 'pro'])('pauses direct signup with plan %s', async plan => {
    render(await SignupPage({ searchParams: Promise.resolve({ plan, redirect_to: undefined }) }))

    expect(screen.getByText(/isn’t accepting new customers/)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Sign in' })).toHaveAttribute('href', '/auth/login')
    expect(screen.getByRole('link', { name: 'Self-host MindRoom' })).toHaveAttribute('href', '/#self-host')
    expect(screen.queryByLabelText('Redirect')).not.toBeInTheDocument()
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

it.each([undefined, 'https://external.example.net/continue'])('keeps invite signup available from login with redirect %s', async redirect_to => {
  const login = render(await LoginPage({ searchParams: Promise.resolve({ redirect_to }) }))
  const signupHref = new URL(screen.getByRole('link', { name: 'Sign up' }).getAttribute('href')!, appOrigin)
  expect(signupHref.pathname).toBe('/auth/signup')
  expect(new URL(screen.getByLabelText('Redirect').textContent!).searchParams.get('next')).toBe('/dashboard')
  login.unmount()

  render(await SignupPage({ searchParams: Promise.resolve({ redirect_to: signupHref.searchParams.get('redirect_to')! }) }))
  expect(new URL(screen.getByLabelText('Redirect').textContent!).searchParams.get('next')).toBe('/dashboard')
})

it('drops an external redirect instead of continuing a plan signup', async () => {
  render(await SignupPage({ searchParams: Promise.resolve({ plan: 'pro', redirect_to: 'https://external.example.net/continue' }) }))

  expect(screen.queryByLabelText('Redirect')).not.toBeInTheDocument()
  expect(screen.getByRole('link', { name: 'Sign in' })).toHaveAttribute('href', '/auth/login')
})
