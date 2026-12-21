import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { hydrateRoot } from 'react-dom/client'
import { renderToString } from 'react-dom/server'
import { useRouter } from 'next/navigation'
import type { AuthChangeEvent, Session } from '@supabase/supabase-js'
import { AuthWrapper } from '../auth-wrapper'
import { createClient } from '@/lib/supabase/client'

jest.mock('@/lib/supabase/client', () => ({ createClient: jest.fn() }))

const callbackUrl = 'http://localhost:3000/auth/callback'
const continuation = 'https://app.example.test/auth/callback?next=%2Finvite'
const email = 'alex@example.test'
const password = 'fixture-only-password'
const siteKey = 'fixture-public-site-key'
const session: Session = {
  access_token: 'fixture-access', token_type: 'bearer', expires_in: 3600, refresh_token: 'fixture-refresh',
  user: { id: 'fixture-user', aud: 'authenticated', created_at: '', app_metadata: {}, user_metadata: {} },
}
const verifiedUser = { data: { user: session.user }, error: null }
const revokedUser = { data: { user: null }, error: new Error('Session revoked') }
const router = { replace: jest.fn() }
const unsubscribe = jest.fn()
const auth = {
  getSession: jest.fn(), getUser: jest.fn(), onAuthStateChange: jest.fn(),
  signInWithPassword: jest.fn(), signUp: jest.fn(), resetPasswordForEmail: jest.fn(),
  signInWithOAuth: jest.fn(), updateUser: jest.fn(),
}

type Widget = NonNullable<Window['turnstile']>
const renderWidget = jest.fn<ReturnType<Widget['render']>, Parameters<Widget['render']>>()
const removeWidget = jest.fn()
let notify: (event: AuthChangeEvent, session: Session | null) => void
let runtimeConfig: Window['__MINDROOM_CONFIG__']

beforeEach(() => {
  jest.clearAllMocks()
  runtimeConfig = window.__MINDROOM_CONFIG__
  window.__MINDROOM_CONFIG__ = { ...runtimeConfig!, turnstileSiteKey: undefined }
  jest.mocked(useRouter).mockReturnValue({ ...router, bfcacheId: 'fixture', push: jest.fn(), back: jest.fn(), forward: jest.fn(), refresh: jest.fn(), prefetch: jest.fn() })
  jest.mocked(createClient).mockImplementation(jest.fn().mockReturnValue({ auth }))
  auth.getSession.mockResolvedValue({ data: { session: null }, error: null })
  auth.getUser.mockResolvedValue(revokedUser)
  auth.onAuthStateChange.mockImplementation((callback: typeof notify) => {
    notify = callback
    return { data: { subscription: { unsubscribe } } }
  })
  auth.signInWithPassword.mockResolvedValue({ error: null })
  auth.signUp.mockResolvedValue({ error: null, data: { session: null } })
  auth.resetPasswordForEmail.mockResolvedValue({ error: null })
  auth.signInWithOAuth.mockResolvedValue({ error: null })
  auth.updateUser.mockResolvedValue({ error: null })
  renderWidget.mockImplementation(() => `widget-${renderWidget.mock.calls.length}`)
})

afterEach(() => {
  window.__MINDROOM_CONFIG__ = runtimeConfig
  delete window.turnstile
  document.querySelectorAll('script[src^="https://challenges.cloudflare.com/"]').forEach((script) => script.remove())
})

function configureTurnstile(scriptLoaded = true) {
  window.__MINDROOM_CONFIG__ = { ...runtimeConfig!, turnstileSiteKey: siteKey }
  if (scriptLoaded) window.turnstile = { render: renderWidget, remove: removeWidget }
}

function widget() {
  return renderWidget.mock.lastCall![1]
}

async function fillCredentials() {
  fireEvent.change(await screen.findByLabelText('Email address'), { target: { value: email } })
  fireEvent.change(screen.getByLabelText('Password'), { target: { value: password } })
}

it('signs in with email and password by default, without loading Turnstile', async () => {
  render(<AuthWrapper />)
  await fillCredentials()
  expect(document.querySelector('script[src*="turnstile"]')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))
  await waitFor(() => expect(auth.signInWithPassword).toHaveBeenCalledWith({ email, password }))
  expect(auth.getUser).not.toHaveBeenCalled()
})

it('gates signup and sends the public widget token with the confirmation redirect', async () => {
  configureTurnstile()
  render(<AuthWrapper view="sign_up" redirectTo={continuation} />)
  await fillCredentials()
  const button = screen.getByRole('button', { name: 'Sign up' })
  expect(button).toBeDisabled()
  fireEvent.submit(screen.getByRole('form', { name: 'Sign up' }))
  expect(auth.signUp).not.toHaveBeenCalled()
  expect(widget().sitekey).toBe(siteKey)
  act(() => widget().callback('fixture-challenge'))
  await act(async () => fireEvent.click(button))
  expect(await screen.findByText('Check your email for a confirmation link.')).toBeVisible()
  expect(auth.signUp).toHaveBeenCalledWith({ email, password, options: { emailRedirectTo: continuation, captchaToken: 'fixture-challenge' } })
  expect(removeWidget).toHaveBeenCalledWith('widget-1')
  expect(button).toBeDisabled()
})

it('rejects expired and consumed tokens and retries a failed sign-in with a new challenge', async () => {
  configureTurnstile()
  const login = Promise.withResolvers<{ error: Error }>()
  auth.signInWithPassword.mockReturnValueOnce(login.promise)
  render(<AuthWrapper />)
  await fillCredentials()
  const first = widget()
  const form = screen.getByRole('form', { name: 'Sign in' })
  const button = within(form).getByRole('button', { name: 'Sign in' })
  act(() => first.callback('expired'))
  act(() => first['expired-callback']())
  expect(button).toBeDisabled()
  fireEvent.submit(form)
  expect(auth.signInWithPassword).not.toHaveBeenCalled()
  act(() => first.callback('first-attempt'))
  fireEvent.click(button)
  fireEvent.submit(form)
  expect(auth.signInWithPassword).toHaveBeenCalledTimes(1)
  await act(async () => login.resolve({ error: new Error('Invalid login credentials') }))
  expect(screen.getByRole('alert')).toHaveTextContent('Invalid login credentials')
  act(() => first.callback('stale-widget-token'))
  expect(button).toBeDisabled()
  await waitFor(() => expect(renderWidget).toHaveBeenCalledTimes(2))
  act(() => widget().callback('fresh-token'))
  await act(async () => fireEvent.click(button))
  await waitFor(() => expect(auth.signInWithPassword.mock.calls).toEqual([
    [{ email, password, options: { captchaToken: 'first-attempt' } }],
    [{ email, password, options: { captchaToken: 'fresh-token' } }],
  ]))
})

it('uses a separate challenge for password recovery and retains the email and continuation', async () => {
  configureTurnstile()
  render(<AuthWrapper redirectTo={continuation} />)
  await fillCredentials()
  act(() => widget().callback('sign-in-token'))
  await userEvent.setup().click(screen.getByRole('button', { name: 'Forgot your password?' }))
  expect(screen.getByLabelText('Email address')).toHaveFocus()
  expect(screen.getByLabelText('Email address')).toHaveValue(email)
  expect(screen.queryByLabelText('Password')).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: 'Send reset link' })).toBeDisabled()
  await waitFor(() => expect(renderWidget).toHaveBeenCalledTimes(2))
  act(() => widget().callback('recovery-token'))
  fireEvent.click(screen.getByRole('button', { name: 'Send reset link' }))
  expect(await screen.findByText(/you’ll receive a password reset link/)).toBeVisible()
  expect(auth.resetPasswordForEmail).toHaveBeenCalledWith(email, { redirectTo: continuation, captchaToken: 'recovery-token' })
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Back to sign in' })))
  expect(screen.getByLabelText('Password')).toHaveValue('')
  expect(screen.getByRole('button', { name: 'Sign in' })).toBeDisabled()
})

it('keeps OAuth usable when the script is blocked and can recover from script and widget errors', async () => {
  configureTurnstile(false)
  render(<AuthWrapper redirectTo={continuation} />)
  await screen.findByText('Loading verification…')
  const script = () => document.querySelector('script[src*="turnstile"]')!
  fireEvent.error(script())
  expect(await screen.findByRole('alert')).toHaveTextContent('Verification could not complete')
  expect(screen.getByRole('button', { name: 'Sign in' })).toBeDisabled()
  for (const [label, provider] of [['Google', 'google'], ['GitHub', 'github']]) {
    const button = screen.getByRole('button', { name: `Continue with ${label}` })
    expect(button).toBeEnabled()
    await act(async () => fireEvent.click(button))
    expect(auth.signInWithOAuth).toHaveBeenLastCalledWith({ provider, options: { redirectTo: continuation } })
  }
  fireEvent.click(screen.getByRole('button', { name: 'Retry verification' }))
  window.turnstile = { render: renderWidget, remove: removeWidget }
  fireEvent.load(script())
  await waitFor(() => expect(renderWidget).toHaveBeenCalledTimes(1))
  act(() => widget().callback('token-before-error'))
  act(() => { widget()['error-callback']() })
  expect(screen.getByRole('button', { name: 'Sign in' })).toBeDisabled()
  fireEvent.click(screen.getByRole('button', { name: 'Retry verification' }))
  await waitFor(() => expect(renderWidget).toHaveBeenCalledTimes(2))
  act(() => widget().callback('new-token'))
  expect(screen.getByRole('button', { name: 'Sign in' })).toBeEnabled()
})

it('updates a password only after verifying the recovery session, without another challenge', async () => {
  configureTurnstile()
  auth.getSession.mockResolvedValue({ data: { session }, error: null })
  auth.getUser.mockResolvedValue(verifiedUser)
  const target = '/auth/complete?next=%2Finvite'
  render(<AuthWrapper view="update_password" redirectTo={target} />)
  fireEvent.change(await screen.findByLabelText('New password'), { target: { value: password } })
  expect(renderWidget).not.toHaveBeenCalled()
  expect(router.replace).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Update password' }))
  await waitFor(() => expect(router.replace).toHaveBeenCalledWith(`http://localhost:3000${target}`))
  expect(auth.updateUser).toHaveBeenCalledWith({ password })
})

it('does not show the update form when the session is revoked', async () => {
  auth.getSession.mockResolvedValue({ data: { session }, error: null })
  render(<AuthWrapper view="update_password" />)
  expect(await screen.findByRole('alert')).toHaveTextContent('Open a password reset link')
  expect(screen.queryByLabelText('New password')).not.toBeInTheDocument()
})

it.each(['sign_in', 'sign_up'] as const)('redirects a verified existing session before rendering %s', async (view) => {
  configureTurnstile()
  auth.getSession.mockResolvedValue({ data: { session }, error: null })
  auth.getUser.mockResolvedValue(verifiedUser)
  render(<AuthWrapper view={view} redirectTo="/dashboard" />)
  await waitFor(() => expect(router.replace).toHaveBeenCalledWith('http://localhost:3000/dashboard'))
  expect(screen.queryByLabelText('Email address')).not.toBeInTheDocument()
  expect(renderWidget).not.toHaveBeenCalled()
})

it('does not block the auth lock or route a restored but revoked session; a new sign-in still works', async () => {
  const restored = Promise.withResolvers<{ data: { session: Session }; error: null }>()
  auth.getSession.mockReturnValue(restored.promise)
  auth.getUser.mockResolvedValueOnce(revokedUser).mockResolvedValueOnce(verifiedUser)
  render(<AuthWrapper redirectTo={continuation} />)
  // Supabase awaits its listeners while holding the auth lock.
  expect(notify('SIGNED_IN', session)).toBeUndefined()
  restored.resolve({ data: { session }, error: null })
  expect(await screen.findByLabelText('Email address')).toBeVisible()
  expect(auth.getUser).toHaveBeenCalledTimes(1)
  expect(router.replace).not.toHaveBeenCalled()
  notify('TOKEN_REFRESHED', session)
  notify('SIGNED_IN', null)
  expect(auth.getUser).toHaveBeenCalledTimes(1)
  notify('SIGNED_IN', session)
  await waitFor(() => expect(router.replace).toHaveBeenCalledWith(continuation))
})

it('coalesces verification when a SIGNED_IN event overlaps the initial check', async () => {
  const verification = Promise.withResolvers<typeof verifiedUser>()
  auth.getSession.mockResolvedValue({ data: { session }, error: null })
  auth.getUser.mockReturnValue(verification.promise)
  const { unmount } = render(<AuthWrapper />)
  await waitFor(() => expect(auth.getUser).toHaveBeenCalledTimes(1))
  notify('SIGNED_IN', session)
  verification.resolve(verifiedUser)
  await waitFor(() => expect(router.replace).toHaveBeenCalledWith(callbackUrl))
  expect(auth.getUser).toHaveBeenCalledTimes(1)
  expect(router.replace).toHaveBeenCalledTimes(1)
  unmount()
  expect(unsubscribe).toHaveBeenCalledTimes(1)
})

it('renders an unavailable state without runtime config', () => {
  delete window.__MINDROOM_CONFIG__
  render(<AuthWrapper />)
  expect(screen.getByText('Sign in is not available yet.')).toBeVisible()
  expect(createClient).not.toHaveBeenCalled()
})

it('hydrates before checking browser-only runtime config, without a markup mismatch', async () => {
  const container = document.createElement('div')
  document.body.appendChild(container)
  delete window.__MINDROOM_CONFIG__
  container.innerHTML = renderToString(<AuthWrapper view="sign_up" />)
  window.__MINDROOM_CONFIG__ = { ...runtimeConfig!, supabaseUrl: '', supabaseAnonKey: '' }
  const onRecoverableError = jest.fn()
  let root: ReturnType<typeof hydrateRoot> | undefined
  await act(async () => { root = hydrateRoot(container, <AuthWrapper view="sign_up" />, { onRecoverableError }) })
  expect(within(container).getByText('Account signup is not available yet.')).toBeVisible()
  expect(onRecoverableError).not.toHaveBeenCalled()
  expect(createClient).not.toHaveBeenCalled()
  await act(async () => root?.unmount())
  container.remove()
})
