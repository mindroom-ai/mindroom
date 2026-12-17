import type { AuthChangeEvent } from '@supabase/supabase-js'
import { createServerClientSupabase } from '@/lib/supabase/server'
import { GET } from '../route'

jest.mock('@/lib/supabase/server', () => ({ createServerClientSupabase: jest.fn() }))
jest.mock('@/lib/runtime-config', () => ({
  ...jest.requireActual('@/lib/runtime-config'),
  getServerRuntimeConfig: () => ({ apiUrl: 'https://api.example.test', platformDomain: 'example.test' }),
}))

it.each([
  ['PASSWORD_RECOVERY', '/auth/reset-password'],
  ['SIGNED_IN', '/auth/complete'],
] as const)('routes %s from the PKCE exchange while retaining the invite continuation', async (event, destination) => {
  let notify: (event: AuthChangeEvent) => void
  const unsubscribe = jest.fn()
  const exchangeCodeForSession = jest.fn(async () => {
    expect(notify(event)).toBeUndefined()
    return { error: null }
  })
  jest.mocked(createServerClientSupabase).mockImplementation(jest.fn().mockResolvedValue({
    auth: {
      exchangeCodeForSession,
      getSession: jest.fn().mockResolvedValue({ data: { session: null } }),
      onAuthStateChange: (callback: typeof notify) => {
        notify = callback
        return { data: { subscription: { unsubscribe } } }
      },
    },
  }))
  const next = 'https://api.example.test/invite/fixture'
  const url = new URL('https://app.example.test/auth/callback?code=fixture-code')
  url.searchParams.set('next', next)
  const response = await GET(new Request(url))
  const location = new URL(response.headers.get('location')!)
  expect(location.pathname).toBe(destination)
  expect(location.searchParams.get('next')).toBe(next)
  expect(exchangeCodeForSession).toHaveBeenCalledWith('fixture-code')
  expect(unsubscribe).toHaveBeenCalledTimes(1)
})
