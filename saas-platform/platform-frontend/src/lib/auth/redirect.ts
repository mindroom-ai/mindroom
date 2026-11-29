const DEFAULT_REDIRECT = '/dashboard'

// Tenant instances serve their own content on other subdomains, so only the platform's own hosts are trusted.
function isAllowedPlatformHost(hostname: string, platformDomain: string): boolean {
  const domain = platformDomain.trim().toLowerCase()
  const host = hostname.toLowerCase()
  return Boolean(domain && (host === `app.${domain}` || host === `api.${domain}`))
}

function leavesPlatformOrigin(target: string): boolean {
  // The WHATWG URL parser removes ASCII tab and newline before parsing, so "/\t/evil.example"
  // resolves to the scheme-relative "//evil.example". Reject every C0 control character instead
  // of replaying that removal, since no redirect target needs one.
  if ([...target].some((character) => character < ' ')) {
    return true
  }
  return target.replaceAll('\\', '/').startsWith('//')
}

/** Restrict post-auth redirects to local paths or HTTPS URLs on the platform's app and API hosts. */
export function sanitizePostAuthRedirect(
  target: string | null | undefined,
  platformDomain = '',
  fallback = DEFAULT_REDIRECT,
): string {
  if (typeof target !== 'string' || !target || leavesPlatformOrigin(target)) {
    return fallback
  }

  if (target.startsWith('/')) {
    return target
  }

  try {
    const url = new URL(target)
    if (
      url.protocol === 'https:' &&
      !url.username &&
      !url.password &&
      isAllowedPlatformHost(url.hostname, platformDomain)
    ) {
      return url.toString()
    }
  } catch {
    return fallback
  }

  return fallback
}

/** Keep only a valid continuation on links between the login and signup pages. */
export function authPageRedirect(target: string | undefined, platformDomain: string) {
  const allowed = sanitizePostAuthRedirect(target, platformDomain, '')
  return {
    nextTarget: allowed || DEFAULT_REDIRECT,
    switchQuery: allowed ? `?redirect_to=${encodeURIComponent(allowed)}` : '',
  }
}
