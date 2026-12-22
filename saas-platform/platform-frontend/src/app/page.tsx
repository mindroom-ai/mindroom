'use client'

import Link from 'next/link'
import { Fragment, type CSSProperties, type ReactNode, useEffect, useRef, useState } from 'react'
import { DarkModeToggle } from '@/components/DarkModeToggle'
import { PaintedHouse } from '@/components/landing/PaintedHouse'
import { ProductFilm } from '@/components/landing/ProductFilm'
import { ProductPreview } from '@/components/landing/ProductPreview'
import { PlausibleAnalytics } from '@/components/PlausibleAnalytics'
import { AgentAvatar, type AvatarName } from '@/components/landing/AgentAvatar'
import { MindRoomLogo } from '@/components/MindRoomLogo'
import { useLiquidGlass } from '@/components/glass/useLiquidGlass'
import { buildChatLoginUrl } from '@/lib/chat'
import { loadInstance } from '@/lib/instance-resource'
import { createClient } from '@/lib/supabase/client'
import {
  ArrowRight,
  Check,
  Copy,
  Globe,
  Laptop,
  Menu,
  MessageSquare,
  Server,
  Smartphone,
  SquareTerminal,
  TabletSmartphone,
  X,
  type LucideIcon,
} from 'lucide-react'

type UseCase = { text: string; avatar: AvatarName }

type Reason = {
  title: string
  body: string
  image: string
  wall: string
  ink: 'dark' | 'light'
  layout?: 'wide' | 'flip'
  href: string
}

const docsUrl = 'https://docs.mindroom.chat/'
const githubUrl = 'https://github.com/mindroom-ai/mindroom'
const installGuideUrl = `${docsUrl}getting-started/`
const showcaseUrl = `${docsUrl}showcase/`
const chatUrl = 'https://chat.mindroom.chat'
const macAppUrl = `${docsUrl}installation/macos-app/`

type InstallOption = {
  label: string
  icon: LucideIcon
  command: string
  note: ReactNode
  steps: [title: string, body: string][]
  guide: { href: string; label: string }
}

const installOptions: InstallOption[] = [
  {
    label: 'Terminal',
    icon: SquareTerminal,
    command: 'uvx mindroom run',
    note: (
      <>
        Needs{' '}
        <a href="https://docs.astral.sh/uv/getting-started/installation/" className="underline underline-offset-3 hover:text-white">
          uv
        </a>{' '}
        and a model: an API key, a subscription login, or a local model.
      </>
    ),
    steps: [
      ['Run MindRoom on your computer', 'One command installs it with a starter agent.'],
      ['Approve the pairing link', 'Sign in to MindRoom Chat in your browser and approve it, and MindRoom starts your agents.'],
    ],
    guide: { href: installGuideUrl, label: 'Read the install guide' },
  },
  {
    label: 'macOS app',
    icon: Laptop,
    command: 'brew install --cask mindroom-ai/tap/mindroom',
    note: 'Needs an Apple silicon Mac with macOS 14 or later.',
    steps: [
      ['Open the MindRoom app', 'It installs MindRoom and offers one-click local models.'],
      ['Connect your chat account', 'Approve the pairing link without leaving the app, then click Install and Start Agents to run them in the background.'],
    ],
    guide: { href: macAppUrl, label: 'Read the macOS app guide' },
  },
]

const chatApps: { label: string; href: string; icon: LucideIcon }[] = [
  { label: 'Web', href: chatUrl, icon: Globe },
  { label: 'Mac', href: macAppUrl, icon: Laptop },
  { label: 'iPhone & iPad', href: 'https://apps.apple.com/us/app/mindroom-ai/id6760272172', icon: TabletSmartphone },
  { label: 'Android', href: 'https://play.google.com/store/apps/details?id=com.mindroom_ai.app', icon: Smartphone },
]

const navLinks = [
  { href: '#why', label: 'Why MindRoom' },
  { href: '#self-host', label: 'Self-host' },
]

const menuLinks: { href: string; label: string; external?: boolean; newTab?: boolean }[] = [
  { href: chatUrl, label: 'Open MindRoom Chat', external: true },
  ...navLinks,
  { href: showcaseUrl, label: 'Showcase', external: true },
  { href: docsUrl, label: 'Docs', external: true },
  { href: githubUrl, label: 'GitHub', external: true, newTab: true },
  { href: '/auth/login', label: 'Sign in' },
]

const heroFacts = ['Open source, Apache 2.0', 'Any model, local or cloud', 'Self-host the whole stack']

const personalUses: UseCase[] = [
  { text: 'Plan a family trip, from flights to a packing list.', avatar: 'helper' },
  { text: 'Keep your calendar, reminders, and to-do lists in order, by voice.', avatar: 'planner' },
  { text: 'Keep notes, a journal, and memories you can find months later.', avatar: 'writer' },
  { text: 'Follow the topics you care about, with a digest only when something is new.', avatar: 'news' },
  { text: 'Look after your homelab and smart home, with approval for the actions you choose.', avatar: 'home' },
  { text: 'Build quick tools and scripts in the agent’s own workspace.', avatar: 'builder' },
]

const workUses: UseCase[] = [
  { text: 'Find anything across email, chat, documents, tickets, and code, with sources.', avatar: 'research' },
  { text: 'Get a morning briefing, or a summary of your week before a one-on-one.', avatar: 'general' },
  { text: 'Write status updates from what actually happened in chat and the tracker.', avatar: 'summary' },
  { text: 'Turn a question into a report or a presentation built from your own documents.', avatar: 'data' },
  { text: 'Triage the inbox and draft emails, approving each one before it is sent.', avatar: 'email' },
  { text: 'Join a new team and ask its agent how the work fits together.', avatar: 'router' },
]

const reasons: Reason[] = [
  {
    title: 'Memory that keeps improving',
    body: 'Agents keep what matters from every conversation, get better as more people use them, and can turn work they repeat into reusable skills.',
    image: '/house/attic.avif',
    wall: '#43294d',
    ink: 'light',
    layout: 'wide',
    href: `${docsUrl}#they-remember-and-keep-improving`,
  },
  {
    title: 'Connected to your tools and documents',
    body: 'Personal agents and shared team agents connect to 100+ tools, including email, calendar, Slack, Jira, GitHub, and any MCP server, and search your own documents. Even from a server across the world, they can use a computer you pair.',
    image: '/house/workshop.avif',
    wall: '#2a5a90',
    ink: 'light',
    href: `${docsUrl}#agents-that-know-you-and-your-work`,
  },
  {
    title: 'Works where you already are',
    body: 'Bridges bring the same agents to Slack, Telegram, WhatsApp, and Discord, and an MCP gateway brings them to Claude Code and Codex.',
    image: '/house/hall.avif',
    wall: '#74b8ad',
    ink: 'dark',
    href: `${docsUrl}#works-where-you-already-are`,
  },
  {
    title: 'A chat app built for agents',
    body: 'MindRoom builds its own client for the web, Mac, iPhone, iPad, and Android, so agents can show live tool traces, ask for approval, open interactive canvases, join voice calls, and work in a real browser you can take over.',
    image: '/house/living-room.avif',
    wall: '#8f3f4e',
    ink: 'light',
    href: `${docsUrl}#a-chat-app-built-for-agents`,
  },
  {
    title: 'Safe to give real access',
    body: 'One-tap approval for the actions you choose, sandboxed code execution (on by default in hosted MindRoom), and opt-in end-to-end encryption on Matrix, the open standard governments use for secure messaging.',
    image: '/house/front-door.avif',
    wall: '#e3a541',
    ink: 'dark',
    href: `${docsUrl}#safe-to-give-real-access`,
  },
  {
    title: 'Private where it matters',
    body: 'Pick a model per agent: a local one for your most personal data, a frontier one for coding. With local memory and your own server, nothing that agent sees leaves your home, and what you tell a private agent stays out of shared ones.',
    image: '/house/bedroom.avif',
    wall: '#1c4550',
    ink: 'light',
    layout: 'flip',
    href: `${docsUrl}#private-where-it-matters`,
  },
]

const footerLinks = [
  { href: docsUrl, label: 'Docs' },
  { href: installGuideUrl, label: 'Install guide' },
  { href: showcaseUrl, label: 'Showcase' },
  { href: `${docsUrl}architecture/security-posture/`, label: 'Security' },
  { href: githubUrl, label: 'GitHub' },
  { href: 'https://pypi.org/project/mindroom/', label: 'PyPI' },
]

const titleClass = 'font-display font-bold leading-[1.02] tracking-[-0.035em] text-balance'
const ctaClass = 'items-center justify-center gap-2 whitespace-nowrap font-[650] transition-colors'
const primaryCtaClass = 'bg-brand-600 text-white hover:bg-brand-700 dark:bg-brand-400 dark:text-brand-950 dark:hover:bg-brand-300'
const secondaryCtaClass = 'bg-white/55 hover:bg-white/75 dark:bg-white/10 dark:ring-1 dark:ring-white/20 dark:ring-inset dark:hover:bg-white/15'
const heroCtaClass = `inline-flex ${ctaClass} h-[50px] rounded-[14px] px-[22px]`
const navCtaClass = `${ctaClass} h-10 rounded-xl px-3 text-[15px] sm:px-4`
const textLinkClass = 'inline-flex items-center gap-1 text-sm font-semibold text-brand-700 hover:text-brand-800 dark:text-brand-300 dark:hover:text-brand-200'

function SectionHeading({ title, body, className }: { title: string; body: string; className: string }) {
  return (
    <>
      <h2 className={`${titleClass} text-[clamp(2.2rem,4vw,3.6rem)] ${className}`}>{title}</h2>
      <p className="text-pretty mt-5 max-w-[620px] text-[19px] leading-[1.55] text-brand-950/75 dark:text-brand-100/75">{body}</p>
    </>
  )
}

function CopyCommand({ command, large = false }: { command: string; large?: boolean }) {
  const [copied, setCopied] = useState(false)
  const commandRef = useRef<HTMLSpanElement>(null)

  useEffect(() => {
    if (!copied) return
    const timer = setTimeout(() => setCopied(false), 2000)
    return () => clearTimeout(timer)
  }, [copied])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(command)
      setCopied(true)
    } catch {
      // Browsers can refuse clipboard access, so select the command for a manual copy instead.
      if (commandRef.current) window.getSelection()?.selectAllChildren(commandRef.current)
    }
  }

  return (
    <div
      className={`flex items-center justify-between gap-3 ${large ? '' : 'rounded-md bg-[#07111d] py-2 pr-2 pl-4'}`}
    >
      <pre className={`min-w-0 overflow-x-auto whitespace-pre-wrap font-mono text-gray-100 ${large ? 'text-[17px]' : 'text-sm'}`}>
        <code>
          <span className="select-none text-brand-300">$ </span>
          <span ref={commandRef}>
            {/* Wrap long commands only between words, never at a hyphen. */}
            {command.split(' ').map((word, index) => (
              <Fragment key={index}>
                {index > 0 && ' '}
                <span className="whitespace-nowrap">{word}</span>
              </Fragment>
            ))}
          </span>
        </code>
      </pre>
      <button
        type="button"
        onClick={copy}
        aria-label={copied ? 'Copied' : 'Copy command'}
        className={`inline-flex shrink-0 cursor-pointer items-center gap-1.5 font-semibold transition active:scale-95 ${
          large ? 'h-10 rounded-[11px] px-3.5 text-sm' : 'h-8 rounded-md px-2.5 text-xs'
        } ${copied ? 'bg-emerald-400/15 text-emerald-300' : `text-white hover:bg-white/20 ${large ? 'bg-white/10' : ''}`}`}
      >
        {copied ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
        <span aria-live="polite">{copied ? 'Copied' : 'Copy'}</span>
      </button>
    </div>
  )
}

function ChatAppLinks() {
  return (
    <ul className="mt-3 flex flex-wrap gap-2" aria-label="MindRoom Chat apps">
      {chatApps.map(({ label, href, icon: Icon }) => (
        <li key={label}>
          <a
            href={href}
            className="inline-flex items-center gap-1.5 rounded-md border border-gray-950/10 bg-white/50 px-2.5 py-1 text-xs font-medium text-gray-700 transition-colors hover:border-gray-950/20 hover:text-gray-950 dark:border-white/12 dark:bg-white/5 dark:text-gray-200 dark:hover:border-white/24 dark:hover:text-white"
          >
            <Icon className="h-3.5 w-3.5" />
            {label}
          </a>
        </li>
      ))}
    </ul>
  )
}

function RunItYourself() {
  const [option, setOption] = useState(installOptions[0])
  const steps = [...option.steps, ['Talk to your agents', 'In MindRoom Chat on the web or in the native apps.']]
  const glass = useLiquidGlass<HTMLDivElement>()

  return (
    <div ref={glass} className="liquid-glass relative overflow-hidden rounded-2xl" style={{ '--glass-container': '#1d2d45' } as CSSProperties}>
      <div className="border-b border-gray-950/8 px-5 py-5 dark:border-white/10 sm:px-6">
        <div className="flex items-center gap-3">
          <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-brand-100 text-brand-700 dark:bg-brand-400/15 dark:text-brand-300">
            <Laptop className="h-5 w-5" />
          </span>
          <h3 className="text-lg font-semibold text-gray-950 dark:text-white">Your computer + MindRoom Chat</h3>
        </div>
        <p className="text-pretty mt-3 text-sm leading-6 text-gray-600 dark:text-gray-300">Run the backend on your machine with one command and pair it with MindRoom Chat. Your agents, memory, and keys live on your machine, and there is no server to run.</p>
      </div>
      <div className="p-5 sm:p-6">
        <div role="group" aria-label="Install with" className="mb-4 inline-flex rounded-lg bg-gray-950/5 p-1 dark:bg-white/8">
          {installOptions.map((item) => {
            const ItemIcon = item.icon
            const selected = item === option
            return (
              <button
                key={item.label}
                type="button"
                aria-pressed={selected}
                onClick={() => setOption(item)}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${
                  selected ? 'bg-white text-gray-950 shadow-sm dark:bg-white/14 dark:text-white' : 'text-gray-600 hover:text-gray-950 dark:text-gray-300 dark:hover:text-white'
                }`}
              >
                <ItemIcon className="h-3.5 w-3.5" />
                {item.label}
              </button>
            )
          })}
        </div>
        <CopyCommand key={option.label} command={option.command} />
        <p className="text-pretty mt-2 text-xs leading-5 text-gray-500 dark:text-gray-400">{option.note}</p>
        <ol className="mt-6 space-y-5">
          {steps.map(([title, body], index) => (
            <li key={title} className="flex gap-4">
              <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-brand-100 font-mono text-xs font-semibold text-brand-700 dark:bg-brand-400/15 dark:text-brand-300">
                {index + 1}
              </span>
              <div>
                <div className="text-sm font-semibold text-gray-950 dark:text-white">{title}</div>
                <p className="text-pretty mt-1 text-sm leading-6 text-gray-600 dark:text-gray-300">{body}</p>
                {index === steps.length - 1 && <ChatAppLinks />}
              </div>
            </li>
          ))}
        </ol>
        <a href={option.guide.href} className={`mt-6 ${textLinkClass}`}>
          {option.guide.label}
          <ArrowRight className="h-4 w-4" />
        </a>
      </div>
    </div>
  )
}

function UseCaseList({ title, items }: { title: string; items: UseCase[] }) {
  return (
    <div className="mt-[72px]">
      <h3 className={`${titleClass} text-[26px]`}>{title}</h3>
      <ul aria-label={title} className="mt-[22px] grid grid-cols-2 items-start gap-x-[18px] gap-y-6 sm:grid-cols-3 sm:gap-[22px] lg:grid-cols-6">
        {items.map((item) => (
          <li key={item.text}>
            <AgentAvatar name={item.avatar} size="100%" className="aspect-square" />
            <p className="text-pretty mt-3.5 text-[15.5px] leading-[1.45] text-brand-950/75 dark:text-brand-100/75">{item.text}</p>
          </li>
        ))}
      </ul>
    </div>
  )
}

function PaintedRoom({ reason }: { reason: Reason }) {
  const { title, body, image, wall, ink, layout, href } = reason

  return (
    <article className={`group relative flex flex-col ${layout ? 'lg:col-span-2 lg:grid' : ''} ${layout === 'wide' ? 'lg:grid-cols-[7fr_5fr]' : layout === 'flip' ? 'lg:grid-cols-[5fr_7fr]' : ''} ${ink === 'dark' ? 'text-brand-950 [--focus-ring:var(--color-brand-950)]' : 'text-cream [--focus-ring:var(--color-cream)]'}`}>
      <div className={`overflow-hidden ${layout === 'flip' ? 'lg:order-2' : ''}`}>
        <img
          src={image}
          alt=""
          width={1280}
          height={960}
          loading="lazy"
          decoding="async"
          className={`w-full object-cover object-[50%_60%] motion-safe:transition-transform motion-safe:duration-700 motion-safe:group-hover:scale-[1.03] ${layout ? 'aspect-[16/10] lg:h-full' : 'aspect-[3/2]'}`}
        />
      </div>
      <div style={{ backgroundColor: wall }} className={`paint flex flex-1 flex-col px-6 pt-7 pb-9 ${layout ? 'justify-center lg:px-14 lg:py-12' : 'lg:px-11 lg:pt-9 lg:pb-[46px]'}`}>
        <h3 className={`${titleClass} text-[28px] leading-[1.06] ${layout ? 'lg:text-[42px]' : 'lg:text-[32px]'}`}>
          <a href={href} className="after:absolute after:inset-0 focus-visible:outline-none focus-visible:after:outline-2 focus-visible:after:-outline-offset-4 focus-visible:after:outline-(--focus-ring)">
            {title}
            <ArrowRight aria-hidden="true" className="ml-[0.25em] inline size-[0.7em] align-baseline opacity-75 motion-safe:transition-transform motion-safe:group-hover:translate-x-1" />
          </a>
        </h3>
        <p className={`text-pretty mt-3 max-w-[56ch] text-[17px] leading-[1.58] ${layout ? 'lg:text-lg' : ''}`}>{body}</p>
      </div>
    </article>
  )
}

// A signed-in hosted customer opens chat on their instance's server; on the public one they would get a second account.
function useChatUrl(): string {
  const [url, setUrl] = useState(chatUrl)

  useEffect(() => {
    let active = true
    Promise.resolve()
      .then(() => createClient().auth.getSession())
      .then(({ data: { session } }) => (session ? loadInstance(session.user.id) : null))
      .then((instance) => {
        if (active && instance?.matrix_server_url) setUrl(buildChatLoginUrl(instance.matrix_server_url))
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [])

  return url
}

function MobileMenu({ chatHref }: { chatHref: string }) {
  const [open, setOpen] = useState(false)
  const containerRef = useRef<HTMLDivElement>(null)
  const buttonRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      setOpen(false)
      buttonRef.current?.focus()
    }
    // A tap outside, or keyboard focus moving to a control the open menu would hide, closes it.
    const closeOutside = (event: Event) => {
      if (!containerRef.current?.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener('keydown', closeOnEscape)
    document.addEventListener('pointerdown', closeOutside)
    document.addEventListener('focusin', closeOutside)
    return () => {
      document.removeEventListener('keydown', closeOnEscape)
      document.removeEventListener('pointerdown', closeOutside)
      document.removeEventListener('focusin', closeOutside)
    }
  }, [open])

  const linkClass = 'block rounded-md px-3 py-2.5 text-base font-medium hover:bg-brand-100 dark:hover:bg-white/8'

  return (
    <div ref={containerRef} className="xl:hidden">
      <button
        ref={buttonRef}
        type="button"
        aria-label="Menu"
        aria-expanded={open}
        aria-controls={open ? 'mobile-menu' : undefined}
        onClick={() => setOpen(!open)}
        className="flex size-9 items-center justify-center rounded-md transition-colors hover:bg-white/55 dark:hover:bg-white/10"
      >
        {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
      </button>
      {open && (
        <div id="mobile-menu" className="absolute inset-x-0 top-full max-h-[calc(100dvh-72px)] overflow-y-auto overscroll-contain border-b border-brand-950/12 bg-brand-50 px-4 py-3 shadow-lg dark:border-white/15 dark:bg-night">
          {menuLinks.map((link) =>
            link.external ? (
              <a
                key={link.label}
                href={link.href === chatUrl ? chatHref : link.href}
                onClick={() => setOpen(false)}
                className={linkClass}
                {...(link.newTab ? { target: '_blank', rel: 'noopener noreferrer' } : {})}
              >
                {link.label}
              </a>
            ) : (
              <Link key={link.label} href={link.href} onClick={() => setOpen(false)} className={linkClass}>
                {link.label}
              </Link>
            ),
          )}
        </div>
      )}
    </div>
  )
}

export default function LandingPage() {
  const chatHref = useChatUrl()

  return (
    <main className="min-h-screen bg-brand-50 text-brand-950 [--focus-ring:var(--color-brand-950)] dark:bg-night dark:text-brand-50 dark:[--focus-ring:var(--color-brand-300)]">
      <PlausibleAnalytics />
      <nav className="landing-nav sticky top-0 z-50 flex h-[72px] items-center border-b border-brand-950/12 bg-brand-50/85 backdrop-blur-lg dark:border-white/14 dark:bg-night/85">
        <div className="mx-auto max-w-7xl px-5 lg:px-8 flex w-full items-center gap-2 sm:gap-6">
          <div className="flex flex-1 items-center">
            <Link href="/" className="group flex items-center gap-2 sm:gap-3" aria-label="MindRoom home">
              <MindRoomLogo className="transition-transform duration-200 group-hover:scale-105" size={38} />
              <span className="font-display text-lg font-bold tracking-tight sm:text-xl max-[359px]:sr-only">MindRoom</span>
            </Link>
          </div>
          <div className="hidden items-center gap-6 xl:flex">
            {navLinks.map((link) => (
              <Link key={link.href} href={link.href} className="text-[15px] font-[550] whitespace-nowrap hover:underline hover:underline-offset-4">
                {link.label}
              </Link>
            ))}
            <a href={showcaseUrl} className="text-[15px] font-[550] whitespace-nowrap hover:underline hover:underline-offset-4">
              Showcase
            </a>
            <a href={docsUrl} className="text-[15px] font-[550] whitespace-nowrap hover:underline hover:underline-offset-4">
              Docs
            </a>
            <a href={githubUrl} target="_blank" rel="noopener noreferrer" className="text-[15px] font-[550] whitespace-nowrap hover:underline hover:underline-offset-4">
              GitHub
            </a>
          </div>
          <div className="flex flex-1 items-center justify-end gap-1 sm:gap-3">
            <a href={docsUrl} className="hidden rounded-md px-3 py-2 text-[15px] font-[550] whitespace-nowrap hover:underline hover:underline-offset-4 sm:inline-flex xl:hidden">
              Docs
            </a>
            <a href={githubUrl} target="_blank" rel="noopener noreferrer" className="hidden rounded-md px-3 py-2 text-[15px] font-[550] whitespace-nowrap hover:underline hover:underline-offset-4 lg:inline-flex xl:hidden">
              GitHub
            </a>
            <DarkModeToggle />
            <Link href="/auth/login" className="hidden whitespace-nowrap rounded-md px-3 py-2 text-[15px] font-[550] hover:bg-white/55 dark:hover:bg-white/10 md:inline-flex">
              Sign in
            </Link>
            <a href={chatHref} className={`hidden sm:inline-flex ${navCtaClass} ${secondaryCtaClass}`}>
              <MessageSquare className="h-4 w-4" />
              Open Chat
            </a>
            <a href={installGuideUrl} className={`inline-flex ${navCtaClass} ${primaryCtaClass}`}>
              Get started
              <ArrowRight className="hidden h-4 w-4 sm:block" />
            </a>
            <MobileMenu chatHref={chatHref} />
          </div>
        </div>
      </nav>

      <section className="paint relative -mt-[72px] overflow-hidden bg-[#b99ed4] dark:bg-[#10102e]">
        <div className="relative flow-root lg:min-h-[max(49.5vw,min(100svh_-_62px,72vw))]">
          <div className="mx-auto max-w-7xl px-5 lg:px-8 pointer-events-none relative z-10">
            <div className="pointer-events-auto pt-28 lg:w-[min(590px,42vw)] lg:pb-10">
              <h1 className={`${titleClass} text-[clamp(2.6rem,4.45vw,4.35rem)]`}>
                AI agents that know you and your work, in a chat app anyone can use.
              </h1>
              <p className="text-pretty mt-5 max-w-[530px] text-lg leading-[1.55]">
                A personal agent for your calendar, notes, trips, and homelab, and shared agents for your team&apos;s email, documents, and code.
                Pick a local model for your private life or a frontier model for hard problems.
              </p>
              <div className="mt-[26px] max-w-[480px] rounded-[18px] bg-brand-950 pt-2 pr-2 pb-3.5 pl-5 text-white [--focus-ring:var(--color-brand-200)] dark:bg-[#0a0920] dark:ring-1 dark:ring-white/15 dark:ring-inset">
                <CopyCommand command={installOptions[0].command} large />
                <p className="text-pretty mt-1 pr-3 text-sm leading-[1.45] text-brand-200/90">{installOptions[0].note}</p>
              </div>
              <div className="mt-4 flex flex-wrap gap-3">
                <a href={installGuideUrl} className={`${heroCtaClass} ${primaryCtaClass}`}>
                  Get started
                  <ArrowRight className="h-4 w-4" />
                </a>
                <a href={githubUrl} target="_blank" rel="noopener noreferrer" className={`${heroCtaClass} ${secondaryCtaClass}`}>
                  View on GitHub
                </a>
              </div>
            </div>
          </div>
          <PaintedHouse />
        </div>
        <div className="paint bg-[#382c26] text-[15px] font-[550] text-cream [--focus-ring:var(--color-cream)] dark:bg-[#251e1c]">
          <div className="mx-auto max-w-7xl px-5 lg:px-8 flex flex-wrap items-center justify-between gap-x-7 gap-y-2 pt-[5.5rem] pb-[22px] sm:pt-[18px]">
            <ul className="flex flex-wrap gap-x-7 gap-y-2">
              {heroFacts.map((fact) => <li key={fact}>{fact}</li>)}
            </ul>
            <p>
              Already have agents?{' '}
              <a href={chatHref} className="font-[650] underline decoration-cream/40 underline-offset-4 hover:decoration-cream">
                Open MindRoom Chat
              </a>
            </p>
          </div>
        </div>
      </section>

      <section id="use-cases" className="scroll-mt-[72px] py-20 lg:pt-32 lg:pb-[136px]">
        <div className="mx-auto max-w-7xl px-5 lg:px-8">
          <SectionHeading
            title="Your assistant at home, your team's memory at work."
            body="Personal agents for your own life and shared agents for your team, each with its own model, memory, and access."
            className="max-w-[15ch]"
          />
          <div className="mt-14">
            <ProductFilm cover={<ProductPreview />} />
          </div>
          <UseCaseList title="Personal" items={personalUses} />
          <UseCaseList title="Work" items={workUses} />
        </div>
      </section>

      <section id="why" className="scroll-mt-[72px]">
        <div className="mx-auto max-w-7xl px-5 lg:px-8 pb-14">
          <SectionHeading
            title="Agents that remember and stay yours."
            body="MindRoom builds the whole stack, from the chat app to the server to the AI backend, so it can be private, extensible, and built for agents from end to end."
            className="max-w-[14ch]"
          />
        </div>
        <div className="grid gap-4 bg-[#0f3a4d] bg-[url('/house/beam.avif')] bg-size-[1512px_53px] bg-repeat pt-4 lg:grid-cols-2">
          {reasons.map((reason) => <PaintedRoom key={reason.href} reason={reason} />)}
        </div>
      </section>

      <section id="self-host" className="dark relative scroll-mt-[72px] overflow-hidden bg-[#0a1a2b] text-cream [--focus-ring:var(--color-cream)]">
        <div className="mx-auto max-w-7xl px-5 lg:px-8 relative z-10 pt-[104px]">
          <h2 className={`${titleClass} max-w-[21ch] text-[clamp(2.2rem,4vw,3.6rem)]`}>Start on your laptop, grow to your own servers.</h2>
          <p className="text-pretty mt-5 max-w-[620px] text-[19px] leading-[1.55] text-cream/80">
            MindRoom is open source under the Apache 2.0 license, and every option runs the same software.
          </p>
        </div>
        <img src="/house/cellar.avif" alt="" width={2560} height={989} loading="lazy" decoding="async" className="-mt-6 w-[max(100%,900px)] max-w-none [mask-image:linear-gradient(transparent,#000_34%,#000_82%,transparent)]" />
        <div className="mx-auto max-w-7xl px-5 lg:px-8 relative -mt-[76px] pb-32">
          <div className="grid gap-7 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)] lg:items-start lg:gap-14">
            <RunItYourself />
            <div className="lg:pt-[104px]">
              <article>
                <div className="flex items-center gap-3">
                  <Server className="h-5 w-5 shrink-0 text-brand-300" />
                  <h3 className={`${titleClass} text-[26px]`}>Everything on your servers</h3>
                </div>
                <p className="text-pretty mt-3 text-[17px] leading-[1.58] text-cream/80">
                  Run the Matrix server, the chat app, and MindRoom yourself with Docker Compose, or on Kubernetes with the Helm charts.
                </p>
                <a href={`${docsUrl}deployment/`} className={`mt-4 ${textLinkClass}`}>
                  Deployment guide
                  <ArrowRight className="h-4 w-4" />
                </a>
                <p className="text-pretty mt-6 text-sm text-cream/80">
                  Need help with an on-premises deployment?{' '}
                  <a href="mailto:sales@mindroom.chat" className={textLinkClass}>Email sales@mindroom.chat</a>
                </p>
              </article>
              <p id="hosted" className="text-pretty mt-7 scroll-mt-24 text-sm leading-6 text-cream/80">
                Hosted MindRoom isn’t accepting new customers.{' '}
                <Link href="/auth/login" className={textLinkClass}>Sign in</Link> to your existing workspace.
              </p>
            </div>
          </div>
        </div>
      </section>

      <section className="grid overflow-hidden bg-dusk-ground text-cream [--focus-ring:var(--color-cream)]">
        <img src="/house/dusk.avif" alt="" width={2560} height={1097} loading="lazy" decoding="async" className="col-start-1 row-start-1 h-[680px] w-full object-cover object-[77%_100%] [mask-image:linear-gradient(transparent,#000_16%,#000_88%,transparent)] lg:aspect-[3024/1296] lg:h-auto" />
        <div className="relative col-start-1 row-start-1 self-start">
          <div className="mx-auto max-w-7xl px-5 lg:px-8 pt-14 lg:pt-[4vw]">
            <h2 className={`${titleClass} text-[clamp(2.6rem,5.4vw,5rem)]`}>
              Run MindRoom<br />today.
            </h2>
            <p className="text-pretty mt-4 text-xl">Install it on your computer with one command.</p>
            <div className="mt-[30px] flex flex-wrap gap-3">
              <a href={installGuideUrl} className={`${heroCtaClass} bg-cream text-brand-950 hover:bg-white`}>
                Get started
              </a>
              <a href={githubUrl} target="_blank" rel="noopener noreferrer" className={`${heroCtaClass} bg-brand-950/60 text-cream ring-1 ring-cream/30 ring-inset hover:bg-brand-950/75`}>
                View on GitHub
              </a>
            </div>
          </div>
        </div>
      </section>

      <footer className="paint bg-dusk-ground pt-7 pb-12 text-[15px] text-cream/75 [--focus-ring:var(--color-cream)]">
        <div className="mx-auto max-w-7xl px-5 lg:px-8 flex flex-wrap items-center justify-between gap-6">
          <div className="flex items-center gap-3">
            <MindRoomLogo size={24} />
            <span>MindRoom is open source under the Apache 2.0 license.</span>
          </div>
          <div className="flex flex-wrap gap-x-6 gap-y-2">
            {footerLinks.map((link) => (
              <a key={link.label} href={link.href} className="hover:text-cream">
                {link.label}
              </a>
            ))}
            <Link href="/privacy" className="hover:text-cream">Privacy</Link>
            <Link href="/terms" className="hover:text-cream">Terms</Link>
            <Link href="/auth/login" className="hover:text-cream">Sign in</Link>
          </div>
        </div>
      </footer>
    </main>
  )
}
