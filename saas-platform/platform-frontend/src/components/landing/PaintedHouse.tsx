'use client'

import { type CSSProperties, type KeyboardEvent, useId, useState } from 'react'
import { AgentAvatar, type AvatarName } from './AgentAvatar'

type Room = {
  bounds: [left: number, top: number, width: number, height: number]
  agent: string
  avatar: AvatarName
  place: string
  line: string
  reply: string
  answer: string
}

const rooms = {
  attic: {
    bounds: [2.7, 0, 94, 22.4],
    agent: 'Mind',
    avatar: 'mind',
    place: 'in the attic',
    line: 'You packed too light for Norway last May. I kept the list.',
    reply: 'Use it this time',
    answer: 'Done. Wool socks are at the top.',
  },
  study: {
    bounds: [0, 24.2, 52, 19.5],
    agent: 'Research',
    avatar: 'research',
    place: 'in the study',
    line: 'Three sources agree. The fourth is from 2019, so I left it out.',
    reply: 'Find a newer one',
    answer: 'Found one from last month. It agrees with the other three.',
  },
  hall: {
    bounds: [53.9, 24.2, 46.1, 19.5],
    agent: 'Calls',
    avatar: 'phone',
    place: 'in the hall',
    line: 'Call me from the car. I will write it all down.',
    reply: 'Call now',
    answer: 'Got it: oat milk, the plumber at nine, a gift for Grandma. It is all in your notes.',
  },
  kitchen: {
    bounds: [0, 45.4, 40, 19.6],
    agent: 'Planner',
    avatar: 'planner',
    place: 'in the kitchen',
    line: 'Swimming moved to Friday, so I shifted the dentist. Shall I tell Sam?',
    reply: 'Yes, tell Sam',
    answer: 'Done. Sam says Friday works.',
  },
  living: {
    bounds: [41.7, 45.4, 58.3, 19.6],
    agent: 'Trips',
    avatar: 'helper',
    place: 'in the living room',
    line: 'Day three looks wet, so I added raincoats to the packing list.',
    reply: 'Plan something indoors',
    answer: 'The glass museum is on day three now.',
  },
  mail: {
    bounds: [0, 66.5, 40, 18.2],
    agent: 'Email',
    avatar: 'email',
    place: 'in the mail room',
    line: 'Nine new messages, two need you. Both replies are drafted for your OK.',
    reply: 'Approve both',
    answer: 'Sent. The other seven can wait until tomorrow.',
  },
  workshop: {
    bounds: [41.9, 66.5, 58.1, 18.2],
    agent: 'Code',
    avatar: 'code',
    place: 'in the workshop',
    line: 'The backup failed on a full disk. The fix is ready for your approval.',
    reply: 'Approve the fix',
    answer: 'Fixed. Last night’s backup has finished.',
  },
  cellar: {
    bounds: [0, 86.2, 99.6, 13.8],
    agent: 'Home',
    avatar: 'home',
    place: 'in the cellar',
    line: 'Disk two is running warm. I can move the photos tonight if you approve.',
    reply: 'Approve',
    answer: 'Set for two tonight. I will tell you when it is done.',
  },
} satisfies Record<string, Room>

function roomBox({ bounds: [left, top, width, height] }: Room): CSSProperties {
  return { left: `${left}%`, top: `${top}%`, width: `${width}%`, height: `${height}%` }
}

const arrowDirections: Partial<Record<string, -1 | 1>> = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 }
const imageClass = 'absolute inset-0 size-full object-cover'

export function PaintedHouse() {
  const [active, setActive] = useState<Room>(rooms.kitchen)
  const [answered, setAnswered] = useState<Room[]>([])
  const panelId = useId()
  const isAnswered = answered.includes(active)
  const [left, top, width, height] = active.bounds
  const above = top + height / 2 > 50

  function moveFocus(event: KeyboardEvent<HTMLDivElement>) {
    const direction = arrowDirections[event.key]
    if (!direction) return
    const tabs = Array.from(event.currentTarget.querySelectorAll('button'))
    const index = tabs.indexOf(event.target as HTMLButtonElement)
    event.preventDefault()
    tabs[(index + direction + tabs.length) % tabs.length].focus()
  }

  return (
    <div className="house">
      <div className="house-scene relative">
        <div className="pointer-events-none absolute inset-0 [mask-image:linear-gradient(transparent,#000_9%)]">
          <picture>
            <source media="(min-width: 40rem)" srcSet="/house/day.avif" />
            <img
              src="/house/day-tall.avif"
              alt="A painted house cut open to show its rooms: attic, study, hall, kitchen, living room, mail room, workshop, and cellar"
              fetchPriority="high"
              className={`${imageClass} dark:opacity-0 motion-safe:dark:transition-opacity motion-safe:dark:delay-1200 motion-safe:dark:duration-0`}
            />
          </picture>
          <picture>
            <source media="(min-width: 40rem)" srcSet="/house/night.avif" />
            <img src="/house/night-tall.avif" alt="" fetchPriority="low" className={`${imageClass} opacity-0 motion-safe:transition-opacity motion-safe:duration-1200 dark:opacity-100`} />
          </picture>
        </div>
        <div className="house-plan absolute [--focus-ring:var(--color-cream)]" role="tablist" aria-label="Rooms in the house" onKeyDown={moveFocus}>
          {Object.values(rooms).map((room) => (
            <button
              key={room.agent}
              type="button"
              role="tab"
              aria-label={`${room.agent}, ${room.place}`}
              aria-controls={panelId}
              aria-selected={room === active}
              tabIndex={room === active ? 0 : -1}
              onPointerMove={(event) => event.pointerType !== 'touch' && setActive(room)}
              onFocus={() => setActive(room)}
              onClick={() => setActive(room)}
              style={roomBox(room)}
              className={`absolute cursor-pointer rounded-xs [-webkit-tap-highlight-color:transparent] focus-visible:bg-white/25 motion-safe:transition-colors motion-safe:duration-300 ${room === rooms.attic ? '[clip-path:polygon(49.4%_0,100%_100%,0_100%)]' : ''}`}
            />
          ))}
          <svg
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            aria-hidden="true"
            className="pointer-events-none absolute overflow-visible stroke-cream"
            style={roomBox(active)}
          >
            <polygon
              points={active === rooms.attic ? '49.4,0 100,100 0,100' : '0,0 100,0 100,100 0,100'}
              vectorEffect="non-scaling-stroke"
              strokeWidth={2.5}
              strokeLinejoin="round"
              fill="none"
            />
          </svg>
        </div>
      </div>
      <div
        id={panelId}
        className="house-panel paint bg-(--house-ground) [--bubble-card:#fff] dark:[--bubble-card:#211e40]"
        role="tabpanel"
        aria-label={`${active.agent}, ${active.place}`}
        aria-live="polite"
        data-above={above || undefined}
        style={{ '--bx': `${left + width / 2}%`, '--by': `${above ? top : top + height}%`, '--bw': `${width}%` } as CSSProperties}
      >
        <div key={active.agent} className="house-bubble flex gap-3 rounded-[18px] bg-(--bubble-card) pt-3.5 pr-[18px] pb-[15px] pl-3.5 text-[0.9375rem] leading-[1.42] shadow-[0_18px_40px_-12px_#0f0c2a80,0_3px_10px_-4px_#0f0c2a55] motion-safe:animate-rise dark:ring-1 dark:ring-white/15">
          <AgentAvatar name={active.avatar} size={44} />
          <div className="flex min-w-0 flex-1 flex-col items-start text-pretty">
            <strong className="text-[0.90625rem] text-brand-700 dark:text-brand-300">
              {active.agent}{' '}
              <span className="ml-0.5 font-[450] text-brand-950/80 dark:text-brand-100/75">{active.place}</span>
            </strong>
            <p>{active.line}</p>
            <button
              type="button"
              aria-disabled={isAnswered || undefined}
              onClick={() => !isAnswered && setAnswered([...answered, active])}
              className={`peer mt-2 max-w-full rounded-xl px-3 py-2 text-left text-sm font-semibold leading-tight ${isAnswered
                ? 'cursor-default self-end rounded-br-sm bg-brand-100 text-brand-950 dark:bg-brand-400/20 dark:text-brand-50'
                : 'min-h-11 cursor-pointer bg-brand-600 text-white hover:bg-brand-700 sm:min-h-9 dark:bg-brand-400 dark:text-brand-950 dark:hover:bg-brand-300'}`}
            >
              {active.reply}
            </button>
            {/* Delay a new answer, not one revisited without focus on the reply. */}
            {isAnswered && <p className="mt-2 motion-safe:animate-rise motion-safe:peer-focus:[animation-delay:500ms]">{active.answer}</p>}
          </div>
        </div>
        <span aria-hidden="true" className={`house-tail pointer-events-none absolute size-[18px] rotate-45 bg-(--bubble-card) ${above ? 'rounded-br-sm dark:border-r dark:border-b' : 'rounded-tl-sm dark:border-t dark:border-l'} dark:border-white/15`} />
      </div>
    </div>
  )
}
