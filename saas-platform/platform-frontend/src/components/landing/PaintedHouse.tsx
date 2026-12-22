'use client'

import { type CSSProperties, useState } from 'react'
import { AgentAvatar, type AvatarName } from './AgentAvatar'

type Room = {
  bounds: [left: number, top: number, width: number, height: number]
  agent: string
  avatar: AvatarName
  place: string
  line: string
}

const rooms = {
  attic: {
    bounds: [2.7, 0, 94, 22.4],
    agent: 'Mind',
    avatar: 'mind',
    place: 'in the attic',
    line: 'You packed too light for Norway last May. I kept the list.',
  },
  study: {
    bounds: [0, 24.2, 52, 19.5],
    agent: 'Research',
    avatar: 'research',
    place: 'in the study',
    line: 'Three sources agree. The fourth is from 2019, so I left it out.',
  },
  hall: {
    bounds: [53.9, 24.2, 46.1, 19.5],
    agent: 'Calls',
    avatar: 'phone',
    place: 'in the hall',
    line: 'Call me from the car. I will write it all down.',
  },
  kitchen: {
    bounds: [0, 45.4, 40, 19.6],
    agent: 'Planner',
    avatar: 'planner',
    place: 'in the kitchen',
    line: 'Swimming moved to Friday, so I shifted the dentist. Shall I tell Sam?',
  },
  living: {
    bounds: [41.7, 45.4, 58.3, 19.6],
    agent: 'Trips',
    avatar: 'helper',
    place: 'in the living room',
    line: 'Day three looks wet, so I added raincoats to the packing list.',
  },
  mail: {
    bounds: [0, 66.5, 40, 18.2],
    agent: 'Email',
    avatar: 'email',
    place: 'in the mail room',
    line: 'Nine new messages, two need you. Both replies are drafted for your OK.',
  },
  workshop: {
    bounds: [41.9, 66.5, 58.1, 18.2],
    agent: 'Code',
    avatar: 'code',
    place: 'in the workshop',
    line: 'The backup failed on a full disk. The fix is ready for your approval.',
  },
  cellar: {
    bounds: [0, 86.2, 99.6, 13.8],
    agent: 'Home',
    avatar: 'home',
    place: 'in the cellar',
    line: 'Disk two is running warm. I can move the photos tonight if you approve.',
  },
} satisfies Record<string, Room>

function roomBox({ bounds: [left, top, width, height] }: Room): CSSProperties {
  return { left: `${left}%`, top: `${top}%`, width: `${width}%`, height: `${height}%` }
}

const imageClass = 'absolute inset-0 size-full object-cover'

export function PaintedHouse() {
  const [active, setActive] = useState<Room>(rooms.kitchen)
  const [left, top, width, height] = active.bounds
  const above = top > 60

  return (
    <div className="house-scene">
      <div className="pointer-events-none absolute inset-0 [mask-image:linear-gradient(transparent,#000_9%)]">
        <picture>
          <source media="(min-width: 640px)" srcSet="/house/day.avif" />
          <img
            src="/house/day-tall.avif"
            alt="A painted house cut open to show its rooms: attic, study, hall, kitchen, living room, mail room, workshop, and cellar"
            fetchPriority="high"
            className={`${imageClass} dark:opacity-0 motion-safe:dark:transition-opacity motion-safe:dark:delay-1200 motion-safe:dark:duration-0`}
          />
        </picture>
        <picture>
          <source media="(min-width: 640px)" srcSet="/house/night.avif" />
          <img src="/house/night-tall.avif" alt="" fetchPriority="low" className={`${imageClass} opacity-0 motion-safe:transition-opacity motion-safe:duration-1200 dark:opacity-100`} />
        </picture>
      </div>
      <div className="house-plan absolute [--focus-ring:var(--color-cream)]" role="group" aria-label="Rooms in the house">
        {Object.values(rooms).map((room) => (
          <button
            key={room.agent}
            type="button"
            aria-label={`${room.agent}, ${room.place}`}
            aria-pressed={room === active}
            onPointerEnter={(event) => event.pointerType !== 'touch' && setActive(room)}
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
        <div
          className="pointer-events-none absolute inset-0 [--bubble-card:#fff] dark:[--bubble-card:#211e40]"
          aria-live="polite"
          aria-atomic="true"
          style={{ '--bx': `${left + width / 2}%`, '--by': `${above ? top : top + height}%` } as CSSProperties}
        >
          <div key={active.agent} data-above={above || undefined} className="absolute inset-0 motion-safe:animate-rise">
            <div className="house-bubble absolute flex gap-3 rounded-[18px] bg-(--bubble-card) pt-3.5 pr-[18px] pb-[15px] pl-3.5 text-[0.9375rem] leading-[1.42] shadow-[0_18px_40px_-12px_#0f0c2a80,0_3px_10px_-4px_#0f0c2a55] dark:ring-1 dark:ring-white/15">
              <AgentAvatar name={active.avatar} size={44} />
              <div>
                <strong className="block text-[0.90625rem] text-brand-700 dark:text-brand-300">
                  {active.agent}{' '}
                  <span className="ml-0.5 font-[450] text-brand-950/80 dark:text-brand-100/75">{active.place}</span>
                </strong>
                {active.line}
              </div>
            </div>
            <span aria-hidden="true" className={`house-tail absolute hidden size-[18px] rotate-45 bg-(--bubble-card) sm:block ${above ? 'rounded-br-sm dark:border-r dark:border-b' : 'rounded-tl-sm dark:border-t dark:border-l'} dark:border-white/15`} />
          </div>
        </div>
      </div>
    </div>
  )
}
