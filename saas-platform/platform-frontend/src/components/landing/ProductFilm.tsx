'use client'

import { type ReactNode, useEffect, useRef, useState } from 'react'
import { Play } from 'lucide-react'
import { useDarkMode } from '@/hooks/useDarkMode'

// The films are GitHub attachments so the video files stay out of Git history; next.config's media-src allows their hosts.
const FILMS = {
  light: {
    src: 'https://github.com/user-attachments/assets/fcc38c9c-61ba-4db4-b026-4f947c931381',
    poster: 'https://github.com/user-attachments/assets/1e6ecd17-024a-497d-8c12-041dbeaf5438',
  },
  dark: {
    src: 'https://github.com/user-attachments/assets/67ca35c1-e66c-40c7-8295-740d57ceec92',
    poster: 'https://github.com/user-attachments/assets/320881ba-a36d-4c00-949d-f4f56dc3d15c',
  },
}
// Both films run 49 seconds; update this with them.
const FILM_LENGTH = '0:49'

export function ProductFilm({ cover }: { cover: ReactNode }) {
  const { isDarkMode } = useDarkMode()
  const videoRef = useRef<HTMLVideoElement>(null)
  // A film the reader started keeps its theme, so a theme switch never restarts it.
  const [startedFilm, setStartedFilm] = useState<typeof FILMS.light | null>(null)
  const film = startedFilm ?? (isDarkMode ? FILMS.dark : FILMS.light)
  const started = startedFilm !== null
  // The play button disappears once the film starts, so keyboard focus follows the reader to the player.
  const focusPlayerOnStart = useRef(false)

  useEffect(() => {
    if (started && focusPlayerOnStart.current) videoRef.current?.focus()
  }, [started])

  return (
    <div className="relative rounded-3xl shadow-[0_40px_80px_-32px_#2f216180] ring-1 ring-brand-950/12 dark:ring-white/14">
      <video
        ref={videoRef}
        src={film.src}
        poster={started ? film.poster : undefined}
        hidden={!started}
        controls={started}
        tabIndex={started ? 0 : -1}
        playsInline
        preload="none"
        aria-label="MindRoom product film"
        onPlay={() => setStartedFilm(film)}
        className="aspect-video w-full rounded-3xl bg-black [--focus-ring:var(--color-brand-200)] focus-visible:-outline-offset-6"
      />
      {!started && (
        <>
          <div className="overflow-hidden rounded-3xl">{cover}</div>
          <button
            type="button"
            // If the browser refuses to play, hand the reader the native controls instead of a dead button.
            onClick={(event) => {
              focusPlayerOnStart.current = event.currentTarget === document.activeElement
              videoRef.current?.play().catch(() => setStartedFilm(film))
            }}
            className="group absolute inset-0 flex cursor-pointer items-end justify-center rounded-3xl focus-visible:outline-offset-4"
          >
            <span className="flex min-h-12 max-w-full translate-y-1/2 items-center gap-2 rounded-full bg-brand-600 px-4 py-2 text-center text-sm font-semibold text-white shadow-[0_12px_30px_-10px_rgba(17,24,39,0.55)] motion-safe:transition-transform motion-safe:group-hover:scale-105 sm:min-h-[60px] sm:gap-3 sm:px-7 sm:text-base dark:bg-brand-400 dark:text-brand-950">
              <Play className="h-4 w-4 shrink-0 fill-current" />
              Play the MindRoom film
              <span aria-hidden="true" className="font-normal tabular-nums">{FILM_LENGTH}</span>
            </span>
          </button>
        </>
      )}
    </div>
  )
}
