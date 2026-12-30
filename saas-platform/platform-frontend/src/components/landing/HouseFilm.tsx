'use client'

import { useRef } from 'react'
import { Play, X } from 'lucide-react'

// Like the product films, this is a GitHub attachment. It runs 55 seconds; update the button's 0:55 with it.
const FILM_SRC = 'https://github.com/user-attachments/assets/6a00a502-6fd2-4fab-a4ec-ebc7352edd79'

export function HouseFilm({ className }: { className: string }) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)

  return (
    <>
      <button
        type="button"
        className={`${className} cursor-pointer`}
        onClick={() => {
          const video = videoRef.current
          if (!video) return
          document.querySelectorAll('video').forEach((player) => player.pause())
          // Browsers fetch a poster even in a closed dialog, so set it on the click.
          video.poster = '/house/film.avif'
          dialogRef.current?.showModal()
          // Playback cannot retry a failed load.
          if (video.error) video.load()
          // If playback is blocked, leave the native controls available.
          video.play().catch(() => {})
        }}
      >
        <Play aria-hidden="true" className="size-4 shrink-0 fill-current" />
        Watch the film
        <span aria-hidden="true" className="font-normal tabular-nums">0:55</span>
      </button>
      <dialog
        ref={dialogRef}
        aria-label="The MindRoom film"
        onClose={() => videoRef.current?.pause()}
        className="size-full max-h-none max-w-none bg-night/95 [--focus-ring:var(--color-brand-200)] backdrop:bg-transparent open:grid open:place-items-center landscape:px-16"
      >
        <div className="absolute inset-0" onClick={() => dialogRef.current?.close()} />
        <video
          ref={videoRef}
          src={FILM_SRC}
          controls
          playsInline
          preload="none"
          tabIndex={0}
          aria-label="MindRoom house film"
          className="relative aspect-video w-[min(100%,156dvh)] max-w-[1920px] bg-black focus-visible:-outline-offset-4 motion-safe:animate-rise landscape:rounded-xl"
        />
        <button
          type="button"
          aria-label="Close the film"
          onClick={() => dialogRef.current?.close()}
          className="absolute top-3 right-3 grid size-11 cursor-pointer place-items-center rounded-full bg-white/10 text-white hover:bg-white/20"
        >
          <X aria-hidden="true" className="size-5" />
        </button>
      </dialog>
    </>
  )
}
