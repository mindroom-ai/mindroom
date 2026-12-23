'use client'

import { useRef } from 'react'
import { Play, X } from 'lucide-react'

// Like the product films, this is a GitHub attachment. It runs 55 seconds; update the button's 0:55 with it.
const FILM_SRC = 'https://github.com/user-attachments/assets/0e1e5a02-80c4-41bb-8cd8-63553eed1a20'

export function HouseFilm({ className }: { className: string }) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)

  return (
    <>
      <button
        type="button"
        className={`${className} cursor-pointer`}
        onClick={() => {
          dialogRef.current?.showModal()
          // If playback is blocked, leave the native controls available.
          videoRef.current?.play().catch(() => {})
        }}
      >
        <Play aria-hidden="true" className="size-4 shrink-0 fill-current" />
        Watch the film
        <span aria-hidden="true" className="font-normal tabular-nums">0:55</span>
      </button>
      <dialog
        ref={dialogRef}
        aria-label="The MindRoom film"
        onClick={(event) => {
          if (event.target === event.currentTarget) event.currentTarget.close()
        }}
        onClose={() => videoRef.current?.pause()}
        className="size-full max-h-none max-w-none overscroll-contain bg-night/95 [--focus-ring:var(--color-brand-200)] backdrop:bg-transparent open:grid open:place-items-center sm:px-6"
      >
        {/* The first frame is a CSS background because browsers fetch a poster even in a closed dialog. */}
        <video
          ref={videoRef}
          src={FILM_SRC}
          controls
          playsInline
          preload="none"
          tabIndex={0}
          aria-label="MindRoom house film"
          className="aspect-video w-[min(100%,156dvh)] max-w-[1920px] bg-black bg-[url('/house/film.avif')] bg-cover bg-center focus-visible:-outline-offset-4 motion-safe:animate-rise sm:rounded-xl"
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
