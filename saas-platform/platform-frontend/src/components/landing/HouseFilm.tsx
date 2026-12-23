'use client'

import { useRef } from 'react'
import { Play, X } from 'lucide-react'

const FILM_SRC = 'https://github.com/user-attachments/assets/00000000-0000-0000-0000-000000000000'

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
          // If the browser refuses to play, the native controls are still available.
          videoRef.current?.play().catch(() => {})
          videoRef.current?.focus({ preventScroll: true })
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
        className="fixed inset-0 size-full max-h-none max-w-none place-items-center overflow-auto overscroll-contain bg-night/95 [--focus-ring:var(--color-brand-200)] backdrop:bg-transparent open:grid sm:px-6"
      >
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
