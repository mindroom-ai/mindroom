'use client'

import { useMemo } from 'react'
import type { ParticularDriftUserOptions } from '@basnijholt/particular-drift'
import { ParticularDriftCanvas } from '@basnijholt/particular-drift/react'

const DESKTOP_PARTICLE_COUNT = 32000
const BALANCED_PARTICLE_COUNT = 20000
const LOW_END_PARTICLE_COUNT = 9000
const MINDROOM_LOGO_SRC = '/res/branding/mindroom.svg'

function resolveParticleCount() {
  if (typeof window === 'undefined') {
    return BALANCED_PARTICLE_COUNT
  }

  const coarsePointer = window.matchMedia?.('(hover: none), (pointer: coarse)')?.matches ?? false
  const hardwareConcurrency = window.navigator.hardwareConcurrency ?? 4
  const devicePixelRatio = window.devicePixelRatio || 1
  const effectivePixelArea = window.innerWidth * window.innerHeight * devicePixelRatio ** 2

  if (coarsePointer || hardwareConcurrency <= 4) {
    return LOW_END_PARTICLE_COUNT
  }
  if (hardwareConcurrency <= 8 || devicePixelRatio > 1.5 || effectivePixelArea > 4_000_000) {
    return BALANCED_PARTICLE_COUNT
  }
  return DESKTOP_PARTICLE_COUNT
}

export function ParticleBackground() {
  const particleCount = useMemo(resolveParticleCount, [])
  const options = useMemo<ParticularDriftUserOptions>(
    () => ({
      imageFit: 'contain',
      interactive: true,
      cursorMode: 'repel',
      cursorRadius: 0.14,
      cursorStrength: 1.1,
      backgroundColor: '#0f0d2e',
      particleColor: '#dda290',
      particleCount,
      particleOpacity: 0.46,
      particleSize: 1.1,
      particleSpeed: 9,
      attractionStrength: 96,
      edgeThreshold: 0.32,
      flowFieldScale: 4,
      maxDevicePixelRatio: 1.15,
    }),
    [particleCount],
  )

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 block overflow-hidden bg-[#0f0d2e] motion-reduce:hidden"
    >
      <ParticularDriftCanvas
        className="relative h-full w-full opacity-90"
        imageUrl={MINDROOM_LOGO_SRC}
        options={options}
      />
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_50%_45%,rgba(221,162,144,0.18),rgba(15,13,46,0.12)_30%,rgba(15,13,46,1)_72%)]" />
      <div className="absolute inset-0 bg-[#0f0d2e]/20" />
    </div>
  )
}
