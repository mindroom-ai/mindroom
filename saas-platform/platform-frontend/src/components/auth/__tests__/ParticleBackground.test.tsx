import { render, screen } from '@testing-library/react'

jest.mock('@basnijholt/particular-drift/react', () => ({
  ParticularDriftCanvas: ({ imageUrl, options }: {
    imageUrl: string
    options: { particleColor: string; particleCount: number; interactive: boolean }
  }) => (
    <canvas
      data-interactive={String(options.interactive)}
      data-image-url={imageUrl}
      data-particle-color={options.particleColor}
      data-particle-count={String(options.particleCount)}
      data-testid="particle-canvas"
    />
  ),
}), { virtual: true })

import { ParticleBackground } from '../ParticleBackground'

describe('ParticleBackground', () => {
  it('shows a decorative, interactive MindRoom logo in the dark auth palette', () => {
    render(<ParticleBackground />)

    const canvas = screen.getByTestId('particle-canvas')
    expect(canvas.closest('[aria-hidden]')).toHaveAttribute('aria-hidden', 'true')
    expect(canvas).toHaveAttribute('data-image-url', '/res/branding/mindroom.svg')
    expect(canvas).toHaveAttribute('data-particle-color', '#dda290')
    expect(canvas).toHaveAttribute('data-interactive', 'true')
  })

  it.each([
    { hardwareConcurrency: 12, devicePixelRatio: 1, width: 1440, height: 900, coarsePointer: true, expected: '9000' },
    { hardwareConcurrency: 4, devicePixelRatio: 1, width: 1440, height: 900, coarsePointer: false, expected: '9000' },
    { hardwareConcurrency: 8, devicePixelRatio: 1, width: 1440, height: 900, coarsePointer: false, expected: '20000' },
    { hardwareConcurrency: 12, devicePixelRatio: 2, width: 1440, height: 900, coarsePointer: false, expected: '20000' },
    { hardwareConcurrency: 12, devicePixelRatio: 1, width: 1440, height: 900, coarsePointer: false, expected: '32000' },
  ])(
    'selects $expected particles for the device profile',
    ({ hardwareConcurrency, devicePixelRatio, width, height, coarsePointer, expected }) => {
      Object.defineProperty(window.navigator, 'hardwareConcurrency', {
        configurable: true,
        value: hardwareConcurrency,
      })
      Object.defineProperty(window, 'devicePixelRatio', { configurable: true, value: devicePixelRatio })
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: width })
      Object.defineProperty(window, 'innerHeight', { configurable: true, value: height })
      window.matchMedia = jest.fn().mockReturnValue({ matches: coarsePointer })

      render(<ParticleBackground />)

      expect(screen.getByTestId('particle-canvas')).toHaveAttribute('data-particle-count', expected)
    },
  )

  it('does not require matchMedia support to select a particle count', () => {
    Object.defineProperty(window.navigator, 'hardwareConcurrency', { configurable: true, value: 12 })
    Object.defineProperty(window, 'devicePixelRatio', { configurable: true, value: 1 })
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1440 })
    Object.defineProperty(window, 'innerHeight', { configurable: true, value: 900 })
    window.matchMedia = undefined as unknown as typeof window.matchMedia

    render(<ParticleBackground />)

    expect(screen.getByTestId('particle-canvas')).toHaveAttribute('data-particle-count', '32000')
  })
})
