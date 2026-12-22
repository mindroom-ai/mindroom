import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useDarkMode } from '@/hooks/useDarkMode'
import { ProductFilm } from '../ProductFilm'

jest.mock('@/hooks/useDarkMode', () => ({
  useDarkMode: jest.fn(),
}))

const cover = <div role="img" aria-label="MindRoom Chat cover" />
const film = () => screen.getByLabelText('MindRoom product film')

const mockTheme = useDarkMode as jest.Mock

let play: jest.SpiedFunction<HTMLMediaElement['play']>

beforeEach(() => {
  mockTheme.mockReturnValue({ isDarkMode: false })
  play = jest.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined)
})

afterEach(() => jest.restoreAllMocks())

describe('ProductFilm', () => {
  it('shows the supplied cover and keeps the video and poster out of view until playback', () => {
    render(<ProductFilm cover={cover} />)

    expect(film().tagName).toBe('VIDEO')
    expect(film()).toHaveAttribute('src', 'https://github.com/user-attachments/assets/fcc38c9c-61ba-4db4-b026-4f947c931381')
    expect(screen.getByRole('img', { name: 'MindRoom Chat cover' })).toBeVisible()
    expect(film()).not.toBeVisible()
    expect(film()).not.toHaveAttribute('poster')
    expect(film()).not.toHaveAttribute('controls')
    expect(film()).toHaveAttribute('preload', 'none')
    expect(screen.getByRole('button', { name: 'Play the MindRoom film' })).toBeInTheDocument()
  })

  it('starts playback when the play button is pressed', () => {
    render(<ProductFilm cover={cover} />)

    fireEvent.click(screen.getByRole('button', { name: 'Play the MindRoom film' }))

    expect(play).toHaveBeenCalledTimes(1)
  })

  it('falls back to the player controls when the browser refuses to play', async () => {
    play.mockRejectedValueOnce(new DOMException('Blocked', 'NotAllowedError'))
    render(<ProductFilm cover={cover} />)

    fireEvent.click(screen.getByRole('button', { name: 'Play the MindRoom film' }))

    await waitFor(() => expect(film()).toHaveAttribute('controls'))
  })

  it('moves keyboard focus to the player when the play button is pressed', () => {
    render(<ProductFilm cover={cover} />)
    const button = screen.getByRole('button', { name: 'Play the MindRoom film' })
    button.focus()

    fireEvent.click(button)
    fireEvent.play(film())

    expect(film()).toHaveFocus()
  })

  it('shows the player controls once the film plays', () => {
    render(<ProductFilm cover={cover} />)

    fireEvent.play(film())

    expect(film()).toHaveAttribute('controls')
    expect(film()).toBeVisible()
    expect(screen.queryByRole('img', { name: 'MindRoom Chat cover' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Play the MindRoom film' })).not.toBeInTheDocument()
  })

  it('switches to the dark film when the page turns dark', () => {
    const { rerender } = render(<ProductFilm cover={cover} />)

    mockTheme.mockReturnValue({ isDarkMode: true })
    rerender(<ProductFilm cover={cover} />)

    expect(film()).toHaveAttribute('src', 'https://github.com/user-attachments/assets/67ca35c1-e66c-40c7-8295-740d57ceec92')
    expect(film()).not.toHaveAttribute('poster')
    fireEvent.play(film())
    expect(film()).toHaveAttribute('poster', 'https://github.com/user-attachments/assets/320881ba-a36d-4c00-949d-f4f56dc3d15c')
  })

  it('keeps the film the reader started when the page turns dark', () => {
    const { rerender } = render(<ProductFilm cover={cover} />)
    const started = film()
    fireEvent.play(started)

    mockTheme.mockReturnValue({ isDarkMode: true })
    rerender(<ProductFilm cover={cover} />)

    expect(film()).toBe(started)
    expect(film()).toHaveAttribute('src', 'https://github.com/user-attachments/assets/fcc38c9c-61ba-4db4-b026-4f947c931381')
    expect(film()).toHaveAttribute('poster', 'https://github.com/user-attachments/assets/1e6ecd17-024a-497d-8c12-041dbeaf5438')
  })
})
