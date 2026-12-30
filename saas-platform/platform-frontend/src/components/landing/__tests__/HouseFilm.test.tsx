import { fireEvent, render, screen, within } from '@testing-library/react'
import { HouseFilm } from '../HouseFilm'

const button = () => screen.getByRole('button', { name: 'Watch the film' })
const dialog = () => screen.getByLabelText('The MindRoom film')
const film = () => within(dialog()).getByLabelText('MindRoom house film')

let play: jest.SpiedFunction<HTMLMediaElement['play']>
let pause: jest.SpiedFunction<HTMLMediaElement['pause']>

beforeEach(() => {
  Object.assign(HTMLDialogElement.prototype, {
    showModal(this: HTMLDialogElement) { this.open = true },
    close(this: HTMLDialogElement) {
      this.open = false
      this.dispatchEvent(new Event('close'))
    },
  })
  play = jest.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined)
  pause = jest.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {})
  render(<HouseFilm className="" />)
})

afterEach(() => jest.restoreAllMocks())

describe('HouseFilm', () => {
  it('keeps the dialog closed without preloading the film or its first frame', () => {
    expect(button()).toHaveTextContent('0:55')
    expect(dialog()).not.toHaveAttribute('open')
    expect(film()).toHaveAttribute('preload', 'none')
    expect(film()).toHaveAttribute('src', 'https://github.com/user-attachments/assets/6a00a502-6fd2-4fab-a4ec-ebc7352edd79')
    expect(film()).not.toHaveAttribute('poster')
    expect(play).not.toHaveBeenCalled()
  })

  it('sets the first frame and opens the dialog before starting playback', () => {
    let openOnPlay = false
    let posterOnPlay: string | null = null
    play.mockImplementationOnce(async () => {
      openOnPlay = dialog().hasAttribute('open')
      posterOnPlay = film().getAttribute('poster')
    })
    fireEvent.click(button())

    expect(posterOnPlay).toBe('/house/film.avif')
    expect(openOnPlay).toBe(true)
    expect(play).toHaveBeenCalledTimes(1)
  })

  it('closes and pauses with the X or ground, but not with a click on the film or dialog', () => {
    fireEvent.click(button())
    pause.mockClear()
    fireEvent.click(film())
    fireEvent.click(dialog())
    expect(dialog()).toHaveAttribute('open')
    expect(pause).not.toHaveBeenCalled()

    fireEvent.click(within(dialog()).getByRole('button', { name: 'Close the film' }))
    expect(dialog()).not.toHaveAttribute('open')
    expect(pause.mock.contexts).toEqual([film()])

    fireEvent.click(button())
    pause.mockClear()
    fireEvent.click(dialog().firstElementChild!)
    expect(dialog()).not.toHaveAttribute('open')
    expect(pause.mock.contexts).toEqual([film()])
  })

  it('reloads a failed film on reopening, but not on a normal press', () => {
    const load = jest.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => {})
    fireEvent.click(button())
    expect(load).not.toHaveBeenCalled()

    Object.defineProperty(film(), 'error', { value: { code: 2 } })
    fireEvent.click(within(dialog()).getByRole('button', { name: 'Close the film' }))
    fireEvent.click(button())

    expect(load.mock.contexts).toEqual([film()])
  })

  it('pauses another video before starting the house film', () => {
    render(<video aria-label="Another film" />)
    fireEvent.click(button())

    expect(pause.mock.contexts).toContain(screen.getByLabelText('Another film'))
    expect(pause.mock.invocationCallOrder[0]).toBeLessThan(play.mock.invocationCallOrder[0])
  })
})
