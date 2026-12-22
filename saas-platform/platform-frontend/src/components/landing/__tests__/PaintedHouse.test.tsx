import { createEvent, fireEvent, render, screen, within } from '@testing-library/react'
import { PaintedHouse } from '../PaintedHouse'

const planner = 'Planner, in the kitchen'
const plannerLine = 'Swimming moved to Friday, so I shifted the dentist. Shall I tell Sam?'

const roomButton = (name: string) => screen.getByRole('button', { name })

describe('PaintedHouse', () => {
  it('starts in the kitchen with the planner’s line', () => {
    render(<PaintedHouse />)

    expect(roomButton(planner)).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByText(plannerLine)).toBeInTheDocument()
  })

  it.each([
    ['click', fireEvent.click, 'Mind, in the attic', 'You packed too light for Norway last May. I kept the list.'],
    ['focus', fireEvent.focus, 'Research, in the study', 'Three sources agree. The fourth is from 2019, so I left it out.'],
    ['pointer enter', fireEvent.pointerEnter, 'Calls, in the hall', 'Call me from the car. I will write it all down.'],
  ])('changes the active room on %s', (_event, activate, room, line) => {
    render(<PaintedHouse />)

    activate(roomButton(room))

    expect(roomButton(room)).toHaveAttribute('aria-pressed', 'true')
    expect(roomButton(planner)).toHaveAttribute('aria-pressed', 'false')
    expect(screen.getByText(line).closest('[aria-live]')).toHaveAttribute('aria-live', 'polite')
    expect(screen.queryByText(plannerLine)).not.toBeInTheDocument()
  })

  it('ignores touch pointer entry but still lets a tap select the room', () => {
    render(<PaintedHouse />)
    const study = roomButton('Research, in the study')
    const event = createEvent.pointerOver(study)
    Object.defineProperty(event, 'pointerType', { value: 'touch' })

    fireEvent(study, event)

    expect(roomButton(planner)).toHaveAttribute('aria-pressed', 'true')
    expect(study).toHaveAttribute('aria-pressed', 'false')
    expect(screen.getByText(plannerLine)).toBeInTheDocument()

    fireEvent.click(study)

    expect(study).toHaveAttribute('aria-pressed', 'true')
  })

  it('places the workshop message above its room on the wide crop', () => {
    render(<PaintedHouse />)

    const plan = screen.getByRole('group', { name: 'Rooms in the house' })
    expect(screen.getByText(plannerLine).closest('[data-above]')).toBeNull()
    fireEvent.click(within(plan).getByRole('button', { name: 'Code, in the workshop' }))

    expect(screen.getByText('The backup failed on a full disk. The fix is ready for your approval.').closest('[data-above]')).toHaveAttribute('data-above', 'true')
  })

  it.each([
    ['Mind, in the attic', 'mind'],
    ['Research, in the study', 'research'],
    ['Calls, in the hall', 'phone'],
    [planner, 'planner'],
    ['Trips, in the living room', 'helper'],
    ['Email, in the mail room', 'email'],
    ['Code, in the workshop', 'code'],
    ['Home, in the cellar', 'home'],
  ])('shows the painted avatar for %s', (room, avatar) => {
    const { container } = render(<PaintedHouse />)

    fireEvent.click(roomButton(room))

    expect(container.querySelector(`[aria-live] img[src="/avatars/${avatar}.webp"]`)).toBeInTheDocument()
  })
})
