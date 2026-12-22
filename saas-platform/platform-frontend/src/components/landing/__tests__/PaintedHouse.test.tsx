import { createEvent, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { PaintedHouse } from '../PaintedHouse'

const planner = 'Planner, in the kitchen'
const plannerLine = 'Swimming moved to Friday, so I shifted the dentist. Shall I tell Sam?'

const roomButton = (name: string) => screen.getByRole('tab', { name })

describe('PaintedHouse', () => {
  it('starts in the kitchen with the planner’s line', () => {
    render(<PaintedHouse />)

    expect(roomButton(planner)).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByText(plannerLine)).toBeInTheDocument()
  })

  it.each([
    ['click', fireEvent.click, 'Mind, in the attic', 'You packed too light for Norway last May. I kept the list.'],
    ['focus', fireEvent.focus, 'Research, in the study', 'Three sources agree. The fourth is from 2019, so I left it out.'],
    ['pointer move', fireEvent.pointerMove, 'Calls, in the hall', 'Call me from the car. I will write it all down.'],
  ])('changes the active room on %s', (_event, activate, room, line) => {
    render(<PaintedHouse />)

    activate(roomButton(room))

    expect(roomButton(room)).toHaveAttribute('aria-selected', 'true')
    expect(roomButton(planner)).toHaveAttribute('aria-selected', 'false')
    const panel = screen.getByRole('tabpanel', { name: room })
    expect(panel).toHaveAttribute('aria-live', 'polite')
    expect(within(panel).getByText(line)).toBeInTheDocument()
    expect(screen.queryByText(plannerLine)).not.toBeInTheDocument()
  })

  it('ignores touch pointer movement but still lets a tap select the room', () => {
    render(<PaintedHouse />)
    const study = roomButton('Research, in the study')
    const event = createEvent.pointerMove(study)
    Object.defineProperty(event, 'pointerType', { value: 'touch' })

    fireEvent(study, event)

    expect(roomButton(planner)).toHaveAttribute('aria-selected', 'true')
    expect(study).toHaveAttribute('aria-selected', 'false')
    expect(screen.getByText(plannerLine)).toBeInTheDocument()

    fireEvent.click(study)

    expect(study).toHaveAttribute('aria-selected', 'true')
  })

  it('places the kitchen and workshop messages above and the study message below their rooms', () => {
    render(<PaintedHouse />)

    const plan = screen.getByRole('tablist', { name: 'Rooms in the house' })
    expect(screen.getByRole('tabpanel', { name: planner })).toHaveAttribute('data-above', 'true')
    fireEvent.click(within(plan).getByRole('tab', { name: 'Code, in the workshop' }))

    expect(screen.getByRole('tabpanel', { name: 'Code, in the workshop' })).toHaveAttribute('data-above', 'true')
    fireEvent.click(within(plan).getByRole('tab', { name: 'Research, in the study' }))
    expect(screen.getByRole('tabpanel', { name: 'Research, in the study' })).not.toHaveAttribute('data-above')
  })

  it('answers once without replacing the reply button or moving focus', async () => {
    const user = userEvent.setup()
    render(<PaintedHouse />)

    await user.tab()
    expect(roomButton(planner)).toHaveFocus()
    await user.tab()
    const reply = within(screen.getByRole('tabpanel', { name: planner })).getByRole('button', { name: 'Yes, tell Sam' })
    expect(reply).toHaveFocus()
    await user.keyboard('{Enter}')

    expect(reply).toHaveFocus()
    expect(reply).toHaveAttribute('aria-disabled', 'true')
    expect(screen.getByText('Done. Sam says Friday works.')).toBeInTheDocument()
    await user.keyboard('{Enter}')
    expect(screen.getAllByText('Done. Sam says Friday works.')).toHaveLength(1)
  })

  it('remembers an answer after visiting another room', () => {
    render(<PaintedHouse />)
    const panel = screen.getByRole('tabpanel')
    fireEvent.click(within(panel).getByRole('button', { name: 'Yes, tell Sam' }))

    fireEvent.click(roomButton('Mind, in the attic'))
    expect(within(panel).getByRole('button', { name: 'Use it this time' })).not.toHaveAttribute('aria-disabled')
    expect(screen.queryByText('Done. Sam says Friday works.')).not.toBeInTheDocument()
    fireEvent.click(roomButton(planner))

    expect(within(panel).getByRole('button', { name: 'Yes, tell Sam' })).toHaveAttribute('aria-disabled', 'true')
    expect(within(panel).getByText('Done. Sam says Friday works.')).toBeInTheDocument()
  })

  it('moves focus with the arrows, wraps, and tabs out after the reply', async () => {
    const user = userEvent.setup()
    render(<><PaintedHouse /><button type="button">After the house</button></>)

    await user.tab()
    expect(roomButton(planner)).toHaveFocus()
    for (const name of ['Trips, in the living room', 'Email, in the mail room', 'Code, in the workshop', 'Home, in the cellar', 'Mind, in the attic']) {
      await user.keyboard('{ArrowRight}')
      expect(roomButton(name)).toHaveFocus()
      expect(roomButton(name)).toHaveAttribute('aria-selected', 'true')
    }
    await user.keyboard('{ArrowLeft}')
    expect(roomButton('Home, in the cellar')).toHaveFocus()
    await user.tab()
    expect(screen.getByRole('button', { name: 'Approve' })).toHaveFocus()
    await user.tab()
    expect(screen.getByRole('button', { name: 'After the house' })).toHaveFocus()
  })

  it.each([
    ['Mind, in the attic', 'mind', 'Use it this time', 'Done. Wool socks are at the top.'],
    ['Research, in the study', 'research', 'Find a newer one', 'Found one from last month. It agrees with the other three.'],
    ['Calls, in the hall', 'phone', 'Call now', 'Got it: oat milk, the plumber at nine, a gift for Grandma. It is all in your notes.'],
    [planner, 'planner', 'Yes, tell Sam', 'Done. Sam says Friday works.'],
    ['Trips, in the living room', 'helper', 'Plan something indoors', 'The glass museum is on day three now.'],
    ['Email, in the mail room', 'email', 'Approve both', 'Sent. The other seven can wait until tomorrow.'],
    ['Code, in the workshop', 'code', 'Approve the fix', 'Fixed. Last night’s backup has finished.'],
    ['Home, in the cellar', 'home', 'Approve', 'Set for two tonight. I will tell you when it is done.'],
  ])('shows the painted avatar and lets the visitor answer %s', (room, avatar, reply, answer) => {
    render(<PaintedHouse />)
    fireEvent.click(roomButton(room))
    const panel = screen.getByRole('tabpanel', { name: room })

    expect(panel.querySelector(`img[src="/avatars/${avatar}.webp"]`)).toBeInTheDocument()
    expect(within(panel).queryByText(answer)).not.toBeInTheDocument()
    fireEvent.click(within(panel).getByRole('button', { name: reply }))
    expect(within(panel).getByText(answer)).toBeInTheDocument()
  })
})
