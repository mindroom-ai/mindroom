# Calendar & Scheduling

Use these tools to give an agent access to Google Calendar, Google Tasks, or Cal.com bookings, or to let it schedule its own future work in MindRoom.

- [`google_calendar`] - Read Google Calendar events and availability, and optionally create, update, or delete events.
- [`google_tasks`] - List, create, update, complete, and delete Google Tasks.
- [`cal_com`] - Query Cal.com availability and manage bookings.
- [`scheduler`](https://docs.mindroom.chat/scheduling/#scheduler) - Schedule, edit, list, and cancel MindRoom tasks and reminders in the current conversation; documented on [Scheduling](https://docs.mindroom.chat/scheduling/).

## Google Setup

`google_calendar` and `google_tasks` use Google OAuth instead of API keys, with separate `google_calendar` and `google_tasks` connections.
Connect Google with [Google Services OAuth For Local Installs](https://docs.mindroom.chat/deployment/google-services-user-oauth/) or, for custom clients and scopes, [Google Services OAuth](https://docs.mindroom.chat/deployment/google-services-oauth/).
An agent's `worker_scope` decides whose Google account it uses; see [Where Connections Are Stored](https://docs.mindroom.chat/oauth-framework/#where-connections-are-stored).
To use a Google Workspace service account instead, see [Service Account](https://docs.mindroom.chat/deployment/google-services-oauth/#service-account).
If an agent calls either tool before the account is connected, the tool returns a connect link instead of a result.

## [`google_calendar`]

<video controls playsinline preload="metadata" aria-label="Two people plan a weekend trip with an agent that checks the calendar and books it" style="width: 100%" poster="https://github.com/user-attachments/assets/6021fb0e-84fc-48a0-803e-410f4904b84a" data-poster-light="https://github.com/user-attachments/assets/6021fb0e-84fc-48a0-803e-410f4904b84a" data-poster-dark="https://github.com/user-attachments/assets/d1ced210-a86c-49e8-abac-640bf7116686">
  <source src="https://github.com/user-attachments/assets/6f3e7958-0733-4141-b667-a798d94fcaee" type="video/mp4" media="(prefers-color-scheme: dark)">
  <source src="https://github.com/user-attachments/assets/108f8f22-6752-414e-93dd-38154715981c" type="video/mp4">
</video>

`google_calendar` exposes two risk-scoped functions:

- `google_calendar_read(action, ...)`: `list_events`, `get_event`, `fetch_all_events`, `search_events`, `get_event_attendees`, `list_calendars`, `check_availability`, and `find_available_slots`.
- `google_calendar_write(action, ...)`: `create_event`, `update_event`, `add_attendees`, `delete_event`, `quick_add_event`, `move_event`, and `respond_to_event`.

`google_calendar_read(action="find_available_slots", ...)` finds weekday openings around the user's timed events, within working hours inferred from their Google Calendar locale rather than their custom working-hours setting; all-day events do not block slots.
It reads dates and working hours in the calendar's own timezone and returns ISO timestamps with that timezone's offset, falling back to UTC only when the calendar's timezone cannot be loaded; the result's `timezone` field names the one used.
`google_calendar_read(action="list_calendars")` returns the IDs of the other calendars the connected account can use.

| Option | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `calendar_id` | `text` | `no` | `primary` | Google Calendar ID to query or update. |
| `allow_update` | `boolean` | `no` | `true` | Expose `google_calendar_write()`; set `false` for a read-only agent. |

```yaml
agents:
  assistant:
    tools:
      - google_calendar:
          calendar_id: primary
          allow_update: true
```

```python
google_calendar_read(action="list_events", limit=5)
google_calendar_read(action="find_available_slots", start_date="2026-04-01", end_date="2026-04-03", duration_minutes=30)
google_calendar_write(
    action="create_event",
    start_date="2026-04-02T15:00:00",
    end_date="2026-04-02T15:30:00",
    timezone="America/Los_Angeles",
    title="Deployment review",
    attendees=["ops@example.com"],
    notify_attendees=True,
    add_google_meet_link=True,
)
```

`google_calendar_write(action="create_event", ...)` reads times without an offset in its `timezone` argument, which defaults to UTC rather than MindRoom's configured `timezone`, so pass the user's IANA timezone or include an offset.
`google_calendar_write(action="create_event", ...)` emails invitations to attendees only when called with `notify_attendees=True`; by default guests are added without an email.

Use `google_calendar_write(action="add_attendees", event_id="...", attendees=["guest@example.com"], send_updates="all")` to add guests without replacing the guest list or changing existing RSVPs.
Choose `send_updates="all"` to notify all guests, `"externalOnly"` to notify only guests who don't use Google Calendar, or `"none"` (the default) to send no email. Do not pass `notify_attendees` with this action.
An instance ID targets just that occurrence. A series master ID targets the series unless you also pass `occurrence_start` with the occurrence's original `YYYY-MM-DD` date for an all-day event or ISO datetime (preferably with an offset) for a timed event.

If the Google Calendar connection lacks any required Calendar permission, the tool stays unavailable until the user reconnects and grants it.

## [`google_tasks`]

`google_tasks` works with the connected user's Google Tasks lists through two risk-scoped functions:

| Function | Actions | Behavior |
| --- | --- | --- |
| `google_tasks_read(action, ...)` | `list_task_lists`, `list_tasks` | Returns up to 1,000 task lists with their IDs and titles, or up to 100 tasks per page from one list, including subtasks and tasks assigned to the user from Google Docs or Chat. Completed tasks, including those completed in Google's own apps, appear only with `show_completed=True`. |
| `google_tasks_write(action, ...)` | `create`, `update`, `delete` | Creates a task with optional notes, due date, and `parent_task_id`; changes only the fields you pass (`title`, `notes`, `due`, or `completed`, passing `""` as `notes` or `due` to remove that field); or deletes one task (deleting a task assigned from Google Docs or Chat also deletes the original assignment). |

Both `google_tasks_read` actions return a `nextPageToken` when more results remain.
Every action uses the user's default list, `@default`, when no `task_list_id` is given.
Due dates use `YYYY-MM-DD`, because Google Tasks stores a due day without a time.

| Option | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `read_tasks` | `boolean` | `no` | `true` | Expose `google_tasks_read()` (`list_task_lists` and `list_tasks`). |
| `manage_tasks` | `boolean` | `no` | `true` | Expose `google_tasks_write()` (`create`, `update`, and `delete`). |

```yaml
agents:
  assistant:
    tools:
      - google_tasks:
          read_tasks: true
          manage_tasks: true
```

```python
google_tasks_read(action="list_tasks")
google_tasks_write(action="create", title="Renew passport", notes="Bring two photos", due="2026-10-15")
google_tasks_write(action="update", task_id="dGFzay0x", completed=True)
```

## [`cal_com`]

`cal_com` uses the Cal.com v2 API at `https://api.cal.com/v2` to look up availability and manage bookings.
It provides `cal_com_read()` (`available_slots`, `upcoming_bookings`) and `cal_com_write()` (`create_booking`, `reschedule_booking`, `cancel_booking`).
Slot lookup and new bookings use the configured `event_type_id`.
Returned times are converted from UTC into `user_timezone`.
Use the per-function `enable_*` flags when an agent should, for example, only check availability or only manage existing bookings.

| Option | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `api_key` | `password` | `no` | `null` | Cal.com API key; set it through the dashboard or credential store, not inline YAML. |
| `event_type_id` | `number` | `no` | `null` | Cal.com event type ID used for slot lookup and new bookings. |
| `user_timezone` | `text` | `no` | `null` | IANA timezone for returned booking times; `America/New_York` when unset. |
| `timeout` | `number` | `no` | `30` | Per-request HTTP timeout in seconds. |
| `enable_get_available_slots` | `boolean` | `no` | `true` | Enable `cal_com_read(action="available_slots")`. |
| `enable_create_booking` | `boolean` | `no` | `true` | Enable `cal_com_write(action="create_booking")`. |
| `enable_get_upcoming_bookings` | `boolean` | `no` | `true` | Enable `cal_com_read(action="upcoming_bookings")`. |
| `enable_reschedule_booking` | `boolean` | `no` | `true` | Enable `cal_com_write(action="reschedule_booking")`. |
| `enable_cancel_booking` | `boolean` | `no` | `true` | Enable `cal_com_write(action="cancel_booking")`. |
| `all` | `boolean` | `no` | `false` | Enable every Cal.com function regardless of the `enable_*` flags. |

Every function needs `api_key`, and slot lookup and new bookings also need `event_type_id`; supply them as stored credentials or through the `CALCOM_API_KEY` and `CALCOM_EVENT_TYPE_ID` environment variables.

```yaml
agents:
  scheduler_assistant:
    tools:
      - cal_com:
          event_type_id: 123456
          user_timezone: America/Los_Angeles
          enable_cancel_booking: false
```

```python
cal_com_read(action="available_slots", start_date="2026-04-01", end_date="2026-04-07")
cal_com_write(
    action="create_booking",
    start_time="2026-04-03T17:00:00+00:00",
    name="Alex Example",
    email="alex@example.com",
)
cal_com_read(action="upcoming_bookings", email="alex@example.com")
```

## Related Docs

- [Tools Overview](https://docs.mindroom.chat/tools/)
- [Per-Agent Tool Configuration](https://docs.mindroom.chat/tools/#per-agent-tool-configuration)
- [Scheduling](https://docs.mindroom.chat/scheduling/)
