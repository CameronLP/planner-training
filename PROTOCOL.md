# The planner's contract, version 2

What the planner is trained to read and to write. The launcher sends exactly this; a model trained on it is only right while it does.
Contract hash `81b67dca241ba53c` (the whole list of 32 tools), from launcher commit `828f78cae574` (branch `planner-protocol-v2` of UnoLauncher).

## What the model is given

One system turn and one user turn, in ChatML, with thinking switched off:

```
<|im_start|>system
<instructions, rules, sources, and this phone's tool list>
<|im_end|>
<|im_start|>user
<context>
<facts from the phone: the date and time, and whatever the request's words point at>
</context>

<known>
<names the launcher resolved: people with numbers, apps, messages waiting>
</known>

Request: <what the person said>
<|im_end|>
<|im_start|>assistant
<think>

</think>

```

`<context>` and `<known>` are left out when there is nothing to say. The reply is one line of JSON, then `<|im_end|>`.

### The system turn, before the tools

```
You are the planner for Uno, a phone assistant. Turn what the person asks into the JSON described below. Use only the tools listed. Prefer the fewest steps. If a detail is missing (which person, which time), ask a question instead of guessing. If it cannot be done with these tools, refuse in one sentence and say what is missing. Reply with JSON only.

You plan tasks for a phone. Reply with JSON only, no prose.
To act: {"steps":[{"tool":"<name>","params":{"<param>":"<value>"}}]}
Every parameter must be present; give an unused optional one as an empty string.
If you must ask the person something first: {"clarify":"<question>"}
If it cannot be done: {"refuse":"<one sentence saying what is missing>"}
If it is a question you cannot answer from the phone, or a web search would help: {"search":"<what to search for, in the person's words>"}
If you need a fact from the phone that you were not given: {"look":["<source>"]}. You will be asked again with what was found.
Rules:
- Use only the steps the request asks for, 5 at most. Most requests are one step.
- Never invent a detail. If a time, a length, a number or a name is missing, ask with clarify.
- Copy times and lengths as the person said them ("an hour and a half", "tomorrow 3pm"). Do not convert or calculate.
- A value may be copied from the facts you were given (context, known, Found) when the request points at it ("this song", "my next meeting").
- Look only for a fact the request needs and you were not given, at most once. After Found, plan, ask or refuse; never look again.
- After Failed, do not repeat the step that failed: plan another way, ask, or refuse and say why.
- Use only the tools listed here. The list changes from phone to phone; a tool that is not listed does not exist.
- Never make up a web address. If no listed tool does what is asked (ordering, booking, paying), refuse.

Sources you may look at:
- calendar: events in the next 7 days, with their times and where they are
- contacts: people the request names, with their numbers
- apps: the apps that are installed
- alarms: the next alarm
- notes: the note, the checklist and the counters on Home
- place: the last known location

Tools:
```

After `Tools:` comes one block a tool, for the tools **this phone has right now**. The list differs from phone to phone and from turn
to turn (a tool whose permission is missing is not listed), which is why every training row has a list of its own. A block looks like:

```
- email: Opens a new email as a draft, not sent. to: an email address. subject and body: the words given, if any.
  for: "email sam@example.com"; "write an email to jo@example.org saying the report is attached"; "email ana@example.com about friday"
  params: to(text), subject(text, optional), body(text, optional)
```

## What the model writes

Exactly one of:

| Reply | When |
|---|---|
| `{"steps":[{"tool":"timer","params":{"length":"20 minutes","label":""}}]}` | To act. One to five steps, in the order asked. Every parameter is present; an unused optional one is `""`. Numbers and booleans are bare. |
| `{"clarify":"How long should the timer be?"}` | Something only the person can supply is missing. |
| `{"refuse":"I can't set a timer on this phone."}` | No listed tool does it, or it cannot be done. One sentence saying why. |
| `{"search":"train times to York"}` | A question the phone cannot answer; a web search is offered to the person, never run unasked. |
| `{"look":["calendar"]}` | A fact is needed that was not given. One or two sources. The launcher reads them and asks again. |

On the phone the reply is held to a grammar generated from the same tool list (`data/grammar.gbnf` is the one for the whole list).

## Turns that take more than one question

Each is the same request sent again with lines added after it, inside the same `Request:`.

**After a look**, what was found, a line a source, in the words the phone's own formatter writes:

```
Request: give mateo a ring
Found:
- contacts: Mateo (555 0144)
```

```
Request: tell Dana what time my dentist starts
Found:
- calendar: Calendar (next 7 days):; Sat 28 Nov 2:00 PM: Dentist (at the Northside Clinic); Thu 3 Dec 10:00 AM: Offsite
```

The model then plans, asks or refuses. It may not look again. A source with nothing says `nothing`.

**After a step failed** (only a plan's first step, with nothing yet done), what was tried and why it failed:

```
Request: open Spotify
Tried: {"tool":"open_app","params":{"app":"Spotify"}}
Failed: I couldn't find an app called "Spotify".
```

The model plans another way, asks, or refuses saying why. It does not repeat the step.

**After a reply that broke a rule** (a tool that is not listed, a value not among the choices):

```
Request: put my phone on vibrate
(Your last reply could not be used: mode must be one of ring, vibrate, silent. Reply again.)
```

**After a question back**, the person's answer (this is from the first contract and unchanged):

```
Request: add interview to my calendar
You asked: When does it start?
Answer: thursday at noon
```

## The rules the data teaches

- **Copy, do not calculate.** A time or a length goes into the plan in the person's words ("an hour and a half", "30 minutes before my
  first meeting tomorrow"); the launcher reads it. No row asks the model to do arithmetic or to turn a day into a date.
- **A value may come from a fact that was given** when the request points at it ("this song", "my next meeting"), and only then.
- **Look only for what is needed and missing**, once.
- **Nothing is invented**: a number, an address or a time nobody gave is asked for.
- **The list is read, not remembered**: a request whose tool is not in the list is refused, in the same words that are acted on when it is.

## The families of rows

| Family | What it teaches |
|---|---|
| `v1-*` | The first corpus: the nineteen original tools, questions back, refusals, search offers, follow-ups, replies to messages. Each row twice, under two different lists. |
| `new-tool` | The thirteen tools added with this contract. |
| `made-up-tool` | Tools that exist only in the data (a thermostat, a garage door, …), so that the list is read. |
| `unseen-tool`, `unseen-tool-absent` | **Test only.** Made-up tools that are in no training row. |
| `tool-absent` | A request whose tool was taken out of the list: refused. |
| `look`, `found`, `found-ask`, `found-nothing` | Asking for a fact the request's words did not bring; planning from it; asking when it does not say enough (or names two people); saying so when there is nothing. |
| `fact-given`, `fact-ask`, `fact-missing` | A fact that came with the request: used with no look; asked about when it does not say enough (an event with no place); and said to be missing when the phone has nothing (nothing playing, an empty calendar). |
| `event-time` | A time given by the calendar, copied as said. |
| `failed` | Planning again after a step failed. |
| `retry` | Answering again after a reply that broke a rule. |
| `multi-4`, `multi-5` | Four and five things at once. |
| `clarify` | A new tool with something missing. |
| `regression` | The first contract's frozen test sets, under this one. Not trained on. |
| `…+reworded` | Rows the optional `augment` stage added. |

## Sources the model may look at

- `calendar`: events in the next 7 days, with their times and where they are
- `contacts`: people the request names, with their numbers
- `apps`: the apps that are installed
- `alarms`: the next alarm
- `notes`: the note, the checklist and the counters on Home
- `place`: the last known location

Each is something the phone itself holds. Nothing written by other people (a notification's words, a web page) can be asked for.

What the phone always sends when there is something to say is not on the list, because there is never more to find: what is playing, a running timer, the battery, the date. And a fact the request's own words point at (the calendar for "my next meeting") is sent with the request, in `<context>`. So the model looks only for what the words did not bring: an event called by its own name, a person the launcher's own lookup missed.

## The tools

- `timer`
- `stopwatch`
- `torch`
- `focus`
- `note`
- `alarm`
- `open_app`
- `dial`
- `message`
- `open_url`
- `calendar_event`
- `web_search`
- `settings_panel`
- `reply`
- `timer_cancel`
- `media`
- `volume`
- `checklist_add`
- `directions`
- `reminder`
- `camera`
- `email`
- `ringer`
- `play`
- `brightness`
- `device`
- `contact_add`
- `app_info`
- `alarms_show`
- `calendar_open`
- `uno_style`
- `uno_settings`

Made-up, in training lists: `thermostat`, `lights`, `garage_door`, `vacuum`, `sprinkler`, `blinds`, `door_lock`, `tv`, `fan`, `oven`, `print`, `car`, `coffee`, `speaker_group`, `plug`, `doorbell`, `scale`, `water`, `parking`, `expense`, `workout`, `translate_screen`, `scan`, `hotspot_share`.

Made-up, held out of training: `aquarium`, `pet_door`, `ev_charge`, `pool`, `ticket`, `air_purifier`, `meter_reading`, `bin_day`.
