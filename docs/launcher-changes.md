# Assistant changes: what was tried, what was predicted, what happened

A record of every change to how the assistant plans or acts: the prompt, a tool, a rule the launcher applies to a plan, the model.
It exists so that the reasons survive the change. When the model is replaced, each rule here was written for the model before it and
has to be scored again on the new one: a rule that helped the old model can hurt the next (Yu et al., "Self-Improvement Memory
Enables Continual Recursive Self-Improvement", arXiv:2611.18856, 2026, whose idea this file is).

For each change: the problem and its suspected cause; the change; **what it was predicted to fix, written before scoring**; what the
scores were before and after; and what is known to be wrong with it. Changes that did not work are kept.

## How scores are taken

- Rows: `phrases.json` (frozen, 66), `phrases-fresh.json` (held-out paraphrases, 57), `phrases-followup.json` (17) and the generated
  dev set (644 rows of names, values and phrasings the training set never uses). `EMIT_TRAINING_SET=1 ./gradlew :app:testDebugUnitTest
  --tests '*EmitTrainingSet*'` writes them with the facts the launcher would send.
- Replies: the planner GGUF through llama.cpp's raw `/completion` on a Mac (`uno-agent-training/scripts/eval_gguf.py`), temperature 0,
  no grammar. This is the bare model: on the phone a reply that breaks a rule is sent back once with the reason, which is not replayed.
- **Plan score** (`ScorePlans`): the reply is the expected plan, value for value.
- **Outcome score** (`ScoreOutcomes`, unreleased, after 0.142.0): the reply and the expected plan are each run through the real loop against a phone
  that records what is done to it; the row passes when both turns end the same way and do the same things. This is the number to move.
  It sees what the launcher does to a plan after the model wrote it, and does not call two right plans different.
- The dev set was held out until 27 Nov 2026. Entries 2 and 3 below were written after reading its misses, so for those rules it is no
  longer held out. The next rows that are truly unseen are the ones from the phone's own log (`ImportAssistantLog`).

## Baseline, 27 Nov 2026

Model `agent-v4-Q4_K_M.gguf`, catalogue `b13ce3444d307385`, launcher 0.142.0.

| Set | Plan exact | Outcome same |
|---|---|---|
| Frozen | 64 / 66 | 65 / 66 |
| Held-out paraphrases | 56 / 57 | 56 / 57 |
| Follow-ups | 17 / 17 | 17 / 17 |
| Dev | 578 / 644 | 600 / 644 |

Dev misses by cause (outcome): a different value 22; acted instead of asking 9; refused instead of asking 4; a different thing 3; the
reply could not be used 3; asked instead of acting 2; refused instead of acting 1.

What the misses were: the model copies the request's command words into a value it has not seen that verb for ("pencil in physio" as
an event's name, "stick lemons" as a list item); unfamiliar verbs are refused or planned as a note ("pencil in a site visit"); a
polite tail is taken as content ("write to Gran thanks" sends "thanks"); "drop the volume" is 0, not a step down. Wrong tools, broken
JSON and made-up numbers are rare. The frozen and held-out sets are at their ceiling and no longer tell changes apart.

## 1. Outcome scoring (unreleased, after 0.142.0)

- **Problem.** The plan score failed "capital of peru" against "the capital of peru", and could not see that the launcher already
  asks for a time nobody gave whatever the model writes.
- **Change.** `OutcomeScorer`, `RecordingEnv`, `ScoreOutcomes` (test code only).
- **Predicted.** The article row passes; dev rises by the rows the launcher already rescues.
- **Result.** Frozen 64 to 65; dev 578 to 600 (22 plans that differ in wording and come to the same thing).
- **Known limits.** A search offer's words are not compared (the launcher takes them from the request). Apps cannot be faked in a unit
  test, so two `open_app` plans naming different apps score the same. The retry after a broken reply is not replayed.

## 2. Command words taken off a value (unreleased, after 0.142.0)

- **Problem.** 16 distinct dev rows: "pencil in physio at 3" made an event called "pencil in physio"; "stick lemons on my list" added
  "stick lemons". Cause: the model has not seen those verbs, and copies from the start of the request.
- **Change.** `LeadIn.stripped`, used by `mended` in the calendar tool ("pencil in"), the checklist tool ("stick", "pop", "chuck", only
  when the request goes on to name the list) and the note tool ("jot down", "note down", "write down", "make a note of"). Only when the
  request itself begins with the phrase.
- **Predicted.** The single-step "pencil in" and "stick/pop … on my list" rows pass (about 16 of the 22 wrong values); nothing else moves.
- **Result.** Scored together with entry 3: dev 600 to 618, 18 rows fixed, no row made worse. Of the 18, 16 are this rule's by count of the rows it touches; the two were not scored apart.
- **Checked.** `HarnessRulesTest.noRuleChangesAPlanThatIsAlreadyRight`: every expected step of every row goes through these rules and comes out unchanged. (The outcome score cannot show a rule spoiling a right plan, because the expected plan goes through the same rules.)
- **Known limits.** Not applied past the first step of a plan (two dev rows: "…, switch focus off and stick renew the bus pass on my
  list" still adds "stick renew the bus pass"): the request does not begin with that step's verb. "book" and "schedule" are left
  alone, since "book club at 7" is an event. Written from dev misses: a new model must be scored without it too.

## 3. One step for another (unreleased, after 0.142.0)

- **Problem.** "write back to Mateo saying call you after lunch", with nothing from Mateo waiting and Mateo's number known, was planned
  as a reply and ended as "I don't see a message from Mateo" (2 dev rows). The opposite case, a message to a made-up number when the
  person's message is waiting, was already mended by a rule written into the loop (`AgentLoop.repaired`).
- **Change.** `Tool.instead`: a tool may say which step was plainly meant in its place. The loop asks each step once and knows no rule
  itself. `MessageTool.instead` is the old rule, moved; `ReplyTool.instead` is the new one (a name with nothing waiting and exactly one
  known number becomes a message, opened and not sent).
- **Predicted.** The two "write back to Mateo" rows pass; the old rule behaves as before (its tests are unchanged).
- **Result.** Scored together with entry 2 (dev 600 to 618); the two Mateo rows are among the 18. The loop's existing tests pass untouched.
- **Known limits.** Two known people of that name are not guessed between: the turn still says nobody is waiting. On the phone the name has to be one Uno looks up in contacts, and `GroundingLogic.namesIn` does not look up a lower-case name after "to" ("write back to mateo"): not checked on a phone.

## 4. A time looked up in the calendar (unreleased, after 0.142.0)

- **Problem.** "wake me 30 minutes before my first meeting tomorrow" ended as "What time should the alarm be for?". The planner plans
  once and cannot look anything up.
- **Tried first, and it does not work with this model.** Putting tomorrow's calendar in `<context>`: the model writes the person's own
  words for the time ("30 minutes before my first meeting tomorrow") whether or not the calendar is there, and never works out a time.
  A second turn carrying what was found ("Found: Calendar tomorrow: …"): the same. So read-only tools and a second planning round were
  **not built**: they change the catalogue the model was trained on and it would not use them. They need a retrained planner.
- **Change.** Because the model copies those words faithfully, the launcher reads them: `EventTime` parses "<how long> before <the
  first / the next / a named> event (today / tomorrow)", the alarm tool looks the event up (`ToolEnv.events`, calendar permission),
  and the result says which event it found. Nothing nobody asked for is worked out, and what cannot be found or set is said.
- **Predicted.** No eval row moves (none asks for this). The three probe phrasings resolve.
- **Result.** As predicted; covered by unit tests, not by the eval set. **No rows of this kind exist yet**: add them from the log.
- **Known limits.** Alarms only (not "a timer until my next meeting", which the model answers with a question). An alarm has no date,
  so only events within a day. Not run on a phone.

## 5. Recovering from a step that failed: not built

- **Tried.** Sending the request back with the failure ("That did not work: I couldn't find an app called spotify. Installed apps
  like it: Spotube, Music."). The model asked "Which app should I open?" or refused. It does not repair a plan from a failure message.
- **What already works.** A reply that breaks a rule (a value not in a tool's choices) is sent back once with the reason, and the model
  does fix those: "time how long this takes" came right on the second try.
- **Left as it is.** A failed step stops the plan and is said. Worth trying again with a retrained planner.

## 6. Rows from the phone's own log (unreleased, after 0.142.0)

- **Problem.** Every row so far was written at a desk, and on the frozen and held-out sets the model misses one row each.
- **Change.** `LogRows`, `ImportAssistantLog`: an exported assistant log becomes `log-rows.json` (turns rated up: rows as they stand)
  and `log-review.json` (thumbs-down, undone, refused, failed or turned down: rows that need their right answer written).
- **Predicted / result.** Nothing to score until a log is exported from the phone.

## 7. An Uno Lab too old to plan (unreleased, after 0.142.0)

- **Problem.** With tasks switched on and an Uno Lab from before the planner, every task ended in "I couldn't reach the planner".
- **Change.** `AgentRouting.labVersion`: the connected Lab's version is noted when it is first spoken to, and tasks go to the answer
  path while it is too old. A newer Lab connecting is seen.

## 8. The second contract, and a corpus for a planner that reads its tool list (unreleased, after 0.142.0)

- **Problem.** Three things the 2B planner (v4) could not be taught by a rule in the launcher: looking a fact up before planning,
  planning again after a step failed (entries 4 and 5 above: it copies words and does not reason from a result), and tools it was not
  trained on (its list is pinned by hash because it remembers the list). And the everyday requests it has no tool for: a photo, an
  email, the ringer, a song by name, brightness, a screenshot, a new contact, an app's settings, the alarms, the calendar.
- **Measured first.** Untuned, on the old rows and scored by outcome: the 4B base gets 51 / 57 held-out paraphrases and 128 / 161 dev
  rows, against the tuned 2B's 56 and 152. So the 4B starts close to the tuned 2B with no training at all, and misses mostly on the
  reply's shape (9 replies that could not be used), which is what training fixes.
- **Change.** `Catalogue.V2` (docs/agent/protocol-v2.md): `{"look":[…]}` and the `Found:` turn, the `Tried:`/`Failed:` turn, five
  steps, a wider grammar alphabet (an address's `@`), and `ToolRegistry.next`: the nineteen, the three the launcher recognised itself
  (reminder, Uno's Style, Uno's settings) and ten new tools. The first contract is untouched and stays the default
  (`AgentRouting.protocol`). `CorpusV2`: 26,172 training rows in which **every row has its own tool list** (the tools it needs, most
  of the rest, a few of 24 made-up ones, shuffled), with the same request refused when its tool is taken out; 1,272 dev and 655 test
  rows with their own names, values and phrasings; and 8 made-up tools that are in no training row at all.
- **Predicted** (written before any model was trained on it). A 4B trained on this: at or above the tuned 2B on the regression rows
  (the old frozen sets under the new contract); above 90 % exact on dev; and well above chance on the held-out tools, which is the
  number that says whether the next tool needs a training run. No prediction is made for how high: nothing like it has been measured here.
- **Result.** Not yet: the training is to be run on a larger machine with the kit (`uno-planner-training`).
- **Known limits.** The new rows' phrasings are templates written at a desk, and the planner's known weakness is a verb it has not
  seen; the kit's optional `augment` stage (rewordings from a larger model, filtered) is the answer to that and has not been run. The
  look and failed turns are a few hundred distinct requests seen under many lists, not thousands of distinct ones. On the phone, the
  ringer, brightness and device tools are offered only where the permission each needs has been given, and none of the new tools'
  phone-side code has run on a phone. Uno Lab's planner context (2,048 tokens) is smaller than a turn under the new list (up to about
  2,800): Lab must be changed before a phone can use this contract.

## Not changed, and why

- **Three steps at most.** The limit is in the prompt, the grammar and every training row (none has more than three). Raising it in
  the executor alone does nothing; it belongs with a retraining.
- **Keeping the tool list cached between turns** is Uno Lab's to do, not the launcher's.
