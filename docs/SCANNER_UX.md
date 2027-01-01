# Scanner interaction and overlay specification

Status: updated 2026-10-16; implemented in the browser scanner (`web/src/ui/`); automated checks use desktop Chrome with a test-video mock. It does not claim benchmarked device camera behavior or measured recognition accuracy.

## Primary use cases

Single cards and multi-card scenes are equally important from the first implementation. A typical nine-card binder page is a required scenario, not a fixed input or maximum. Support zero, one, and variable multiple detections, other pocket layouts, partially filled pages, loose cards, and more than nine cards under explicit resource budgets. A grid is an optional framing aid, not ground truth or a recognition shortcut. Collection/annotations follow `DATA_COLLECTION.md`.

The user should always understand what to point at, whether to hold still, which cards are ready, what needs attention, and when to turn the page. Show the card faces throughout. The default mode waits for scene stability, captures once, and processes/reviews that fixed image without continuous card tracking. Keep controls responsive while recognition runs; other card results remain available. See [the stable-frame policy](CAPTURE_CYCLE.md) for configuration and lifecycle.

## Screen composition

- **Top:** compact scanner title, page/single mode choice, and truthful status: `Hold steady`, `Scan in 0.8 s`, `Finding cards`, or `Review page`. Expose trigger mode, steady duration, and optional repeat interval in settings. Put technical telemetry behind an explicit diagnostics control; no default frame sizes, raw scores, track IDs, or FPS labels.
- **Camera area:** live framing guides and steady/countdown cues before capture; detection starts after capture, so do not invent live card boxes. Show thin white outlines on actual detections in the fixed captured image, clearly labeled as captured. Prefer corner brackets or light quadrilateral strokes over heavy filled boxes. A restrained white scan-line traverses the captured region once when a usable capture is accepted. It represents acquisition, not model execution progress.
- **Per-card status:** small anchored badge with a physical-instance number and icon: queued, working, check, or attention. Confirmed outlines may use a restrained success accent; pair it with a check so meaning survives grayscale. Keep names, prices, and match percentages out of nine-card overlays.
- **Bottom:** one short instruction and real page counts, such as `6 ready · 2 checking · 1 needs attention`. A compact activity indicator appears only while work is pending. Show one contextual primary action: capture, review, retry selected, or next page.
- **Selection/review:** see [Review of a scan](#review-of-a-scan). Candidate thumbnails carry the card name and number. Cards of the expected game (the capture's matched cards, else the binder's saved cards) are listed first. That is display order only, never match evidence. A catalog search by name or number is available there as well as in the Collection. Prices load independently.

Use a dark camera scrim only behind instructions/chrome where needed for contrast. Do not dim or blur all card faces while processing. Keep labels inside the visible preview and resolve collisions; show a selected card's details rather than stacking nine wide labels.

## Review of a scan

The result opens by itself when reading and prices are done (not in repeat-while-steady mode): one card in the photo opens
as that card, several open as a page. Every review screen closes with the X at the top left. Code:
`src/recognition/checklist.ts` (which lines, states and questions; no UI), `src/ui/view.ts`, `src/ui/zoom.ts`.

**One card.** The scan stands beside the catalog picture, then the state (`All set`, `2 questions for you`, `Kept open`),
name, price (a range while the version is open) and one line per fact: set code or number, language, rarity, edition
or version. A line says where its value comes from, always with icon, colour and words:

| Line | Sign | Meaning |
| --- | --- | --- |
| Sure | green check | Read on the card, chosen by the user, or the only possibility; a read set code shows its spot on the scan |
| Assumed | blue diamond | Not read; the note says why it is not asked (`only €0.36 apart`, `same price`) |
| Open | orange triangle | The user decides |
| Not available | grey circle | Not read and nothing to choose |

Only one question is open at a time, the others say `comes next`. Its panel shows the spot of the card to look at, with
room around it so the text stays readable when the outline is a little off, and the answers with their prices. An answer turns the line green and opens the next question, or the next question disappears
because it no longer changes the price by €5 (see [the value policy](MATCH_AND_VALUE_POLICY.md)). `Change` reopens a line,
`Not sure, keep it open` keeps the price range. No percentages: the scores are not calibrated. `Not this card?`,
`Show in photo` and `Price details` stay closed until tapped. The last step is `Save and scan next`.

**Several cards.** The page shows every card with number, sign and price, the total of the settled cards plus the number of
open ones, and how many need the user. `Check N cards` leads through those only; buttons at the top jump between them
and turn green. After an answer nothing moves by itself: `Next: card 6`, then `Back to the page`. `Later` saves the page
with its open cards. Settings → After a scan can start with the open cards right away.

**Names.** `Page N` is a photo of several cards. A card scanned on its own is `Card N` of its binder, takes no page number and
is a card row in the Collection. `Split into single cards` on a saved page turns its cards into such cards; they keep their
values, answers and pictures. It asks first, because there is no way back.

**Dropping a scan.** The bin at the top right of the review throws the scan away without saving it and returns to the
camera; `Scan again` does the same, but the bin says so.

**Zoom.** Tapping the scan shows it full screen, always starting with the whole card at 1.0×, up to 6×: pinch, double tap,
drag, slider, −/+. The level is always shown. `Whole card`, the set code and `Edition` jump to their spot.

**Short screens** (up to 760 px high): a small scan with name, price and state beside it, no catalog picture, and a read set
code and language in one line. Everything that can be tapped is at least 44 px. Checked at 390×844, 390×664 and 320×664
in desktop Chrome, not on phones.

## Preferred language, value ranges and review

Follow [the match and value policy](MATCH_AND_VALUE_POLICY.md). Preferred card
language is separate from interface language. Use it when observed language is
unknown, labeled `English assumed` or equivalent; clear observed evidence wins.
Preserve plausible language/printing/finish alternatives, rather than silently
confirming a default-language ID.

Each instance always has a compact value/review status. Keep price ranges in
selected-card details and page review so binder faces remain visible. Show the
preferred estimate separately from the plausible-versions range, coverage,
assumptions, market/currency and update time. Missing/incomplete prices remain
unknown. A compatible materially valuable alternative triggers `Check variant`
even if it differs from the preferred language. Explain the distinguishing mark
and offer `Inspect this card` for a closer capture of that same instance.
Recognition progress does not wait for prices. Page totals distinguish confirmed
values, provisional ranges and unpriced instances.

## Per-card state contract

| State | Visible treatment | Instruction / transition |
| --- | --- | --- |
| Locating | No invented boxes; optional page framing guide | `Fit the page in view` / `Point at a card` |
| Stabilizing | Live framing guide and conditional countdown; no fabricated detections | `Hold steady` / `Scan in 0.8 s`; motion resets the dwell |
| Queued | Instance number plus waiting mark, no running spinner | `Waiting to check`; bounded scheduler owns admission |
| Recognizing | White active outline and small working indicator | `Checking card`; corresponds to an executing job |
| Verifying | Compact checking badge | `Confirming match`; retrieval/detail evidence is being evaluated, with additional capture only if needed |
| Confirmed | Check badge and quiet outline | Identity remains inspectable while other cards progress |
| Needs attention | Attention icon and restrained amber outline | Specific reason: `Glare`, `Move closer`, `Not found`, or `Match unclear`; retry/skip available |
| Retired | Remove transient geometry | Late work cannot revive the card; confirmed capture remains in its page record |

These states must be explicit fields, independent of display strings and raw confidence. Presentation consumes immutable state snapshots. A queued card does not pretend to be running, and a nearest neighbor does not become confirmed merely because inference returned.

## Page capture and wait/review cycle

1. **Frame:** `Fit the page in view`. Page mode supports nine cards immediately; single mode uses the same lifecycle with one instance. Optional expected pocket count is user configuration, not inferred card presence.
2. **Acquire:** use a configurable continuous steady dwell (initial default 0.8 seconds) and show `Scan in X s`; reset on scene movement. Accept one immutable high-resolution capture, then run detection and extract crops from it. Show one white scan-line sweep. A low-resolution stability sample must not become the recognition source by accident. Manual capture remains available; later quality checks still apply.
3. **Process:** switch the main display to the clearly labeled captured image. Show `Finding cards`, then cards progress independently through queued → recognizing → verifying. Keep controls and per-card interactions responsive. All boxes and crops belong to this snapshot; no continuous object tracking is required. No new batch is admitted while it runs.
4. **Settle:** reading the card (set code, edition, collector number, finish) is part of the scan: a card gets its final state and the page its main button only after the reading, so the questions never change by themselves afterwards. While it runs the title says `Reading card N of M`. All cards are matched first, then read one at a time. A reading is given up after 20 s, and loading prices hold the page for at most 3 s. Completed cards show checks immediately. If work remains, `7 ready · 2 checking` conveys the wait cycle. When no work is pending, stop all working indicators. An unresolved card becomes needs-attention after a documented retry/time budget; no endless spinner or artificial post-result wait.
5. **Review:** derive summaries from actual instance states, such as `3 ready`, `8 ready · 1 needs attention`, or `12 cards found`. A nine-card summary is only one example. `All detected cards ready` means the detected list is resolved, not proof that no physical card was missed. Never require a count of nine or convert missing/unknown cards into success. Expected-versus-found hints remain visible. The user can answer, pick another card, or keep a card open.
6. **Continue:** save the capture once with `Save and scan next` (one card) or `Scan next page`. A partial save is labeled partial; skipped/empty positions are recorded separately and are never recognized IDs. Advance page generation before accepting new work. The next page starts acquisition immediately; callbacks from the previous page cannot alter it.

Automatic page-turn detection may later suggest a new page, but it must not silently create duplicate counts. The first implementation uses an explicit next-page boundary. Reopening/reviewing or saving the same page again is idempotent. An explicit rescan updates that page rather than making another copy.

The default auto-when-steady mode stops for review after one capture. Optional repeat-while-steady mode has a configurable cooldown (initial default 3 seconds after the previous batch settles). `Next scan in X s` is conditional on stability and availability; while busy show processing, not a second capture countdown. Repeated captures replace the active page's candidate revision, never add quantities. Pause automatic replacement during detail review/editing. See `CAPTURE_CYCLE.md` for the exact eligibility and save rules.

## Multi-card identity and scheduling

- The browser exposes a named scan session above captures and card instances; the UI
  calls them binder → page → card. Home shows the collection value and provides
  continue / new binder / finish and the workflow choice; Collection can rename,
  continue or delete any binder and lists all cards by value with a needs-a-check filter.
  Sessions continue across days and workflows, with one persistent capture
  counter. UI uses `Capture N`; legacy page numbers are preserved on migration.
  Session names are editable display metadata, never recognition evidence or
  physical-card identity. A rescan revises its capture rather than adding copies.
  Collection headings expose Delete collection, with an in-app confirmation of
  the group and capture count. Delete the group's saved crops and retire queue
  callbacks; deleting one group must not remove another or training originals.
- Batch processing shows its frozen capture while camera delivery is suspended,
  outlines the detected cards on it, confirms `Page N saved` there for at least a
  second, then returns to live preview after fresh pixels arrive. Automatic captures
  of an unchanged page are skipped with an `Already scanned` note. A repeat from a
  manual capture is held: a notice below the preview states `not saved` and offers
  `Keep anyway` and `Dismiss`. It is not counted or recognized as an admitted page
  until kept. Scanning and Done stay disabled until one is chosen; batch review
  offers both too. A capture also gives a short vibration (a click where unsupported).
- Maintain separate IDs for scan session, page instance, physical card instance/pocket, transient track, and catalog card. Two pockets with the same catalog ID are two copies. Grouping by catalog ID may change display, never silently delete a physical copy. The old duplicate-card setting must not suppress instances in a binder-page scan.
- Preserve stable display numbers within a captured page; use reading order once acquisition is stable rather than renumbering on every frame. Map crop/recognition results to the captured instances. Do not draw a stale snapshot box over a moved live page.
- With one recognition worker, retain the bounded crops of one immutable capture under a total memory cap. Nine-card support means nine independent progress states, not nine uncontrolled simultaneous model invocations. Unresolved instances receive fair opportunities; one expensive or ambiguous crop cannot starve the rest. Tracking modes may coalesce live crops later; snapshot mode does not maintain a live per-track crop queue.
- Favor recent sharp crops and known source transforms. Invalid/too-small crops produce a concrete quality cue. Partial or occluded cards are not stretched into falsely confident full-card matches.
- Preserve confirmed page results when the user requests a closer capture of a selected unresolved instance. Bind it explicitly to that instance and require review on conflicting evidence; do not automatically reassociate moving page coordinates. Whole-page recapture creates a replacement revision, not a union of old and new detections.
- Page-level progress counts physical instances, including repeated catalog IDs. `Ready` means confirmed; `checked` does not imply identified. Completion means no pending work, with any unknown/attention/skip states stated separately.

## Crop-flight timing (implemented in `web/src/ui/presenter.ts`)

The rectified crop's flight (photo → loupe → filmstrip) decorates real work and adapts to its speed:

- Results apply immediately: badges, counts and details update when a result arrives, not when a flight lands.
- The loupe shows a card only if its work is still running about 200 ms after it started. Fast cards skip it; slow ones (for example a hard verification) take it, so the loupe means "this one is taking a while".
- Cards that finish without the loupe fly straight from the photo to their slot. A flight starts within 150 ms of its trigger or not at all, with at most four in the air; the rest appear in their slot directly. No animation backlog builds up.
- A card that finishes mid-flight is redirected to its slot from where it is. Flights start from the detected quad, so the un-tilting shows the actual perspective correction.
- Reduced motion: no flights.

Measured in desktop Chrome/WebGPU (Apple-silicon Mac, test-video mock, 2026-10-16): detection about 40 ms, about 80 ms per card, nine cards settled about 1 s after capture. Reading a Yu-Gi-Oh! card adds about 0.5 to 2.5 s per card (same setup, 2027-01-01). Phone timings are not measured yet.

## Motion, responsiveness, and accessibility

Use one short capture sweep triggered by actual acquisition, not a perpetual scanner effect. Small wait indicators exist only for real running/verifying work. Use subtle state transitions with hysteresis so detector jitter does not flash the overlay. Honor reduced motion with static outlines and text; do not rely on animation or color to convey state. Avoid false percentage progress when model work is indeterminate.

Keep essential labels readable at a 320px viewport and provide touch targets of at least 44px where possible without overlapping neighboring cards. Put full details in review when an on-card target would become too small. Screen-reader announcements summarize meaningful count/state changes, not every frame or tracking update. Error states include an action, and pause/background/stop ends wait indicators and releases camera/frame resources.

## First acceptance scenarios

- One card and nine readable known cards: independent truthful state changes, no overlapping labels, one capture sweep, correct ready counts, and an idempotent page save.
- Nine-card page containing two identical copies: nine physical instances remain represented, including both copies.
- Eight known cards plus one unknown: eight can finish; unknown remains retryable/skippable; no all-success label or infinite wait.
- Empty pocket, glare, clipped edge, page movement, and pocket seams: no fabricated detections; specific guidance and truthful partial review.
- Page turn during inference, stop/restart, background/resume, and repeated capture: no old-page result, duplicate save, frozen indicator, or stale box over a moving preview.
- Delayed recognition and a slow device: bounded queue/crop memory, fair progress across all nine, responsive preview, distinct queued/running states.
- Moving scene, expired countdown while processing, changed settings, repeat scans, and manual override: no motion-triggered false capture, overlapping batches, timer backlog, stale live boxes, or duplicate accumulation. Stillness alone must not mark blur/glare as acceptable recognition quality.
- At 320px and with reduced motion: readable instructions, selectable details/review, no essential color-only information, no clipped controls.

Benchmark time to first confirmed result, time for all eligible actual instances to confirm, time to settled partial results, all-instance-correct scene rate, per-card precision/coverage, unknown handling, and physical-copy counts. Report by actual card count/layout, including zero-card negatives and nine-card binder pages. Use independent capture sessions; adjacent frames/crops from one session must not cross evaluation splits. Latency goals are proposals, not measured physical-phone performance.
