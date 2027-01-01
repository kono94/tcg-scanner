// Technical notes (times per step, errors, how the last visit ended) that go to the server with the next shared
// scan (src/feedback.ts). They stay in memory and are never sent when sharing is off.
export interface Note { what: string; [detail: string]: unknown }

const MAX_NOTES = 60;
/** They travel in the address of the upload, whose length is limited; too long an address would lose the photo. */
const MAX_LENGTH = 4000;
const notes: Note[] = [];

export function note(what: string, details: Record<string, unknown> = {}): void {
  notes.push({ what, ...details });
  if (notes.length > MAX_NOTES) notes.shift();
}

/** The notes since the last call: the newest ones that fit. */
export function takeNotes(): Note[] {
  const all = notes.splice(0);
  let length = 0, from = all.length;
  while (from > 0 && (length += JSON.stringify(all[from - 1]).length) <= MAX_LENGTH) from--;
  return all.slice(from);
}
