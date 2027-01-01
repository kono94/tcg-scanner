import { afterEach, describe, expect, it, vi } from 'vitest';
import { note, takeNotes } from '../src/diagnostics';
import { computeAtStart } from '../src/inference/compute';

describe('technical notes', () => {
  it('are handed out once', () => {
    note('read', { ms: 740 });
    expect(takeNotes()).toEqual([{ what: 'read', ms: 740 }]);
    expect(takeNotes()).toEqual([]);
  });

  it('keep the newest ones within the length of an upload address', () => {
    for (let i = 0; i < 100; i++) note('error', { i, message: 'x'.repeat(200) });
    const taken = takeNotes();
    expect(JSON.stringify(taken).length).toBeLessThan(4200);
    expect(taken.length).toBeGreaterThan(10);
    expect(taken.at(-1)).toMatchObject({ i: 99 });
  });
});

describe('how an iPhone computes', () => {
  afterEach(() => { vi.unstubAllGlobals(); });
  const phone = () => {
    const kept = new Map<string, string>(), page = Object.assign(new EventTarget(), { hidden: false });
    vi.stubGlobal('localStorage', { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => kept.set(k, v), removeItem: (k: string) => kept.delete(k) });
    vi.stubGlobal('document', page);
    vi.stubGlobal('window', page);
    return { hide: (hidden: boolean) => { page.hidden = hidden; page.dispatchEvent(new Event('visibilitychange')); }, leave: () => page.dispatchEvent(new Event('pagehide')) };
  };

  it('goes back to one thread when the page died on screen', () => {
    const page = phone();
    expect(computeAtStart('detector')).toBe('detector');
    page.hide(true); page.hide(false);
    expect(computeAtStart('detector')).toBe('single');
  });

  it('keeps the choice when the page was left or closed in the background', () => {
    const page = phone();
    expect(computeAtStart('detector')).toBe('detector');
    page.leave();
    expect(computeAtStart('detector')).toBe('detector');
    page.hide(true);
    expect(computeAtStart('detector')).toBe('detector');
  });
});
