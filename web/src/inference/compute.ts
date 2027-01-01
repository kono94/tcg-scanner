// How an iPhone computes. One CPU thread is what the app is made for there, because WebKit closes pages that use too
// much memory. 'detector' is a test the user switches on: the GPU finds the cards, the CPU does the rest.
export const PHONE_COMPUTE = ['single', 'detector'] as const;
export type PhoneCompute = (typeof PHONE_COMPUTE)[number];

/** Set while the app is on screen with a test: still there at the next start, the page died in use. */
const IN_USE = 'tcg-compute-in-use';

/** The way to compute at this start: back to one thread when the page died in use with the test. */
export function computeAtStart(chosen: PhoneCompute): PhoneCompute {
  try {
    if (localStorage.getItem(IN_USE)) { localStorage.removeItem(IN_USE); return 'single'; }
    if (chosen === 'single') return chosen;
    const mark = (inUse: boolean) => { try { if (inUse) localStorage.setItem(IN_USE, chosen); else localStorage.removeItem(IN_USE); } catch { /* storage unavailable */ } };
    mark(true);
    // Pages in the background are closed routinely; leaving the page is no crash either.
    document.addEventListener('visibilitychange', () => mark(!document.hidden));
    window.addEventListener('pagehide', () => mark(false));
    window.addEventListener('pageshow', (e: PageTransitionEvent) => { if (e.persisted) mark(true); });
  } catch { /* storage unavailable */ }
  return chosen;
}
