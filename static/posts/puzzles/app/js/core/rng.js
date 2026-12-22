// Seeded random numbers. Every puzzle is built from one seed, so the same seed and level always give the same puzzle.

/** Return a random source seeded by a 32-bit integer (mulberry32). */
export function makeRng(seed) {
  let s = seed >>> 0;
  const next = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const rng = {
    /** Float in [0, 1). */
    float: next,
    /** Integer in [a, b], both ends included. */
    int: (a, b) => a + Math.floor(next() * (b - a + 1)),
    /** One element of a non-empty array. */
    pick: (arr) => arr[Math.floor(next() * arr.length)],
    /** A shuffled copy of an array. */
    shuffle: (arr) => {
      const a = arr.slice();
      for (let i = a.length - 1; i > 0; i--) {
        const j = Math.floor(next() * (i + 1));
        [a[i], a[j]] = [a[j], a[i]];
      }
      return a;
    },
    /** k distinct elements of an array, in random order. */
    sample: (arr, k) => rng.shuffle(arr).slice(0, k),
    /** true with probability p. */
    chance: (p) => next() < p,
  };
  return rng;
}

/** A fresh random 32-bit seed. */
export function randomSeed() {
  if (globalThis.crypto && globalThis.crypto.getRandomValues) {
    return globalThis.crypto.getRandomValues(new Uint32Array(1))[0];
  }
  return Math.floor(Math.random() * 4294967296);
}
