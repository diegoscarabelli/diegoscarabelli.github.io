// Small line icons (24 x 24 grid, drawn with currentColor). Decorative: buttons carry their own text.

const wrap = (d, sw = 2.2, size = 20) =>
  `<svg class="icon" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${d}</svg>`;

export const icons = {
  check: (size) => wrap('<path d="M5 12.5l4.5 4.5L19 7.5"/>', 2.8, size),
  cross: (size) => wrap('<path d="M6 6l12 12M18 6L6 18"/>', 2.8, size),
  close: (size) => wrap('<path d="M6 6l12 12M18 6L6 18"/>', 2.2, size),
  skip: (size) => wrap('<path d="M5 5l8 7-8 7M15 5v14"/>', 2.6, size),
  lock: (size) => wrap('<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>', 2.2, size),
  bulb: (size) => wrap('<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2V16h5v-.1c0-.8.4-1.5 1-2A6 6 0 0 0 12 3z"/>', 2.2, size),
  chevron: (size) => wrap('<path d="M6 9l6 6 6-6"/>', 2.2, size),
};

/** The colorful start illustration: a punched paper and a few loose pieces, in the puzzle colors. */
export const illustration = `<svg class="hero-art" viewBox="0 0 350 120" width="350" height="120" role="img" aria-label="Colorful puzzle pieces">
<rect width="350" height="120" rx="18" fill="var(--hero-bg)"/>
<g transform="translate(22,16)">
<rect width="88" height="88" rx="4" fill="var(--pz-paper)" stroke="var(--pz-ink)" stroke-width="2"/>
<path d="M22 2v84M44 2v84M66 2v84M2 22h84M2 44h84M2 66h84" stroke="var(--pz-paper-line)"/>
<g fill="var(--pz-hole)" stroke="var(--pz-ink)" stroke-width="1.5"><circle cx="11" cy="11" r="6.2"/><circle cx="77" cy="11" r="6.2"/><circle cx="33" cy="55" r="6.2"/><circle cx="55" cy="55" r="6.2"/></g>
</g>
<g stroke="var(--pz-ink)" stroke-width="2.5">
<rect x="150" y="22" width="46" height="46" rx="6" fill="var(--pz-yellow)" transform="rotate(-8 173 45)"/>
<rect x="196" y="56" width="40" height="40" rx="6" fill="var(--pz-red)" transform="rotate(10 216 76)"/>
<rect x="240" y="20" width="54" height="54" rx="6" fill="var(--pz-blue)" transform="rotate(6 267 47)"/>
<polygon points="300,100 330,44 338,104" fill="var(--pz-green)"/>
<circle cx="168" cy="92" r="16" fill="var(--pz-purple)"/>
</g>
</svg>`;
