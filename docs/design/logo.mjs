// The ANVITHA mark: the letter A, built only from equations. Run: node docs/design/logo.mjs
// Method and rules for other letters are in DESIGN.md, "Logo".
import { writeFileSync } from "node:fs";

const PAPER = "#f6f4ee", INK = "#16130e", RED = "#b3291e";

// Grid 100 x 100. Apex (50,14), feet (18,86) and (82,86).
const L = (t) => [50 - 32 * t, 14 + 72 * t]; // left leg,  t in [0,1]
const R = (t) => [50 + 32 * t, 14 + 72 * t]; // right leg, t in [0,1]
const C = 0.64;                              // crossbar sits at t = C
const N = 9;                                 // stitched chords above the crossbar

const line = (a, b, width, extra = "") =>
  `<line x1="${a[0].toFixed(2)}" y1="${a[1].toFixed(2)}" x2="${b[0].toFixed(2)}" y2="${b[1].toFixed(2)}" stroke="${INK}" stroke-width="${width}" stroke-linecap="square"${extra}/>`;

// Chords L(C*i/N) -> R(C*(N-i)/N). Their envelope is a parabola inside the counter of the A.
const stitches = Array.from({ length: N - 1 }, (_, i) =>
  line(L((C * (i + 1)) / N), R((C * (N - i - 1)) / N), 0.55, ' opacity=".55"'));
// Construction lines: each leg carried past its ends, dotted.
const construction = [line(L(-0.14), L(1.1), 0.5, ' stroke-dasharray=".1 2.2" opacity=".6"'),
  line(R(-0.14), R(1.1), 0.5, ' stroke-dasharray=".1 2.2" opacity=".6"'),
  line([10, 86], [90, 86], 0.5, ' stroke-dasharray=".1 2.2" opacity=".6"')];

const svg = (body) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="1024" height="1024">\n${body.join("\n")}\n</svg>\n`;
const frame = `<rect width="100" height="100" fill="${PAPER}"/>\n<rect x="3" y="3" width="94" height="94" fill="none" stroke="${INK}" stroke-width="1.2"/>`;
const apex = (r) => `<circle cx="50" cy="14" r="${r}" fill="${RED}"/>`;

// Large: full construction. Small (16-64 px): only what survives at that size.
writeFileSync(new URL("./logo.svg", import.meta.url), svg([frame, ...construction, ...stitches,
  line(L(0), L(1), 3), line(R(0), R(1), 3), line(L(C), R(C), 1.8), apex(3.6)]));
writeFileSync(new URL("../../web/logo-small.svg", import.meta.url), svg([`<rect width="100" height="100" fill="${PAPER}"/>`,
  line(L(0), L(1), 9), line(R(0), R(1), 9), line(L(C), R(C), 7), apex(8)]));
console.log("wrote docs/design/logo.svg and web/logo-small.svg");
