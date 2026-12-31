# The drawing-sheet design

A design system you can carry to any project. It comes from the portfolio at
<https://harshil-0011.github.io/My-Portfolio/> and was first applied to an app in ANVITHA (`web/style.css`).

The idea: every screen is an **engineering drawing sheet** on light paper. Ink lines, square corners,
printed labels and one red pencil. Nothing is soft, glossy or rounded.

## Rules

1. **Paper first.** Light is the default. Dark mode swaps ink and paper; it is not a different design.
2. **Two colours and one red.** Ink on paper. Red marks only what you should look at: focus, hover on the
   main action, citations, warnings, the logo's point. Never decoration.
3. **Square.** `border-radius: 0` everywhere. The only circles are graph nodes and the logo's point.
4. **Lines carry the structure.** Ink borders (1.5px), dotted rules, dashed tags. No soft shadows.
5. **A shadow is an offset block of ink**, with no blur: `box-shadow: 8px 8px 0 var(--shade)`.
6. **No stamps, seals or "approved" decorations.**
7. **Plain words.** Labels say what the thing does.

## Tokens

```css
:root {
  --paper:    #f6f4ee;  /* page */
  --hi:       #fcfbf7;  /* raised panels and inputs */
  --lo:       #ece8dc;  /* hover, wells */
  --ink:      #16130e;  /* text, borders, filled buttons */
  --soft:     #453f33;  /* secondary text */
  --graphite: #6b665b;  /* labels and captions */
  --stamp:    #b3291e;  /* the one red */
  --rule:     #16130e59; /* hairlines */
  --faint:    #16130e24;
  --grid:     #7c766a14; /* paper ruling */
  --shade:    #16130e2e; /* offset shadow */
  --ok:       #2f6b3a;
}
:root[data-theme="dark"] {
  --paper: #16130e; --hi: #1e1a14; --lo: #2a251d; --ink: #f6f4ee; --soft: #d8d3c5; --graphite: #a39c8e;
  --stamp: #e8564a; --rule: #f6f4ee4d; --faint: #f6f4ee1f; --grid: #a39c8e10; --shade: #0000008c; --ok: #8fd09a;
}
```

`--graphite` is a little darker than the portfolio's `#7c766a` so small labels stay readable on paper.

## Type

Bundle the fonts with the project (all SIL Open Font License; see `web/fonts/`). Do not load them from a
font service: the app must work offline.

| Role | Font | Treatment |
|---|---|---|
| Page title | Barlow 800 | 2.6rem, uppercase, line-height 1.05 |
| Section block | Barlow Semi Condensed 700 | 1.2–2rem, uppercase, `letter-spacing: .02em` |
| Body | Barlow 400 | 16px, line-height 1.5–1.7 |
| Button | Overpass Mono 600 | .68rem, uppercase, `letter-spacing: .16em` |
| Field label | Overpass Mono 600 | .6rem, uppercase, `letter-spacing: .24em`, graphite |
| Data, inputs, tags | Overpass Mono 400 | .64–1rem |

## The sheet

```css
body { padding: 12px; background: var(--paper) linear-gradient(var(--grid) 1px, transparent 1px) 0 0 / 100% 4px; }
.sheet { height: calc(100vh - 24px); border: 1.5px solid var(--ink); outline: .5px solid var(--rule); outline-offset: 4px; }
.sheet > header { border-bottom: 1px solid var(--ink); }  /* brand, then bordered navigation buttons */
```

Regions inside the sheet are divided by 1px ink lines, not by gaps or background colours.

## Components

| Component | Recipe |
|---|---|
| Button | 1px ink border, no fill. Hover `--lo`. Active or current page: ink fill, paper text. |
| Main button | Ink fill, paper text. Hover: red fill. |
| Text field | No box. `--hi` fill and a 1.5px bottom rule that turns red on focus. |
| Primary input (question box) | **One line tall.** 2.5px ink border, `8px 8px 0` shade, border turns red on focus. Action button joined on the right with a 2.5px divider. |
| Card | 1.5px ink border on `--hi`. |
| Block head (`§ 1`) | Ink fill, paper text, condensed uppercase, optional 11px red square. |
| Title block | 1.5px ink box split into cells by rules: label above or beside value, all mono. |
| Metric / status tag | 1px **dashed red** border, red uppercase mono. |
| Chip | 1px ink border, uppercase mono; hover inverts. |
| Table | 2px ink rule above and below, hairlines between rows, mono uppercase headings. |
| Leader | `label ........ value`, dots as `border-bottom: 1px dotted`. |
| Bullet | Red list marker. |

## Behaviour

- **Enter sends, Shift+Enter starts a new line.** The box grows from one line to at most 200px, then scrolls.
  Do not send while an input method is composing (`event.isComposing`).
- Motion is short and settles: `.34s cubic-bezier(.16, 1, .3, 1)` for things appearing, `.14s` for hover.
  Turn all of it off under `prefers-reduced-motion`.
- Keyboard focus is always visible: 2px red outline.
- Below 760px the header wraps, side panels hide and the sheet keeps its frame.

## Logo

Every logo in this style is **the first letter of the name, constructed from equations**, so that it looks
drawn with instruments rather than typed. The worked example is ANVITHA's **A**
(`docs/design/logo.mjs`, output `docs/design/logo.svg`).

### Method

1. Work on a 100 × 100 grid. Keep the letter inside 14…86 on both axes.
2. Write each stroke of the letter as an equation over `t ∈ [0, 1]`:
   line `P(t) = A + (B − A)·t`, arc `P(t) = C + r·(cos θ(t), sin θ(t))`, and if a curve is needed, a
   parabola, catenary or superellipse. Nothing freehand.
3. Draw the strokes in ink, heavy (3 units).
4. Add **one light construction** that follows from the same equations: stitched chords whose envelope is a
   curve, a sampled family of circles, or a hatch at a fixed angle. 0.55 units, half opacity.
5. Carry the main strokes past their ends as dotted construction lines.
6. Put **one red point** where the construction meets (an apex, a centre, an intersection).
7. Frame it with a thin ink square on paper.
8. Make a second, small version (16–64px): heavy strokes and the red point only.

### The A

```
left leg    L(t) = (50 − 32t, 14 + 72t)
right leg   R(t) = (50 + 32t, 14 + 72t)
crossbar    L(c) → R(c),                    c = 0.64
chords      L(c·i/9) → R(c·(9 − i)/9),      i = 1 … 8     (their envelope is a parabola)
point       (50, 14), radius 3.6, red
```

### Other letters, as starting points

| Letter | Strokes | Light construction | Red point |
|---|---|---|---|
| B, D, P, R | stem line + semicircle arcs | circles that generate the bowls | arc centre |
| C, G, O, Q | one circle or superellipse | radial ticks at equal angles | centre |
| E, F, H, L, T | orthogonal lines | a golden-ratio grid | main joint |
| M, N, V, W, X, Y, Z, K | straight segments | stitched chords between two legs | crossing or vertex |
| J, U | line + half circle | tangent lines around the curve | arc centre |
| S | two opposed arcs | the two full circles, dotted | where the arcs meet |
| I | one line | level lines at equal spacing | top |

To make a new logo: copy `logo.mjs`, replace the stroke equations, and run `node logo.mjs`.
For a Windows app icon: `npx @tauri-apps/cli icon logo.svg -o app/icons`.
