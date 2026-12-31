# Lecture template: notes page and slide deck

Lecture 1.1, `1_stats/Probabilities_Counting.md` with its deck `slides/1_stats/Probabilities_Counting.qmd`, is the
reference lecture. It follows the conventions of the Chem 3240 (quantum) notes. Copy its structure when a lecture is
rewritten, and update this file when a convention changes.

## Shared pieces

| piece | file | what it does |
| :-- | :-- | :-- |
| plot style | `scripts/course_style.py` | palette and matplotlib defaults; `python scripts/sync_style.py` pastes it into every page cell marked `# synced: style` |
| deck stills | `scripts/make_slide_figures.py <page>` | runs the page's cells and saves each figure whose cell starts with `# fig: NAME` to `figs/NAME.png` at 200 dpi |
| animations | `scripts/make_animations.py` | one `@register` function per GIF, saved into the module's `figs/`; used by page and deck alike |
| widgets | `widgets/*.mjs` | plain-JS anywidgets: `{anywidget}` on pages, a `<script type="module">` loader in decks |
| site theme | `custom.css` | Iowa State fonts and colors; admonition palette (important = cardinal, solution = violet) |
| deck theme | `slides/theme.scss` | `.keyeq`, `.worked`, `.soln` cards; same file as Chem 3240 |

Palette, everywhere (figures, widgets, decks): TEAL `#107895` main data and simulation, CARDINAL `#C8102E` theory or
the prediction being tested, ORANGE `#e07b00` a second quantity or contrasting case, PURPLE `#6a3d9a` a third, GRAY
`#6c757d` references drawn underneath: lines only. Text in a figure or a widget picture is never gray; it is black or
the color of the curve it labels.

## The notes page

Order of a page:

1. Frontmatter with the python3 kernelspec, `# Title`, the slide link.
2. A `remove-cell` code cell starting `# synced: style` (filled in by `sync_style.py`).
3. `:::{note} **What you need to know**`: five or six bullets, each a full sentence with the key term in bold. This
   is the lecture in one screen.
4. A motivating section that poses the questions the lecture answers (a figure or animation plus bold-led bullets).
5. Sections as `###`, subsections as `####`. Each section: short prose, then at most one `:::{important}` box.
6. `### Summary`: a `list-table` (widths 22 38 40) with columns idea, key equation, what it says; one row per
   `important` box, copying its equation. Then one sentence that hands over to the next lecture.
7. `### Problems`: 8 of them, `#### Problem N: Title`, opened by one line saying which are solved. Problems 1 to 5
   carry worked solutions (dropdown `solution` cards); problems 6 to 8 are open, for class and homework, with the
   last one a project when there is one. Mix derivations, numbers and chemistry or biology applications.

Boxes, one meaning each:

- `:::{important} **Title**`: a key equation, the equation first, then bullets naming every symbol. These and only
  these become `.keyeq` cards in the deck and rows of the Summary.
- `:::{note} **Example: what it shows**`: a worked example with an inline `**Solution.**` paragraph.
- `:::{tip} **Going further: ...**` with `:class: dropdown`: derivations and side topics off the main line. Not in
  the deck.
- A directive inside another (a figure in a dropdown) needs more colons on the outer one: `::::{tip}` ... `::::`
  around `:::{figure}` ... `:::`. With equal fences the inner `:::` closes the outer box and the text that follows is
  shown as raw markdown.
- `:::{admonition} **Solution**` with `:class: dropdown solution`: the answer to a solved problem (violet card).
- `:::{seealso}`: pointers to other lectures and to notebooks.

Figures:

- Plotting code lives in `:tags: [hide-input]` cells that use the palette constants; short calculations that
  teach (a count, a numpy line) may stay as separate hidden cells that print their result.
- No in-figure titles. Below the cell, a caption paragraph starting `Fig.` that says what is drawn and what the
  colors mean, then two or three bullets that **read** the figure, each led by a bold claim.
- Label curves directly where the label has free space. When it would sit on another curve, use a frameless
  legend above the axes instead (`loc="lower center", bbox_to_anchor=(0.5, 1.0)`).
- Axis labels are short: the quantity and its unit. Conditions such as the pressure or the amount go in a small
  gray note inside the axes or in the caption. Panels side by side instead of crowded single axes.
- A sign convention, a setup or a sequence of steps gets a simple schematic drawn with matplotlib patches, in
  the palette, rather than a sentence.
- Prefer a widget to a slider in Python, and a GIF from `make_animations.py` to an animation built at page load.

Widgets: every lecture should have one or two, embedded where the idea they show is introduced, introduced by one
sentence on what to try and followed by bold-led bullets on what to notice. Follow the shape of
`widgets/gas_halves.mjs` (anywidget `render({ model, el })`, CSS variables with a dark variant, pause when off
screen, model keys documented in the header). Keep the words in a widget few and in one place: one row of short
buttons, a picture with no sentences in it, and a single caption of one sentence that sits next to the numbers and
changes with the last button pressed (`widgets/piston.mjs`). No task box, no readout line, no note; what to try
and what to notice belong to the page around the widget, and the caption's opening sentence says what to do first.

Writing: plain sentences, no em dashes, define a term in bold where it first appears, link back to earlier
lectures instead of repeating them.

## Course rhythm: quizzes and homework

- Class meets Monday and Wednesday, 1:40 to 3:00 pm. Homework is due every Monday.
- **Homework** due Monday covers the material of the week before, drawn from the open problems (6 to 8) of
  those lectures. Problems 1 to 5 stay
  as worked examples and are never assigned.
- **Top Hat quiz** for every lecture: 8 multiple-choice questions written alongside the page and deck, kept out of
  this public repo in `~/Dropbox/Teaching/Chem5630_StatMech/Quiz/` (`mN-quiz-<slug>.txt`, built to a QTI zip with
  `make_qti.py`; format and rules in that folder's README). A lecture is finished when its page, deck and quiz
  exist. Quiz questions must not repeat the page's solved problems or the homework.

## The slide deck

A deck is a distillation of the page, in the page's order, not the page pasted onto slides.

- Frontmatter as in the reference deck: `theme: [default, ../theme.scss]`, `incremental: false`,
  `html-math-method: katex`, `footer: "Chem 5630 · Statistical Mechanics"`, `resources: ../../<module>/figs`.
- One idea per slide: a title, a figure or one equation, at most four short bullets. Nothing touches the footer; if
  a slide overflows, split it or cut. The main line of a lecture takes 12 to 18 such slides. That is not a cap on
  the deck: a meeting is about 90 minutes, and with derivations a deck may run to 30 slides or more.
- On top of the main line, `## Derivation: ... {.derive}` slides, one for every derivation in the page's
  `Going further` boxes, to do on the board. Boxes that are a remark or an application and not a derivation stay on
  the page. A derivation slide follows the slide that states the result. It has three or four
  numbered steps (`**1. What is done.**` and one display equation each) with `. . .` between them, so that each
  step is revealed after it is done on the board, and it ends with one or two bullets on what the result means.
  Two slides (`..., continued`) at most for one derivation. Prefer the derivations that tie a partition function to
  a generating function, a Legendre transform or a rate function.
- Equations go in a `.keyeq` card (only those from `important` boxes) or on their own display line, never inside a
  bullet.
- Worked examples: `## Example: ...`, a `.worked` card with a one-line question, then one outer
  `:::: {.fragment}` holding the `.soln` card and at most one bullet.
- One `## Live: ...` slide with the lecture's main widget.
- No quiz slides. Multiple-choice questions belong to the Top Hat quiz, and a deck has no `## Predict` slide and no
  A to D list. A question for the room to guess at is written as an `## Example`: the question in the `.worked`
  card, and the figure, table or equation that answers it inside the fragment, with the answer in the `.soln` card.
- End with `## Summary`: the same three-column table as the page, shorter wording.
- Every `##` and every `:::` fence needs a blank line before it. After editing, check
  `grep -c '<section' deck.html` equals the number of `##` plus 1.

Render and check:

```bash
python scripts/sync_style.py
python scripts/make_slide_figures.py 1_stats/Probabilities_Counting.md
quarto render slides/1_stats/Probabilities_Counting.qmd --to revealjs
```

Preview decks from a local server at the repo root (`python -m http.server`) so the widget imports resolve, and look
at every slide at 1280 x 720.

## Titles

A lecture has one title: the `# ` heading of its page. The deck's `title:`, the bullet in the module's `intro.md`,
`schedule.md` and the front page all use it, the last two in sentence case after the lecture number
(`[6.4 Reaction rates: transition state theory and Kramers](...)`). The weekly table on the front page must list the
same lectures and titles as `schedule.md`.

## Appendix pages

The math toolbox in `appendix_a/` (A1 to A6) uses a lighter form of the same template. Pages are reminders that a lecture
points to, so they carry no quiz, no widget and no open problems.

- **Page**: title `# A<n>. Name`, the line `[Slides for this page](...)`, the style cell, `What you need to know`, sections
  with one `important` box each and a worked example for the box, `Going further` dropdowns for derivations, a
  `### Where it is used` table (lecture, what the tool does there), `### Summary`, and four problems that all have solutions.
- **Deck**: `slides/appendix_a/a<n>_name.qmd`, subtitle `Chem 5630 · Appendix A<n>`, `resources: - ../../appendix_a/figs`.
  It opens on a figure, has no `Live` slide, and carries a derivation slide for every `Going further`
  derivation, as the lecture decks do.
- **Figures** are saved to `appendix_a/figs/` by `python scripts/make_slide_figures.py appendix_a/<page>.md`, and
  `python scripts/sync_style.py` covers `appendix_a/*.md`.
- **Width of equations**: a display equation in a `.keyeq` or `.soln` card has about 1200 px at 1280x720. One that is
  wider is cut off at the right with no warning, and the footer check does not see it. Compare `scrollWidth` with
  `clientWidth` of every `.katex-display` in the rendered deck, and split a wide equation into two display lines.
- **Links from lectures**: where a lecture first names a tool, add `([Appendix A1](../appendix_a/a1_gaussian.md))` after the name, once per tool per lecture, and list the lecture in that appendix page's "Where it is used" table.
- The main page lists Appendix A, B and C under a dashed rule and the heading `### Appendices`, each as a closed `{dropdown}` that holds its table, so the page stays short. The sidebar has them as one group. The dashed rule is the `---` before that heading in `index.md`, styled in `custom.css` by the heading's id, `hr:has(+ #appendices)` (MyST drops inline styles on `<hr>`): if the heading is renamed, change the selector.

## Appendix B

Optional lectures that continue a core module are in `appendix_b/` (overview page `advanced_topics.md`), with decks in
`slides/appendix_b/` and figures in `appendix_b/figs/`: B1 Quantum statistics (after Module 3), B2 The renormalization
group and B3 Chains and biomolecular condensates (after Module 4). They follow the full lecture template: widgets, and
eight problems of which five are solved. The page title is `# B<n>. Name`, the deck subtitle is `Chem 5630 · Appendix B<n>`, and other pages cite them as
`[Appendix B<n>](../appendix_b/0<n>_name.md)`. A module has no optional lecture of its own: a new one goes here, and
the module's `intro.md` names it in a sentence after the list of lectures. (These were C1 to C5 for a short time in December 2026.)

B4 Quantum statistical mechanics and B5 Path integrals were written as toolbox pages (A7 and A8 until 2026-12-31) and
keep the lighter form of "Appendix pages" above: no quiz, no widget, four solved problems.

The lectures on inference and machine learning (once B1 to B9) and Lecture 5.7 on enhanced sampling moved to the course
[Theoretical Biophysics](https://dpotoyan.github.io/TheoBiophys/) on 2026-12-31. `advanced_topics.md` lists them. Other pages name them
by topic, as in "the lecture on enhanced sampling in the Theoretical Biophysics course", and never by number, because the
numbers of that course change. They are plain text, without links, until Davit decides otherwise. The file `appendix_b/data/pf00014.npz` stays
here, because a lecture of the other course downloads it.

## Appendix C

`appendix_c/` holds exploratory widgets: toy models with all their knobs open, one per page, with no deck, no quiz and no
problems. The overview `exploratory_widgets.md` also lists every widget inside the lectures: add a row when a lecture gets one.

- **Page**: `# C<n>. Name`, two or three sentences on the model, the widget, `### Knobs` (a table), `### Experiments`
  (four to six, each with what to do and a `What to look for` dropdown), `### Under the hood` (the model and the algorithm,
  enough to reproduce it), and a `seealso` with the lectures it belongs to. No code cells. Run an experiment before writing down its result.
- **Widget**: `widgets/lab_<method>_<model>.mjs`. Unlike the widgets of the lectures, which show one idea with few controls, a lab
  has a row of presets, sliders, one picture, two plots with the exact result drawn where there is one, and one caption.
- **Shared frame**: knobs, plots and the loop are written once in `scripts/lab_kit.js`. After changing it run
  `python scripts/sync_lab_kit.py`, which pastes it into every `widgets/lab_*.mjs`, because MyST publishes each widget as a single file.
- **Checks**: the simulation classes are exported and have no DOM. `node scripts/test_lab_widgets.mjs` compares them with
  exact enumeration, exact integrals and known equations of state. A new lab gets a test there.
