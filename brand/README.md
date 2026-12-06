# Brand

The README banner and the social cards, in the Labs style: near-black olive background, one lime tint for all
type, numbers in white, one white pill per card, film grain, and liquid "lava" only at the edges.

| file | size | lava | committed |
|---|---|---|---|
| `banner.png` | 1280×640 (also GitHub's social preview size) | marble, pooled at the right edge | yes, top of README.md |
| `card-speed.png` | 900×260 | drops (warm) | yes |
| `card-size.png` | 900×260 | glow | yes |
| `card-match.png` | 900×260 | peek | yes |
| `out/portrait.png` | 1080×1350 social post | ribbon | no, rebuilt by `render.sh` |
| `out/social-preview.jpg` | 1280×640 JPEG under 1 MB, for Settings > Social preview | marble | no, rebuilt by `render.sh` |

PNGs are rendered at 2x. Every number on a card and where it comes from is in [`NUMBERS.md`](NUMBERS.md).

- `cards.html`: all cards on one page; `cards.html?card=<id>` shows one (`banner`, `speed`, `size`, `match`, `portrait`).
- `render.sh`: `sh brand/render.sh` renders every card with headless Google Chrome (set `CHROME` to use another path).
- `labs.css` and `lava.js`: the Labs style tokens and lava renderer, vendored unchanged except for comments.
  `LAVA.mount(el, pattern, { seed, avoid, focus, tone })`; `avoid` keeps lava out from behind text.
