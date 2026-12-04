# Jigyasu (जिज्ञासु)

*One who longs to know.* A personal journey of learning, driven by curiosity.

Live at **https://smalgireddy.github.io/jigyasu/**

Built with [Quarto](https://quarto.org/), published to GitHub Pages by GitHub Actions.

## One-time setup

0. Move the publishing workflow into place (run from this folder in PowerShell), then delete this step:
   ```powershell
   New-Item -ItemType Directory -Force .github\workflows | Out-Null
   Move-Item publish.yml .github\workflows\publish.yml
   ```
1. Create an empty public repo named `jigyasu` on GitHub (no README).
2. Push this folder to it:
   ```bash
   git init -b main
   git add .
   git commit -m "Start Jigyasu blog"
   git remote add origin https://github.com/smalgireddy/jigyasu.git
   git push -u origin main
   ```
3. On GitHub, open **Settings → Pages**, and under **Build and deployment → Source** choose **GitHub Actions**.
4. Open the **Actions** tab. After the "Publish blog" run turns green, the site is live.

## Writing a post

1. Install Quarto: https://quarto.org/docs/get-started/
2. Make a folder under `blogging/`, for example `blogging/<series>/<post-name>/`, with an `index.qmd` (or `index.ipynb`) inside. Copy the front matter from an existing post. A series is just a folder, like `blogging/kvcache/`.
3. Preview while you write:
   ```bash
   quarto preview
   ```
4. Render, then commit and push (include `_freeze/` if it exists):
   ```bash
   quarto render
   git add . && git commit -m "New post: <title>" && git push
   ```

Posts with Python code cells run **on your machine** when you render. The results are saved in `_freeze/`,
so GitHub can publish the site without Python or a GPU. That's why `_freeze/` must be committed.
Posts without code cells (like the first KV cache post) do not need it.

To keep a post unpublished while you work on it, add `draft: true` to its front matter.

## The figures in the first KV cache post

To remake the pictures of this post, run `tools/make_kvcache_part1_figures.py`. It uses the font in `tools/fonts/`
and computes every number in the pictures.

```bash
pip install numpy matplotlib
python tools/make_kvcache_part1_figures.py
```

## Layout

```
_quarto.yml                 site settings (title, navbar, theme)
index.qmd                   home page (list of posts)
about.qmd                   about page
blogging/_metadata.yml      defaults for every post (author, table of contents, freeze)
blogging/welcome/           the first post
blogging/kvcache/           the KV cache series
  part-1-why-kv-cache/      first KV cache post (index.qmd and images/)
tools/                      scripts and fonts that make the figures
_freeze/                    saved code results (commit this if it exists)
.github/workflows/          automatic publishing
```

## How I write

- Start from the smallest example that works, with numbers small enough to check by hand.
- Build up one step at a time. Say what each step is for before doing it.
- Show the code or the arithmetic, and let the reader run it and change it.
- Plain words, "let's" and "I". Say clearly what I am not sure about.
- Give credit where I learned something, and only there.

## Page views (GoatCounter)

GoatCounter is a small stats service for websites. It sets no cookies, so the blog needs no cookie banner. The stats page is <https://jigyasu.goatcounter.com>.

The snippet is in `analytics/goatcounter.html` and `_quarto.yml` adds it to every page. To check it works, push, open the blog once, and look at the stats page. An ad blocker in your own browser can hide your visits.

You see views per page, where visitors come from, countries, browsers and screen sizes. You do not see who they are.
