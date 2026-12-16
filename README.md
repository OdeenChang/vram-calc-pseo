# VRAMCalc.dev — Programmatic SEO AI VRAM & Cloud GPU Cost Calculator

Zero-touch static pSEO micro-tool site built for Cloudflare Pages (`$0/mo` hosting), Google AdSense, and Cloud GPU affiliate links (Runpod / Vast.ai).

## Quick Build

```bash
SITE_URL="https://yourdomain.com" \
GITHUB_REPO="youruser/vram-calc-pseo" \
AFFILIATE_URL="https://runpod.io?ref=YOUR_ID" \
python3 build.py
```

Outputs a complete static site in `dist/` (homepage + model pages + GPU pages + curated model×GPU landing pages + `sitemap.xml` + `robots.txt` + `privacy.html`).

## Zero-Cost Deployment (Cloudflare Pages)

1. Push this directory to a GitHub repo.
2. In Cloudflare Pages, connect the repo:
   - Build command: `python3 build.py`
   - Build output directory: `dist`
   - Environment variables: `SITE_URL`, `GITHUB_REPO`, `AFFILIATE_URL`
3. Submit `https://yourdomain.com/sitemap.xml` in Google Search Console.
4. Once indexed (~2–4 weeks), apply for Google AdSense and paste the script tag into `build.py`.

## Adding New Models / GPUs

Edit `data/models.json` or `data/gpus.json` and re-run `python3 build.py`.
