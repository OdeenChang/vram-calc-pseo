#!/usr/bin/env python3
"""
Programmatic SEO Static Site Generator for AI VRAM & Cloud GPU Cost Calculator.
Generates:
  - /index.html
  - /models/<slug>/index.html  (model-specific landing pages)
  - /gpus/<slug>/index.html    (GPU compatibility directory pages)
  - /compare/<model>-on-<gpu>/index.html (curated high-intent long-tail pages)
  - /privacy.html, /sitemap.xml, /robots.txt
"""

import json
import math
import os
import shutil
from datetime import date
from html import escape

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
ASSETS_DIR = os.path.join(ROOT, "assets")
DIST_DIR = os.path.join(ROOT, "dist")

SITE_NAME = "VRAMCalc.dev"
SITE_URL = os.environ.get("SITE_URL", "https://vramcalc.example.com").rstrip("/")
BASE_PATH = os.environ.get("BASE_PATH", "").rstrip("/")
GITHUB_REPO = os.environ.get("GITHUB_REPO", "OdeenChang/vram-calc-pseo")
AFFILIATE_URL = os.environ.get("AFFILIATE_URL", "https://runpod.io")
ADSENSE_CLIENT = os.environ.get("ADSENSE_CLIENT", "").strip()
TODAY = date.today().isoformat()

QUANTS = [
    ("fp16", "FP16 / BF16", 2.0),
    ("fp8", "FP8 / INT8", 1.0),
    ("q6_k", "Q6_K", 0.82),
    ("q5_k_m", "Q5_K_M", 0.71),
    ("q4_k_m", "Q4_K_M (4-bit)", 0.56),
    ("q3_k_m", "Q3_K_M", 0.49),
    ("q2_k", "Q2_K", 0.34),
]


def calc_vram_gb(model, bytes_per_param, ctx=8192, batch=1, kv_bytes=2.0):
    weights = (model["params_b"] * 1e9 * bytes_per_param) / (1024 ** 3)
    kv = (2 * model["layers"] * model["kv_heads"] * model["head_dim"] * ctx * batch * kv_bytes) / (1024 ** 3)
    overhead = max(0.6, weights * 0.06 + 0.35 * batch)
    return weights, kv, overhead, weights + kv + overhead


def est_tok_s(gpu, model, bytes_per_param, cards=1):
    active_gb = (model["active_params_b"] * 1e9 * bytes_per_param) / (1024 ** 3)
    eff_bw = gpu["bandwidth_gbs"] * cards * 0.70
    return min(eff_bw / max(active_gb, 0.2), 450.0)


def write_page(rel_path, content):
    full = os.path.join(DIST_DIR, rel_path.lstrip("/"))
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)


def calculator_widget(default_model_slug, default_quant="q4_k_m", default_ctx=8192):
    ctx_options = [4096, 8192, 16384, 32768, 65536, 131072]
    ctx_html = "\n".join(
        f'<option value="{c}"{" selected" if c == default_ctx else ""}>{c:,} tokens</option>'
        for c in ctx_options
    )
    quant_html = "\n".join(
        f'<option value="{k}"{" selected" if k == default_quant else ""}>{label}</option>'
        for k, label, _ in QUANTS
    )
    return f"""
<section class="card" id="vram-calc-app">
  <div class="calc-grid">
    <label class="field">Model
      <select id="sel-model"></select>
    </label>
    <label class="field">Weight Quantization
      <select id="sel-quant">{quant_html}</select>
    </label>
    <label class="field">Context Length
      <select id="sel-ctx">{ctx_html}</select>
    </label>
    <label class="field">Batch Size (Concurrency)
      <select id="sel-batch">
        <option value="1" selected>1 (Single User)</option>
        <option value="4">4 Concurrent</option>
        <option value="8">8 Concurrent</option>
        <option value="16">16 Concurrent</option>
        <option value="32">32 Concurrent</option>
      </select>
    </label>
    <label class="field">KV Cache Precision
      <select id="sel-kv">
        <option value="fp16" selected>FP16 (Default)</option>
        <option value="fp8">FP8 / Q8_0</option>
        <option value="q4">Q4_0</option>
      </select>
    </label>
  </div>

  <div class="metrics">
    <div class="metric">
      <div class="k">Total VRAM Needed</div>
      <div class="v" id="out-total">--</div>
      <div class="sub">Weights + KV Cache + CUDA</div>
    </div>
    <div class="metric">
      <div class="k">Model Weights</div>
      <div class="v" id="out-weights">--</div>
      <div class="sub">Loaded into VRAM</div>
    </div>
    <div class="metric">
      <div class="k">KV Cache</div>
      <div class="v" id="out-kv">--</div>
      <div class="sub">Scales with context &amp; batch</div>
    </div>
    <div class="metric">
      <div class="k">Runtime Overhead</div>
      <div class="v" id="out-overhead">--</div>
      <div class="sub">Activations &amp; buffers</div>
    </div>
  </div>

  <div class="bar-wrap">
    <div class="bar">
      <div class="seg-w" id="bar-w" style="width:75%"></div>
      <div class="seg-kv" id="bar-kv" style="width:15%"></div>
      <div class="seg-oh" id="bar-oh" style="width:10%"></div>
    </div>
    <div class="legend">
      <span><i style="background:var(--accent)"></i>Weights</span>
      <span><i style="background:var(--accent-2)"></i>KV Cache</span>
      <span><i style="background:#a855f7"></i>CUDA Overhead</span>
    </div>
  </div>

  <div class="actions">
    <button class="btn primary" id="btn-share" type="button">Copy Share Link</button>
    <button class="btn" id="btn-feedback" type="button">Request Model / Report Bug</button>
  </div>
</section>

<section class="card">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;margin-bottom:12px">
    <h2 style="margin:0">GPU Compatibility &amp; Buy-vs-Cloud Break-Even</h2>
    <label style="display:flex;align-items:center;gap:8px;font-size:0.85rem;color:var(--muted)">
      Daily usage (hrs/day):
      <input id="inp-hours" type="number" min="0.5" max="24" step="0.5" value="2" style="width:74px;padding:5px 8px">
    </label>
  </div>
  <div class="table-scroll">
    <table>
      <thead>
        <tr>
          <th>GPU</th>
          <th>VRAM</th>
          <th>Fit Status</th>
          <th>Est. Speed (Batch=1)</th>
          <th>Cloud Cost</th>
          <th>Break-Even / Mo</th>
          <th>Action</th>
        </tr>
      </thead>
      <tbody id="gpu-fit-body"></tbody>
    </table>
  </div>
</section>
"""


def render_layout(title, description, canonical_path, body_html, models, gpus, default_model_slug, default_gpu_slug=None, jsonld=None):
    data_blob = json.dumps(
        {
            "models": models,
            "gpus": gpus,
            "defaultModelSlug": default_model_slug,
            "defaultGpuSlug": default_gpu_slug,
            "githubRepo": GITHUB_REPO,
            "affiliateUrl": AFFILIATE_URL,
            "basePath": BASE_PATH,
        },
        ensure_ascii=False,
    )
    jsonld_tag = f'<script type="application/ld+json">{json.dumps(jsonld, ensure_ascii=False)}</script>' if jsonld else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{escape(title)}</title>
  <meta name="description" content="{escape(description)}">
  <link rel="canonical" href="{SITE_URL}{canonical_path}">
  <meta property="og:title" content="{escape(title)}">
  <meta property="og:description" content="{escape(description)}">
  <meta property="og:type" content="website">
  <link rel="icon" type="image/svg+xml" href="{BASE_PATH}/assets/favicon.svg">
  <link rel="stylesheet" href="{BASE_PATH}/assets/styles.css">
  {(f'<script async src="https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js?client={escape(ADSENSE_CLIENT)}" crossorigin="anonymous"></script>' if ADSENSE_CLIENT else '')}
  {jsonld_tag}
</head>
<body>
  <header>
    <div class="container nav">
      <a class="brand" href="{BASE_PATH}/"><span class="dot"></span>{SITE_NAME}</a>
      <nav class="nav-links">
        <a href="{BASE_PATH}/">Calculator</a>
        <a href="{BASE_PATH}/#models">Models</a>
        <a href="{BASE_PATH}/#gpus">GPUs</a>
        <a href="{BASE_PATH}/privacy.html">Privacy</a>
      </nav>
    </div>
  </header>

  <main class="container">
    {body_html}
  </main>

  <footer>
    <div class="container footer-row">
      <div>&copy; {date.today().year} {SITE_NAME} &mdash; Exact LLM VRAM, KV Cache &amp; Cloud GPU Estimator.</div>
      <div><a href="{BASE_PATH}/privacy.html">Privacy Policy</a> &middot; <a href="{BASE_PATH}/sitemap.xml">Sitemap</a></div>
    </div>
  </footer>

  <dialog id="feedback-dialog">
    <h3 style="margin-top:0">Request a Model / Report Bug</h3>
    <p style="color:var(--muted);font-size:0.86rem;margin-top:0">Opens a pre-filled GitHub Issue handled by our automated pipeline.</p>
    <form id="feedback-form" style="display:flex;flex-direction:column;gap:10px">
      <input type="text" id="fb-title" placeholder="e.g. Add Llama 4 Maverick or RTX 5080" required>
      <textarea id="fb-body" rows="4" placeholder="HuggingFace repo link or bug details..."></textarea>
      <div style="display:flex;gap:8px;justify-content:flex-end">
        <button type="button" class="btn" id="feedback-close">Cancel</button>
        <button type="submit" class="btn primary">Submit Issue</button>
      </div>
    </form>
  </dialog>

  <script>window.VRAM_DATA = {data_blob};</script>
  <script src="{BASE_PATH}/assets/app.js"></script>
</body>
</html>
"""


def main():
    with open(os.path.join(DATA_DIR, "models.json"), "r", encoding="utf-8") as f:
        models = json.load(f)
    with open(os.path.join(DATA_DIR, "gpus.json"), "r", encoding="utf-8") as f:
        gpus = json.load(f)

    if os.path.exists(DIST_DIR):
        shutil.rmtree(DIST_DIR)
    os.makedirs(os.path.join(DIST_DIR, "assets"), exist_ok=True)
    shutil.copy2(os.path.join(ASSETS_DIR, "styles.css"), os.path.join(DIST_DIR, "assets", "styles.css"))
    shutil.copy2(os.path.join(ASSETS_DIR, "app.js"), os.path.join(DIST_DIR, "assets", "app.js"))
    shutil.copy2(os.path.join(ASSETS_DIR, "favicon.svg"), os.path.join(DIST_DIR, "assets", "favicon.svg"))

    # Copy any root static files (e.g. Google Search Console verification, ads.txt)
    static_dir = os.path.join(ROOT, "static")
    if os.path.isdir(static_dir):
        for fname in os.listdir(static_dir):
            src = os.path.join(static_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(DIST_DIR, fname))

    urls = []

    # 1. Homepage
    model_tiles = "\n".join(
        f'<a class="tile" href="{BASE_PATH}/models/{m["slug"]}/"><strong>{escape(m["name"])}</strong><small>{m["params_b"]}B params &middot; Q4 ~{calc_vram_gb(m, 0.56)[3]:.1f} GB</small></a>'
        for m in models
    )
    gpu_tiles = "\n".join(
        f'<a class="tile" href="{BASE_PATH}/gpus/{g["slug"]}/"><strong>{escape(g["name"])}</strong><small>{g["vram_gb"]} GB VRAM &middot; {g["bandwidth_gbs"]} GB/s</small></a>'
        for g in gpus
    )
    home_body = f"""
<section class="hero">
  <h1>LLM VRAM &amp; Cloud GPU Cost Calculator</h1>
  <p>Calculate exact GPU memory (weights + KV cache + CUDA overhead), MoE-aware token generation speed, and cloud hourly costs for {len(models)} open-weight models across {len(gpus)} GPUs.</p>
</section>
{calculator_widget(models[0]["slug"])}
<section class="card">
  <input id="dir-search" type="text" placeholder="Filter models or GPUs (e.g. Qwen3, DeepSeek, RTX 5060, H100)...">
</section>
<section class="card" id="models">
  <h2 style="margin-top:0">Browse by Model ({len(models)})</h2>
  <div class="grid-links">{model_tiles}</div>
</section>
<section class="card" id="gpus">
  <h2 style="margin-top:0">Browse by GPU ({len(gpus)})</h2>
  <div class="grid-links">{gpu_tiles}</div>
</section>
"""
    home_jsonld = {
        "@context": "https://schema.org",
        "@type": "WebApplication",
        "name": f"{SITE_NAME} - LLM VRAM & GPU Cost Calculator",
        "url": f"{SITE_URL}/",
        "applicationCategory": "DeveloperApplication",
        "operatingSystem": "Any",
    }
    write_page(
        "index.html",
        render_layout(
            f"LLM VRAM Calculator & Cloud GPU Cost Estimator | {SITE_NAME}",
            "Calculate exact VRAM requirements, KV cache memory, token speed, and cloud GPU hourly costs for Qwen3, Llama 4, DeepSeek-R1, Gemma 3, and more.",
            "/",
            home_body,
            models,
            gpus,
            models[0]["slug"],
            jsonld=home_jsonld,
        ),
    )
    urls.append("/")

    # 2. Per-model SEO pages
    for m in models:
        rows = []
        for qk, qlabel, bpp in QUANTS:
            w, kv, oh, tot = calc_vram_gb(m, bpp, ctx=m["default_context"])
            cheapest = next((g["name"] for g in gpus if g["vram_gb"] >= tot), f"{math.ceil(tot / 80)}x A100/H100 80GB")
            rows.append(
                f"<tr><td><strong>{qlabel}</strong></td><td>{w:.2f} GB</td><td>{kv:.2f} GB</td><td><strong>{tot:.2f} GB</strong></td><td>{escape(cheapest)}</td></tr>"
            )
        q4_tot = calc_vram_gb(m, 0.56, ctx=m["default_context"])[3]
        fp16_tot = calc_vram_gb(m, 2.0, ctx=m["default_context"])[3]

        body = f"""
<section class="hero">
  <h1>{escape(m["name"])} VRAM Requirements &amp; Best GPUs</h1>
  <p>{escape(m["summary"])} Needs approximately <strong>{q4_tot:.1f} GB VRAM at Q4_K_M</strong> (4-bit) or <strong>{fp16_tot:.1f} GB at FP16</strong> with an {m["default_context"]:,}-token context.</p>
</section>
{calculator_widget(m["slug"], default_ctx=m["default_context"])}
<section class="card">
  <h2 style="margin-top:0">{escape(m["name"])} Quantization Breakdown ({m["default_context"]:,} Context)</h2>
  <div class="table-scroll">
    <table>
      <thead><tr><th>Quantization</th><th>Weights</th><th>KV Cache (FP16)</th><th>Total VRAM</th><th>Minimum Single GPU</th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </div>
  <p style="color:var(--muted);font-size:0.86rem;margin-bottom:0">Architecture: {m["params_b"]}B total parameters ({m["active_params_b"]}B active{' — MoE' if m['moe'] else ''}), {m["layers"]} layers, {m["kv_heads"]} KV heads, head dim {m["head_dim"]}. Repo: <code>{escape(m["hf_repo"])}</code>.</p>
</section>
"""
        faq_jsonld = {
            "@context": "https://schema.org",
            "@type": "FAQPage",
            "mainEntity": [
                {
                    "@type": "Question",
                    "name": f"How much VRAM does {m['name']} need?",
                    "acceptedAnswer": {
                        "@type": "Answer",
                        "text": f"{m['name']} needs approximately {q4_tot:.1f} GB VRAM in 4-bit (Q4_K_M) and {fp16_tot:.1f} GB in FP16 at {m['default_context']} context length, including KV cache and CUDA overhead.",
                    },
                }
            ],
        }
        path = f"/models/{m['slug']}/"
        write_page(
            f"models/{m['slug']}/index.html",
            render_layout(
                f"{m['name']} VRAM Requirements & GPU Calculator ({q4_tot:.0f}GB Q4) | {SITE_NAME}",
                f"Exact VRAM calculator for {m['name']} ({m['params_b']}B). Compare Q4, Q6, FP8, and FP16 memory, KV cache size, and compatible GPUs.",
                path,
                body,
                models,
                gpus,
                m["slug"],
                jsonld=faq_jsonld,
            ),
        )
        urls.append(path)

    # 3. Per-GPU SEO pages
    for g in gpus:
        fit_rows = []
        for m in models:
            q4_tot = calc_vram_gb(m, 0.56, ctx=8192)[3]
            fp8_tot = calc_vram_gb(m, 1.0, ctx=8192)[3]
            if q4_tot <= g["vram_gb"]:
                best_q = "FP8 / INT8" if fp8_tot <= g["vram_gb"] else "Q4_K_M (4-bit)"
                used = fp8_tot if fp8_tot <= g["vram_gb"] else q4_tot
                bpp = 1.0 if fp8_tot <= g["vram_gb"] else 0.56
                tps = est_tok_s(g, m, bpp, 1)
                fit_rows.append(
                    f'<tr><td><a href="{BASE_PATH}/models/{m["slug"]}/"><strong>{escape(m["name"])}</strong></a></td><td>{best_q}</td><td>{used:.1f} GB / {g["vram_gb"]} GB</td><td>~{tps:.0f} tok/s</td></tr>'
                )
        first_fit = next((m["slug"] for m in models if calc_vram_gb(m, 0.56, 8192)[3] <= g["vram_gb"]), models[0]["slug"])
        body = f"""
<section class="hero">
  <h1>Best Local LLMs for {escape(g["name"])}</h1>
  <p>{escape(g["notes"])} Usable VRAM: <strong>{g["vram_gb"]} GB</strong> &middot; Bandwidth: <strong>{g["bandwidth_gbs"]} GB/s</strong>.</p>
</section>
<section class="card">
  <h2 style="margin-top:0">Models That Fit on a Single {escape(g["name"])} (8K Context)</h2>
  <div class="table-scroll">
    <table>
      <thead><tr><th>Model</th><th>Best Precision</th><th>VRAM Used</th><th>Est. Speed</th></tr></thead>
      <tbody>{"".join(fit_rows) if fit_rows else '<tr><td colspan="4">Use multi-GPU or Q2/Q3 quantization below.</td></tr>'}</tbody>
    </table>
  </div>
</section>
{calculator_widget(first_fit)}
"""
        path = f"/gpus/{g['slug']}/"
        write_page(
            f"gpus/{g['slug']}/index.html",
            render_layout(
                f"Best LLMs for {g['name']} ({g['vram_gb']}GB VRAM Guide) | {SITE_NAME}",
                f"Which open-source LLMs fit on {g['name']} ({g['vram_gb']}GB)? Interactive VRAM calculator with KV cache and estimated tokens/sec.",
                path,
                body,
                models,
                gpus,
                first_fit,
                default_gpu_slug=g["slug"],
            ),
        )
        urls.append(path)

    # 4. Curated high-intent Model x GPU landing pages (keep total site lean & high quality)
    curated_pairs = [
        ("qwen3-8b", "rtx-5060-8gb"),
        ("deepseek-r1-distill-qwen-7b", "rtx-5060-8gb"),
        ("qwen3-14b", "rtx-4060-ti-16gb"),
        ("phi-4-14b", "rtx-4060-ti-16gb"),
        ("qwen3-32b", "rtx-4090-24gb"),
        ("qwen3-30b-a3b", "rtx-4090-24gb"),
        ("deepseek-r1-distill-qwen-32b", "rtx-4090-24gb"),
        ("qwen2-5-coder-32b", "rtx-4090-24gb"),
        ("qwen3-32b", "rtx-5090-32gb"),
        ("gemma-3-27b", "rtx-5090-32gb"),
        ("llama-3-3-70b", "nvidia-a100-80gb"),
        ("llama-4-scout-17b-16e", "nvidia-h100-80gb"),
        ("deepseek-r1-distill-llama-70b", "apple-m4-max-64gb"),
        ("qwen3-235b-a22b", "nvidia-h200-141gb"),
        ("deepseek-r1-671b", "nvidia-h200-141gb"),
    ]
    model_map = {m["slug"]: m for m in models}
    gpu_map = {g["slug"]: g for g in gpus}
    for ms, gs in curated_pairs:
        m, g = model_map[ms], gpu_map[gs]
        q4_tot = calc_vram_gb(m, 0.56, 8192)[3]
        fits = q4_tot <= g["vram_gb"]
        verdict = f"Yes — {m['name']} fits on 1x {g['name']} at 4-bit (Q4_K_M), using ~{q4_tot:.1f} GB out of {g['vram_gb']} GB." if fits else f"Not on a single card at Q4_K_M (~{q4_tot:.1f} GB needed vs. {g['vram_gb']} GB available). You need {math.ceil(q4_tot / g['vram_gb'])}x {g['name']} or CPU/RAM offloading."
        body = f"""
<section class="hero">
  <h1>Can {escape(g["name"])} Run {escape(m["name"])}?</h1>
  <p><strong>Verdict:</strong> {escape(verdict)}</p>
</section>
{calculator_widget(m["slug"])}
<section class="card">
  <h2 style="margin-top:0">Related Pages</h2>
  <p><a href="{BASE_PATH}/models/{m["slug"]}/">&larr; All GPUs for {escape(m["name"])}</a> &nbsp;|&nbsp; <a href="{BASE_PATH}/gpus/{g["slug"]}/">All models for {escape(g["name"])} &rarr;</a></p>
</section>
"""
        path = f"/compare/{ms}-on-{gs}/"
        write_page(
            f"compare/{ms}-on-{gs}/index.html",
            render_layout(
                f"Can {g['name']} Run {m['name']}? Exact VRAM & Speed | {SITE_NAME}",
                verdict,
                path,
                body,
                models,
                gpus,
                m["slug"],
                default_gpu_slug=g["slug"],
            ),
        )
        urls.append(path)

    # 5. Privacy Policy (required for AdSense)
    privacy_body = f"""
<section class="hero"><h1>Privacy Policy</h1><p>Last updated: {TODAY}</p></section>
<section class="card">
  <p>{SITE_NAME} runs all VRAM and cost calculations locally in your browser. We do not collect personal information or store your inputs on our servers.</p>
  <p>We may use third-party advertising networks (such as Google AdSense) and affiliate links (such as cloud GPU providers). Third-party vendors may use cookies to serve ads based on your prior visits.</p>
  <p>For automated bug reports or model requests, please use our public GitHub Issues tracker.</p>
</section>
"""
    write_page(
        "privacy.html",
        render_layout(f"Privacy Policy | {SITE_NAME}", f"Privacy policy for {SITE_NAME}.", "/privacy.html", privacy_body, models, gpus, models[0]["slug"]),
    )
    urls.append("/privacy.html")

    # 5b. 404 Page
    notfound_body = f"""
<section class="hero"><h1>404 &mdash; Page Not Found</h1><p>Return to the <a href="{BASE_PATH}/">LLM VRAM Calculator</a>.</p></section>
"""
    write_page(
        "404.html",
        render_layout(f"Page Not Found | {SITE_NAME}", "Page not found.", "/404.html", notfound_body, models, gpus, models[0]["slug"]),
    )

    # 6. sitemap.xml & robots.txt
    sitemap_entries = "\n".join(
        f"  <url><loc>{SITE_URL}{u}</loc><lastmod>{TODAY}</lastmod></url>" for u in urls
    )
    write_page(
        "sitemap.xml",
        f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{sitemap_entries}\n</urlset>\n',
    )
    write_page(
        "robots.txt",
        f"User-agent: *\nAllow: /\nSitemap: {SITE_URL}/sitemap.xml\n",
    )

    print(f"Built {len(urls)} pages into {DIST_DIR}")


if __name__ == "__main__":
    main()
