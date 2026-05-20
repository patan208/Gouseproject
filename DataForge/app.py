"""
DataForge — AI-Powered Dataset Generation Platform
Local web server: run `python app.py` then open http://localhost:5000
"""

import os
import re
import csv
import json
import time
import threading
import feedparser
import requests
import pandas as pd
import numpy as np
import warnings
from datetime import datetime
from collections import Counter
from urllib.parse import urlparse, urlunparse, parse_qs, urlencode, quote_plus
from flask import Flask, render_template, request, jsonify, send_file, Response
import queue

warnings.filterwarnings("ignore")

# ── Optional imports with fallbacks ──
try:
    from ddgs import DDGS
    DDGS_AVAILABLE = True
except ImportError:
    DDGS_AVAILABLE = False

try:
    from newspaper import Article as NewspaperArticle
    NEWSPAPER_AVAILABLE = True
except ImportError:
    NEWSPAPER_AVAILABLE = False

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
    _sia = SentimentIntensityAnalyzer()
except ImportError:
    VADER_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False

# ─────────────────────────────────────────────────────────
#  Flask app & global job store
# ─────────────────────────────────────────────────────────
app = Flask(__name__)
JOBS = {}          # job_id → {status, log, df, params}
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────
#  URL UTILITIES
# ─────────────────────────────────────────────────────────
def _normalize_url(url):
    try:
        p = urlparse(url)
        noise = {"utm_source","utm_medium","utm_campaign","utm_content",
                 "utm_term","fbclid","gclid","ref","source","via"}
        qs = {k: v for k, v in parse_qs(p.query).items() if k not in noise}
        return urlunparse((p.scheme, p.netloc, p.path, p.params,
                           urlencode(qs, doseq=True), "")).rstrip("/")
    except Exception:
        return url

def _is_valid_article_url(url):
    if not url or not url.startswith("http"):
        return False
    bad = [
        r"\.(jpg|jpeg|png|gif|svg|webp|pdf|zip|mp4|mp3)$",
        r"(twitter|facebook|instagram|youtube|tiktok|linkedin)\.com",
        r"(accounts\.google|login|signin|signup|subscribe)",
        r"news\.google\.com/(?!rss)",
    ]
    return not any(re.search(p, url, re.I) for p in bad)

def _decode_google_news_url(url):
    if "news.google.com/rss/articles/" not in url:
        return url
    try:
        import base64
        encoded = url.split("/articles/")[-1].split("?")[0]
        encoded += "=" * (4 - len(encoded) % 4)
        decoded = base64.urlsafe_b64decode(encoded)
        start = decoded.find(b"http")
        if start == -1:
            return url
        url_bytes = decoded[start:]
        end = next((i for i, b in enumerate(url_bytes) if b < 32 or b > 126), len(url_bytes))
        return url_bytes[:end].decode("utf-8", errors="ignore")
    except Exception:
        return url


# ─────────────────────────────────────────────────────────
#  AI TOPIC NORMALIZATION  ← fixes single-word problem
# ─────────────────────────────────────────────────────────
def normalize_topic(topic: str) -> str:
    """
    Accepts full sentences, phrases, or keywords and returns a
    clean search-optimized query string.
    Examples:
        'what is machine learning' → 'machine learning'
        'Tell me about climate change effects' → 'climate change effects'
        'blockchain' → 'blockchain'
    """
    topic = topic.strip()
    # Remove question/instruction prefixes
    filler = re.compile(
        r"^(tell me about|what is|what are|explain|give me|search for|"
        r"find articles on|articles about|news about|information on|"
        r"i want to know about|show me)\s+",
        re.IGNORECASE,
    )
    topic = filler.sub("", topic)
    # Remove trailing punctuation
    topic = re.sub(r"[?.!]+$", "", topic).strip()
    return topic


# ─────────────────────────────────────────────────────────
#  LINK DISCOVERY — supports up to 1000 links
# ─────────────────────────────────────────────────────────
def _search_ddgs(topic, max_results=100):
    if not DDGS_AVAILABLE:
        return []
    urls = []
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(f"{topic} news article", max_results=max_results, safesearch="off"))
        for r in results:
            url = r.get("href","") or r.get("url","")
            if _is_valid_article_url(url):
                urls.append(_normalize_url(url))
    except Exception:
        pass
    return urls

def _search_google_news_rss(topic, max_results=200):
    urls = []
    try:
        encoded = quote_plus(topic)
        rss_url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
        feed = feedparser.parse(rss_url)
        for entry in feed.entries[:max_results]:
            url = _decode_google_news_url(entry.get("link",""))
            if _is_valid_article_url(url):
                urls.append(_normalize_url(url))
    except Exception:
        pass
    return urls

def _search_gdelt(topic, max_results=200):
    urls = []
    try:
        encoded = quote_plus(topic)
        api_url = (
            f"https://api.gdeltproject.org/api/v2/doc/doc"
            f"?query={encoded}&mode=artlist&maxrecords={max_results}"
            f"&format=json&sort=DateDesc"
        )
        resp = requests.get(api_url, timeout=15, headers={"User-Agent":"DataForge/2.0"})
        resp.raise_for_status()
        for art in resp.json().get("articles",[]):
            url = art.get("url","")
            if _is_valid_article_url(url):
                urls.append(_normalize_url(url))
    except Exception:
        pass
    return urls

def _search_reddit(topic, max_results=50):
    urls = []
    try:
        encoded = quote_plus(topic)
        resp = requests.get(
            f"https://www.reddit.com/search.json?q={encoded}&sort=relevance&limit={max_results}",
            headers={"User-Agent":"DataForge/2.0 (dataset research)"}, timeout=10
        )
        resp.raise_for_status()
        for post in resp.json().get("data",{}).get("children",[]):
            d = post.get("data",{})
            url = d.get("url","")
            if not d.get("is_self",True) and _is_valid_article_url(url):
                urls.append(_normalize_url(url))
    except Exception:
        pass
    return urls

def _search_hackernews(topic, max_results=50):
    urls = []
    try:
        encoded = quote_plus(topic)
        resp = requests.get(
            f"https://hn.algolia.com/api/v1/search?query={encoded}&tags=story&hitsPerPage={max_results}",
            headers={"User-Agent":"DataForge/2.0"}, timeout=10
        )
        resp.raise_for_status()
        for hit in resp.json().get("hits",[]):
            url = hit.get("url","")
            if _is_valid_article_url(url):
                urls.append(_normalize_url(url))
    except Exception:
        pass
    return urls

def _search_bing_news(topic, max_results=100):
    urls = []
    try:
        encoded = quote_plus(topic)
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9",
        }
        resp = requests.get(f"https://www.bing.com/news/search?q={encoded}&count=50", headers=headers, timeout=12)
        soup = BeautifulSoup(resp.text, "lxml") if BS4_AVAILABLE else None
        if soup:
            for a in soup.select("a.news-card, div.news-card a, .newsitem a, a[data-url]"):
                url = a.get("data-url") or a.get("href","")
                if url and url.startswith("http") and "bing.com" not in url and _is_valid_article_url(url):
                    urls.append(_normalize_url(url))
            for a in soup.select("h2 a[href]"):
                href = a.get("href","")
                if href.startswith("http") and "bing.com" not in href and _is_valid_article_url(href):
                    urls.append(_normalize_url(href))
        urls = list(dict.fromkeys(urls))[:max_results]
    except Exception:
        pass
    return urls

def _search_wikipedia(topic, max_results=30):
    urls = []
    try:
        encoded = quote_plus(topic)
        resp = requests.get(
            f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={encoded}&format=json&srlimit=3",
            headers={"User-Agent":"DataForge/2.0"}, timeout=10
        )
        results = resp.json().get("query",{}).get("search",[])
        if not results:
            return []
        title = results[0]["title"].replace(" ","_")
        page_resp = requests.get(f"https://en.wikipedia.org/wiki/{quote_plus(title)}",
                                  headers={"User-Agent":"DataForge/2.0"}, timeout=10)
        if BS4_AVAILABLE:
            soup = BeautifulSoup(page_resp.text, "lxml")
            for a in soup.select(".reflist a.external, #External_links + ul a.external"):
                href = a.get("href","")
                if _is_valid_article_url(href):
                    urls.append(_normalize_url(href))
                    if len(urls) >= max_results:
                        break
    except Exception:
        pass
    return urls


def discover_links(topic, max_links=1000, log_fn=None):
    """Multi-source link discovery — supports up to 1000 links."""
    def log(msg):
        if log_fn:
            log_fn(msg)

    # Normalize the topic (handle sentences/phrases)
    clean_topic = normalize_topic(topic)
    log(f"🧠 AI interpreted query: \"{clean_topic}\"")
    log(f"🔍 Discovering links across 7 sources (max: {max_links})...")

    seen = set()
    all_urls = []

    def _add(urls, source_name):
        count_before = len(all_urls)
        for u in urls:
            if u not in seen:
                seen.add(u)
                all_urls.append(u)
        added = len(all_urls) - count_before
        log(f"  ✓ {source_name}: +{added} links ({len(all_urls)} total)")

    _add(_search_ddgs(clean_topic, max_results=min(max_links, 200)), "DuckDuckGo")
    _add(_search_google_news_rss(clean_topic, max_results=min(max_links, 200)), "Google News RSS")
    _add(_search_gdelt(clean_topic, max_results=min(max_links, 200)), "GDELT")
    _add(_search_reddit(clean_topic, max_results=50), "Reddit")
    _add(_search_hackernews(clean_topic, max_results=50), "Hacker News")
    _add(_search_bing_news(clean_topic, max_results=100), "Bing News")
    _add(_search_wikipedia(clean_topic, max_results=30), "Wikipedia")

    final = all_urls[:max_links]
    log(f"✅ Total unique links found: {len(final)} (from {len(all_urls)} raw)")
    return final, clean_topic


# ─────────────────────────────────────────────────────────
#  ARTICLE SCRAPING
# ─────────────────────────────────────────────────────────
def scrape_article(url, min_length=200):
    text, title = "", ""
    try:
        if NEWSPAPER_AVAILABLE:
            art = NewspaperArticle(url)
            art.download()
            art.parse()
            text = art.text.strip()
            title = art.title.strip()
        if not text and BS4_AVAILABLE:
            resp = requests.get(url, timeout=10, headers={"User-Agent":"DataForge/2.0"})
            soup = BeautifulSoup(resp.text, "lxml")
            for tag in soup(["script","style","nav","footer","header","aside"]):
                tag.decompose()
            title = soup.title.string.strip() if soup.title else ""
            paragraphs = [p.get_text(separator=" ").strip() for p in soup.find_all("p")]
            text = " ".join(p for p in paragraphs if len(p) > 40)
    except Exception:
        pass
    return (text, title) if len(text) >= min_length else (None, None)


# ─────────────────────────────────────────────────────────
#  SIZE ESTIMATION
# ─────────────────────────────────────────────────────────
def estimate_size_mb(num_articles, avg_words=400):
    """Estimate CSV output size based on article count."""
    # ~6 bytes/word × avg_words + ~200 bytes metadata per row
    bytes_per_row = avg_words * 6 + 200
    total_bytes = num_articles * bytes_per_row
    return total_bytes / (1024 * 1024)

SIZE_PRESETS = {
    "small":     {"max_links":  50,  "label": "~50 articles",  "est": "~1–5 MB"},
    "medium":    {"max_links": 200,  "label": "~200 articles", "est": "~20–50 MB"},
    "large":     {"max_links": 500,  "label": "~500 articles", "est": "~100–500 MB"},
    "xl":        {"max_links": 1000, "label": "~1000 articles","est": "~500 MB–2 GB"},
    "unlimited": {"max_links": 1000, "label": "No limit",      "est": "up to 10 GB"},
}


# ─────────────────────────────────────────────────────────
#  ANALYSIS
# ─────────────────────────────────────────────────────────
def analyze_sentiment(text):
    if not VADER_AVAILABLE:
        return "NEUTRAL", 0.0, 0.0, 0.0, 0.0
    s = _sia.polarity_scores(text)
    c = s["compound"]
    label = "POSITIVE" if c >= 0.05 else ("NEGATIVE" if c <= -0.05 else "NEUTRAL")
    return label, round(c,4), round(s["pos"],4), round(s["neg"],4), round(s["neu"],4)

def cluster_topics(texts, n_clusters=5):
    if not SKLEARN_AVAILABLE or len(texts) < n_clusters:
        return [0]*len(texts), {i:"cluster_"+str(i) for i in range(n_clusters)}
    try:
        vec = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1,2))
        X = vec.fit_transform(texts)
        k = min(n_clusters, len(texts))
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        terms = vec.get_feature_names_out()
        cluster_names = {}
        for i, center in enumerate(km.cluster_centers_):
            top = [terms[j] for j in center.argsort()[-3:][::-1]]
            cluster_names[i] = "_".join(top)
        return labels.tolist(), cluster_names
    except Exception:
        return [0]*len(texts), {}


# ─────────────────────────────────────────────────────────
#  MAIN PIPELINE (runs in background thread)
# ─────────────────────────────────────────────────────────
def run_pipeline(job_id, topic, max_links, num_clusters, size_limit_gb, delay):
    job = JOBS[job_id]
    logs = job["logs"]

    def log(msg):
        ts = datetime.now().strftime("%H:%M:%S")
        entry = {"ts": ts, "msg": msg}
        logs.append(entry)
        job["last_update"] = time.time()

    try:
        job["status"] = "running"
        log("🚀 Pipeline started")
        log(f"📋 Config: topic='{topic}' | max_links={max_links} | clusters={num_clusters}")

        # ── Step 1: Discover links ──
        links, clean_topic = discover_links(topic, max_links=max_links, log_fn=log)
        job["total_links"] = len(links)

        if not links:
            log("❌ No links found. Try a different topic.")
            job["status"] = "error"
            return

        # ── Step 2: Scrape articles ──
        log(f"📰 Scraping {len(links)} articles...")
        rows = []
        scraped = 0
        failed = 0
        size_bytes = 0

        for i, url in enumerate(links):
            # Check size limit
            if size_limit_gb and size_bytes >= size_limit_gb * 1024**3:
                log(f"⚠️  Size limit ({size_limit_gb}GB) reached at article {i}. Stopping.")
                break

            text, title = scrape_article(url)
            if text:
                domain = urlparse(url).netloc
                s_label, s_score, s_pos, s_neg, s_neu = analyze_sentiment(text)
                row = {
                    "id": scraped + 1,
                    "topic_query": clean_topic,
                    "url": url,
                    "domain": domain,
                    "title": title or "",
                    "text": text,
                    "word_count": len(text.split()),
                    "scraped_at": datetime.now().isoformat(),
                    "sentiment_label": s_label,
                    "sentiment_score": s_score,
                    "sentiment_pos": s_pos,
                    "sentiment_neg": s_neg,
                    "sentiment_neu": s_neu,
                    "topic_cluster_id": 0,
                    "topic_label": "",
                }
                rows.append(row)
                size_bytes += len(text.encode("utf-8"))
                scraped += 1

                if scraped % 10 == 0 or scraped <= 5:
                    size_mb = size_bytes / (1024*1024)
                    log(f"  [{i+1}/{len(links)}] ✓ Scraped {scraped} articles | {size_mb:.1f} MB so far")
            else:
                failed += 1

            job["progress"] = round((i + 1) / len(links) * 100)
            job["scraped"] = scraped
            time.sleep(delay)

        log(f"✅ Scraping done: {scraped} success, {failed} failed")

        if not rows:
            log("❌ No articles successfully scraped.")
            job["status"] = "error"
            return

        # ── Step 3: Topic clustering ──
        log(f"🧩 Clustering into {num_clusters} topic groups...")
        texts = [r["text"] for r in rows]
        cluster_ids, cluster_names = cluster_topics(texts, n_clusters=num_clusters)
        for i, row in enumerate(rows):
            row["topic_cluster_id"] = cluster_ids[i]
            row["topic_label"] = cluster_names.get(cluster_ids[i], f"cluster_{cluster_ids[i]}")

        # ── Step 4: Save dataset ──
        df = pd.DataFrame(rows)
        safe_topic = re.sub(r"[^a-zA-Z0-9_]", "_", clean_topic)[:40]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{safe_topic}_{ts}.csv"
        filepath = os.path.join(OUTPUT_DIR, filename)
        df.to_csv(filepath, index=False)
        file_size = os.path.getsize(filepath)
        size_mb = file_size / (1024*1024)

        job["status"] = "done"
        job["filename"] = filename
        job["filepath"] = filepath
        job["stats"] = {
            "articles": scraped,
            "words": int(df["word_count"].sum()),
            "size_mb": round(size_mb, 2),
            "sentiment_pos": int((df["sentiment_label"]=="POSITIVE").sum()),
            "sentiment_neg": int((df["sentiment_label"]=="NEGATIVE").sum()),
            "sentiment_neu": int((df["sentiment_label"]=="NEUTRAL").sum()),
            "clusters": num_clusters,
            "top_domains": df["domain"].value_counts().head(5).to_dict(),
        }
        log(f"💾 Dataset saved: {filename} ({size_mb:.2f} MB)")
        log(f"📊 {scraped} articles | {int(df['word_count'].sum()):,} words | {size_mb:.2f} MB")
        log("🎉 Pipeline complete!")

    except Exception as e:
        import traceback
        log(f"❌ Error: {str(e)}")
        log(traceback.format_exc())
        job["status"] = "error"


# ─────────────────────────────────────────────────────────
#  FLASK ROUTES
# ─────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/start", methods=["POST"])
def start_job():
    data = request.json
    topic = data.get("topic","").strip()
    if not topic:
        return jsonify({"error": "Topic is required"}), 400

    preset = data.get("size_preset", "medium")
    cfg = SIZE_PRESETS.get(preset, SIZE_PRESETS["medium"])
    max_links = int(data.get("max_links", cfg["max_links"]))
    max_links = max(1, min(1000, max_links))

    size_limit_gb = None
    if preset == "small":   size_limit_gb = 0.1
    elif preset == "medium":  size_limit_gb = 2.0
    elif preset == "large":   size_limit_gb = 5.0
    elif preset == "xl":      size_limit_gb = 10.0
    # unlimited → None (no cap)

    num_clusters = int(data.get("num_clusters", 5))
    delay = float(data.get("delay", 0.5))

    import uuid
    job_id = str(uuid.uuid4())[:8]
    JOBS[job_id] = {
        "status": "starting",
        "logs": [],
        "progress": 0,
        "scraped": 0,
        "total_links": 0,
        "filename": None,
        "filepath": None,
        "stats": None,
        "last_update": time.time(),
    }

    t = threading.Thread(
        target=run_pipeline,
        args=(job_id, topic, max_links, num_clusters, size_limit_gb, delay),
        daemon=True
    )
    t.start()
    return jsonify({"job_id": job_id})

@app.route("/api/status/<job_id>")
def job_status(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify({
        "status": job["status"],
        "progress": job["progress"],
        "scraped": job["scraped"],
        "total_links": job["total_links"],
        "logs": job["logs"][-50:],  # last 50 log lines
        "filename": job["filename"],
        "stats": job["stats"],
    })

@app.route("/api/download/<job_id>")
def download_file(job_id):
    job = JOBS.get(job_id)
    if not job or not job.get("filepath"):
        return jsonify({"error": "File not ready"}), 404
    return send_file(job["filepath"], as_attachment=True,
                     download_name=job["filename"],
                     mimetype="text/csv")

@app.route("/api/presets")
def get_presets():
    return jsonify(SIZE_PRESETS)

if __name__ == "__main__":
    print("="*55)
    print("  DataForge — AI Dataset Generation Platform")
    print("  http://localhost:5000")
    print("="*55)
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
