import os
import uuid
import logging
import mimetypes
import httpx
from typing import Dict, List, Optional
from src.config import TAVILY_API_KEY, AI_WORKSPACE_DIR
from src.services.media.image_service import validate_image_file, resize_image_if_needed

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

def _search_duckduckgo(query: str, max_results: int = 5, include_images: bool = False) -> Dict:
    try:
        from duckduckgo_search import DDGS
        ddgs = DDGS()
        raw_results = list(ddgs.text(query, max_results=max_results))
        formatted_items = []
        for idx, item in enumerate(raw_results, 1):
            title = str(item.get("title") or "Untitled").strip()
            url = str(item.get("href") or "").strip()
            content = str(item.get("body") or "").strip()
            formatted_items.append(f"[{idx}] {title}\nURL: {url}\nSnippet: {content}")
        results_text = "\n\n".join(formatted_items) if formatted_items else "Tidak ada hasil teks ditemukan."
        image_urls = []
        if include_images:
            try:
                raw_images = list(ddgs.images(query, max_results=max_results))
                for img in raw_images:
                    u = img.get("image")
                    if u and str(u).startswith("http"):
                        image_urls.append(str(u))
            except Exception:
                pass
        return {
            "ok": True,
            "query": query,
            "answer": "",
            "results_text": results_text,
            "image_urls": image_urls,
        }
    except Exception as e:
        logger.error("[WEB-SEARCH] DuckDuckGo search fallback failed: %s", e)
        return {"ok": False, "error": f"Pencarian web gagal: {e}"}

def perform_web_search(
    query: str,
    search_depth: str = "basic",
    max_results: int = 5,
    include_images: bool = False,
) -> Dict:
    clean_query = str(query or "").strip()
    if not clean_query:
        return {"ok": False, "error": "Query pencarian tidak boleh kosong."}

    limit = max(1, min(int(max_results or 5), 10))

    if not TAVILY_API_KEY:
        return _search_duckduckgo(clean_query, limit, include_images)

    depth = "advanced" if str(search_depth or "").strip().lower() == "advanced" else "basic"

    payload = {
        "api_key": TAVILY_API_KEY,
        "query": clean_query,
        "search_depth": depth,
        "max_results": limit,
        "include_images": bool(include_images),
        "include_answer": True,
    }

    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.post(TAVILY_SEARCH_URL, json=payload)
            if response.status_code != 200:
                logger.warning("[WEB-SEARCH] Tavily API error (%d), falling back to DuckDuckGo", response.status_code)
                return _search_duckduckgo(clean_query, limit, include_images)
            data = response.json()
    except Exception as e:
        logger.warning("[WEB-SEARCH] Tavily request failed (%s), falling back to DuckDuckGo", e)
        return _search_duckduckgo(clean_query, limit, include_images)

    answer = str(data.get("answer") or "").strip()
    raw_results = data.get("results") or []
    formatted_items: List[str] = []

    for idx, item in enumerate(raw_results, 1):
        title = str(item.get("title") or "Untitled").strip()
        url = str(item.get("url") or "").strip()
        content = str(item.get("content") or "").strip()
        formatted_items.append(f"[{idx}] {title}\nURL: {url}\nSnippet: {content}")

    results_text = "\n\n".join(formatted_items) if formatted_items else "Tidak ada hasil teks ditemukan."
    
    image_urls: List[str] = []
    if include_images:
        raw_images = data.get("images") or []
        for img in raw_images:
            if isinstance(img, str) and img.startswith("http"):
                image_urls.append(img)
            elif isinstance(img, dict) and img.get("url"):
                image_urls.append(str(img.get("url")))

    return {
        "ok": True,
        "query": clean_query,
        "answer": answer,
        "results_text": results_text,
        "image_urls": image_urls,
    }

def download_web_images(image_urls: List[str], max_count: int = 2) -> List[str]:
    if not image_urls:
        return []

    target_dir = os.path.join(AI_WORKSPACE_DIR, "inbox", "media", "images")
    os.makedirs(target_dir, exist_ok=True)

    downloaded_paths: List[str] = []
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    with httpx.Client(timeout=6.0, follow_redirects=True, headers=headers) as client:
        for url in image_urls[:max_count]:
            try:
                clean_url = str(url or "").strip()
                if not clean_url:
                    continue

                resp = client.get(clean_url)
                if resp.status_code != 200 or not resp.content:
                    continue

                content_type = resp.headers.get("content-type", "")
                guessed_ext = mimetypes.guess_extension(content_type.split(";")[0].strip()) or ".png"
                if guessed_ext in (".jpe", ".jpeg"):
                    guessed_ext = ".jpg"

                file_id = uuid.uuid4().hex[:8]
                filename = f"web_img_{file_id}{guessed_ext}"
                save_path = os.path.join(target_dir, filename)

                with open(save_path, "wb") as f:
                    f.write(resp.content)

                validation = validate_image_file(save_path)
                if not validation.get("ok"):
                    try:
                        os.remove(save_path)
                    except OSError:
                        pass
                    continue

                resize_image_if_needed(save_path)
                downloaded_paths.append(save_path)
            except Exception as e:
                logger.warning("[WEB-SEARCH] Failed downloading image %s: %s", url, e)

    return downloaded_paths
