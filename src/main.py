import asyncio
import json
import os
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

try:
    from apify import Actor
    HAS_APIFY = True
except ImportError:
    HAS_APIFY = False

AI_BOTS = [
    "GPTBot",
    "OAI-SearchBot",
    "ChatGPT-User",
    "ClaudeBot",
    "anthropic-ai",
    "PerplexityBot",
    "Google-Extended",
    "CCBot",
]


async def check_domain_ai_readiness(client: httpx.AsyncClient, origin: str) -> dict[str, Any]:
    robots_url = f"{origin}/robots.txt"
    llms_url = f"{origin}/llms.txt"
    llms_full_url = f"{origin}/llms-full.txt"

    out: dict[str, Any] = {
        "robotsTxtStatus": None,
        "aiBotPermissions": {},
        "hasLlmsTxt": False,
        "llmsTxtLength": 0,
        "hasLlmsFullTxt": False,
        "sitemaps": [],
    }

    try:
        r = await client.get(robots_url)
        out["robotsTxtStatus"] = r.status_code
        if r.status_code == 200 and r.text:
            rp = RobotFileParser()
            lines = r.text.splitlines()
            rp.parse(lines)
            for bot in AI_BOTS:
                out["aiBotPermissions"][bot] = "allowed" if rp.can_fetch(bot, f"{origin}/") else "blocked"
            out["sitemaps"] = [
                ln.split(":", 1)[1].strip()
                for ln in lines
                if ln.lower().startswith("sitemap:")
            ][:5]
        else:
            for bot in AI_BOTS:
                out["aiBotPermissions"][bot] = "allowed_default"
    except Exception as e:
        out["robotsTxtError"] = str(e)

    try:
        r2 = await client.get(llms_url)
        ct = (r2.headers.get("content-type") or "").lower()
        if r2.status_code == 200 and "text/html" not in ct and len(r2.text.strip()) > 20:
            out["hasLlmsTxt"] = True
            out["llmsTxtLength"] = len(r2.text.strip())
    except Exception:
        pass

    try:
        r3 = await client.get(llms_full_url)
        ct3 = (r3.headers.get("content-type") or "").lower()
        if r3.status_code == 200 and "text/html" not in ct3 and len(r3.text.strip()) > 20:
            out["hasLlmsFullTxt"] = True
    except Exception:
        pass

    return out


def parse_json_ld(soup: BeautifulSoup) -> tuple[list[dict[str, Any]], list[str]]:
    schemas: list[dict[str, Any]] = []
    errors: list[str] = []
    for idx, tag in enumerate(soup.find_all("script", attrs={"type": re.compile(r"application/ld\+json", re.I)})):
        raw = (tag.string or tag.get_text() or "").strip()
        if not raw:
            errors.append(f"JSON-LD block #{idx + 1} is empty")
            continue
        try:
            parsed = json.loads(raw)
            nodes = parsed if isinstance(parsed, list) else (parsed.get("@graph") if isinstance(parsed, dict) and isinstance(parsed.get("@graph"), list) else [parsed])
            for node in nodes:
                if isinstance(node, dict):
                    t = node.get("@type")
                    schemas.append({
                        "type": t,
                        "context": node.get("@context") or (parsed.get("@context") if isinstance(parsed, dict) else None),
                        "keys": list(node.keys())[:12],
                    })
                    if not t:
                        errors.append(f"JSON-LD block #{idx + 1} missing @type")
        except Exception as e:
            errors.append(f"JSON-LD block #{idx + 1} invalid JSON: {e}")
    return schemas, errors


async def audit_url(
    client: httpx.AsyncClient,
    url: str,
    domain_cache: dict[str, dict[str, Any]],
    check_ai: bool,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    async with sem:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        t0 = asyncio.get_event_loop().time()
        try:
            resp = await client.get(url)
            elapsed_ms = int((asyncio.get_event_loop().time() - t0) * 1000)
        except Exception as e:
            return {"url": url, "statusCode": None, "error": str(e), "auditedAt": datetime.now(timezone.utc).isoformat()}

        soup = BeautifulSoup(resp.text, "html.parser")
        title = (soup.title.string or "").strip() if soup.title and soup.title.string else ""
        meta_desc_el = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
        meta_desc = (meta_desc_el.get("content") or "").strip() if meta_desc_el else ""
        canonical_el = soup.find("link", attrs={"rel": re.compile(r"canonical", re.I)})
        canonical = canonical_el.get("href") if canonical_el else None
        robots_el = soup.find("meta", attrs={"name": re.compile(r"^robots$", re.I)})
        meta_robots = robots_el.get("content") if robots_el else None
        h1s = [h.get_text(" ", strip=True) for h in soup.find_all("h1")]

        og = {
            m.get("property"): m.get("content")
            for m in soup.find_all("meta", attrs={"property": re.compile(r"^og:", re.I)})
            if m.get("property") and m.get("content")
        }
        twitter = {
            m.get("name"): m.get("content")
            for m in soup.find_all("meta", attrs={"name": re.compile(r"^twitter:", re.I)})
            if m.get("name") and m.get("content")
        }

        schemas, schema_errors = parse_json_ld(soup)

        issues: list[str] = []
        score = 100
        if not title:
            issues.append("Missing <title> tag")
            score -= 15
        elif len(title) < 20 or len(title) > 65:
            issues.append(f"Title length suboptimal ({len(title)} chars; ideal 20-65)")
            score -= 5
        if not meta_desc:
            issues.append("Missing meta description")
            score -= 12
        elif len(meta_desc) < 70 or len(meta_desc) > 165:
            issues.append(f"Meta description length suboptimal ({len(meta_desc)} chars; ideal 70-165)")
            score -= 4
        if len(h1s) == 0:
            issues.append("Missing <h1> heading")
            score -= 10
        elif len(h1s) > 1:
            issues.append(f"Multiple <h1> tags ({len(h1s)})")
            score -= 5
        if not canonical:
            issues.append("Missing canonical link")
            score -= 6
        if not og.get("og:title") or not og.get("og:image"):
            issues.append("Incomplete OpenGraph tags (og:title / og:image)")
            score -= 6
        if not schemas:
            issues.append("No JSON-LD structured data found")
            score -= 12
        if schema_errors:
            issues.extend(schema_errors)
            score -= min(20, 10 * len(schema_errors))

        ai_info = None
        if check_ai:
            if origin not in domain_cache:
                domain_cache[origin] = await check_domain_ai_readiness(client, origin)
            ai_info = domain_cache[origin]
            if not ai_info.get("hasLlmsTxt"):
                issues.append("No /llms.txt file detected (AI discoverability opportunity)")
                score -= 5

        return {
            "url": url,
            "finalUrl": str(resp.url),
            "statusCode": resp.status_code,
            "responseTimeMs": elapsed_ms,
            "seoScore": max(0, score),
            "title": title,
            "titleLength": len(title),
            "metaDescription": meta_desc,
            "metaDescriptionLength": len(meta_desc),
            "canonical": canonical,
            "metaRobots": meta_robots,
            "h1Count": len(h1s),
            "h1First": h1s[0] if h1s else None,
            "openGraph": og,
            "twitterCard": twitter,
            "jsonLdCount": len(schemas),
            "jsonLdSchemas": schemas,
            "aiReadiness": ai_info,
            "issues": issues,
            "auditedAt": datetime.now(timezone.utc).isoformat(),
        }


async def run_audit(inp: dict[str, Any]) -> list[dict[str, Any]]:
    urls = [u.strip() for u in (inp.get("urls") or []) if isinstance(u, str) and u.strip()]
    check_ai = bool(inp.get("checkAiBots", True))
    conc = max(1, min(20, int(inp.get("maxConcurrency") or 5)))
    sem = asyncio.Semaphore(conc)
    domain_cache: dict[str, dict[str, Any]] = {}
    headers = {"User-Agent": "TableSnapSEOAuditBot/1.0 (+https://tablesnappro.xyz)"}
    async with httpx.AsyncClient(headers=headers, timeout=20.0, follow_redirects=True) as client:
        return list(await asyncio.gather(*(audit_url(client, u, domain_cache, check_ai, sem) for u in urls)))


async def main() -> None:
    if os.environ.get("APIFY_IS_AT_HOME") or os.environ.get("APIFY_TOKEN") or os.environ.get("APIFY_DEFAULT_DATASET_ID"):
        from apify import Actor  # fail loudly in Apify cloud if SDK import breaks
        async with Actor:
            inp = await Actor.get_input() or {}
            results = await run_audit(inp)
            if results:
                await Actor.push_data(results)
            Actor.log.info(f"Audited and pushed {len(results)} URLs.")
    else:
        results = await run_audit({"urls": ["https://tablesnappro.xyz/", "https://example.com/"], "checkAiBots": True})
        print(f"LOCAL TEST OK | audited={len(results)}")
        for r in results:
            print(json.dumps({k: r.get(k) for k in ("url", "statusCode", "seoScore", "jsonLdCount", "aiReadiness", "issues")}, ensure_ascii=False))
