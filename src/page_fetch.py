"""
Layer 3 of the "Check a URL" feature: read a web page safely as plain text.

    safe_fetch(url)          -> {"ok", "error", "final_url", "html"}   (HTML kept in memory only)
    page_features(html, url) -> title, visible text and simple page facts

Safety rules (the page is never shown, opened in a browser or saved):
  * only http:// and https:// on the normal ports; no user:password@ in the address
  * the host must resolve to a public internet address (no localhost, home network,
    cloud metadata or other private addresses), checked again after every redirect
  * at most 5 redirects, 10 seconds in total, 2 MB of data, HTML pages only
  * the HTML is parsed with lxml as data: no JavaScript, CSS, images or frames are
    ever loaded or run; it is dropped right after the text is taken out
  * by default this runs only in the hosted app (Streamlit Cloud), not on your PC

page_features() is a copy of the function used in Colab to build the training
data (colab/phreshphish_page_text.ipynb), so the page model sees pages exactly
the way it saw them in training.
"""
import html as _html
import ipaddress
import os
import re
import socket
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

MAX_BYTES = 2_000_000
TOTAL_SECONDS = 10
MAX_REDIRECTS = 5
MAX_TEXT_CHARS = 4000          # same as in the Colab notebook
USER_AGENT = "Mozilla/5.0 (compatible; university-phishing-demo/1.0)"


# -----------------------------------------------------------------------------
# fetch_allowed()
# True in the hosted app (Streamlit Cloud runs it from /mount/src/...) or when the
# environment variable PHISH_ALLOW_FETCH=1 is set; False on your own PC otherwise.
# -----------------------------------------------------------------------------
def fetch_allowed() -> bool:
    hosted = Path(__file__).resolve().as_posix().startswith("/mount/src/")
    return hosted or os.environ.get("PHISH_ALLOW_FETCH") == "1"


# -----------------------------------------------------------------------------
# public_host(host)
# Resolves the host name and returns an error message if ANY of its addresses
# is not a normal public internet address, otherwise None.
# -----------------------------------------------------------------------------
def public_host(host: str, port: int) -> str | None:
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return "the site's name could not be found (it may no longer exist)"
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                or ip.is_reserved or ip.is_unspecified or not ip.is_global):
            return "the address points to a private or local network, which is never checked"
    return None


# -----------------------------------------------------------------------------
# safe_fetch(url)
# Downloads one HTML page under the safety rules above. Never raises: returns
# {"ok": False, "error": "..."} when the page can't or mustn't be read.
# -----------------------------------------------------------------------------
def safe_fetch(url: str) -> dict:
    import requests

    deadline = time.monotonic() + TOTAL_SECONDS
    current = url.strip()
    if re.match(r"(?i)^[a-z][a-z0-9+.-]*:", current) and not re.match(r"(?i)^https?://", current):
        return {"ok": False, "error": "only http:// and https:// addresses are checked"}
    if not re.match(r"(?i)^https?://", current):
        current = "http://" + current
    with requests.Session() as s:
        s.trust_env = False                      # ignore proxy settings of the machine
        for _ in range(MAX_REDIRECTS + 1):
            p = urlsplit(current)
            if p.scheme not in ("http", "https") or not p.hostname:
                return {"ok": False, "error": "only http:// and https:// addresses are checked"}
            if p.username or p.password:
                return {"ok": False, "error": "addresses with a user name or password are not opened"}
            port = p.port or (443 if p.scheme == "https" else 80)
            if port not in (80, 443):
                return {"ok": False, "error": "only the normal web ports (80 and 443) are checked"}
            bad = public_host(p.hostname, port)
            if bad:
                return {"ok": False, "error": bad}
            left = deadline - time.monotonic()
            if left <= 0:
                return {"ok": False, "error": "the site took too long to answer"}
            try:
                r = s.get(current, timeout=(min(5, left), min(10, left)), allow_redirects=False,
                          stream=True, headers={"User-Agent": USER_AGENT, "Accept": "text/html"})
            except requests.RequestException as e:
                return {"ok": False, "error": f"the site could not be reached ({type(e).__name__})"}
            with r:
                if r.is_redirect or r.status_code in (301, 302, 303, 307, 308):
                    loc = r.headers.get("Location")
                    if not loc:
                        return {"ok": False, "error": "the site sent an empty redirect"}
                    current = urljoin(current, loc)
                    continue
                if r.status_code >= 400:
                    return {"ok": False, "error": f"the site answered with error {r.status_code}"}
                ctype = r.headers.get("Content-Type", "").lower()
                if "html" not in ctype:
                    return {"ok": False, "error": f"not a web page ({ctype.split(';')[0] or 'unknown type'})"}
                data = b""
                for chunk in r.iter_content(65536):
                    data += chunk
                    if len(data) > MAX_BYTES:
                        data = data[:MAX_BYTES]
                        break
                    if time.monotonic() > deadline:
                        return {"ok": False, "error": "the site took too long to send the page"}
                enc = r.encoding if r.encoding and "charset" in ctype else "utf-8"
                return {"ok": True, "error": "", "final_url": current,
                        "html": data.decode(enc, errors="replace")}
        return {"ok": False, "error": "too many redirects"}


# ----- copied from colab/phreshphish_page_text.ipynb (cell 2) -----------------------
DROP_TAGS = ['script', 'style', 'noscript', 'template', 'svg', 'iframe', 'frame', 'object', 'embed', 'head']
WS = re.compile(r'\s+')
URL_RE = re.compile(r'(?i)\bhttps?://')


def base_domain(host):
    host = (host or '').lower().split(':')[0].strip('.')
    parts = host.split('.')
    return '.'.join(parts[-2:]) if len(parts) >= 2 else host


def defang(s):
    return URL_RE.sub(lambda m: m.group(0).lower().replace('http', 'hxxp'), s)


def page_features(raw_html, page_url):
    import lxml.html
    from lxml import etree

    f = dict(ok=0, title='', text='', html_chars=len(raw_html or ''), n_forms=0, has_password=0,
             external_form=0, n_hidden_inputs=0, n_inputs=0, n_iframes=0, n_scripts=0,
             n_external_scripts=0, n_links=0, n_external_links=0, n_empty_links=0,
             meta_refresh=0, n_images=0)
    if not raw_html or len(raw_html) < 20:
        return f
    try:
        doc = lxml.html.fromstring(raw_html.encode('utf-8', 'ignore'))
    except Exception:
        return f
    dom = base_domain(urlsplit(page_url).hostname)

    def is_external(link):
        try:
            h = urlsplit(urljoin(page_url, link)).hostname
        except Exception:
            return 0
        return int(bool(h) and base_domain(h) != dom)
    t = doc.find('.//title')
    f['title'] = WS.sub(' ', t.text_content()).strip()[:300] if t is not None else ''
    forms = doc.findall('.//form'); f['n_forms'] = len(forms)
    f['external_form'] = int(any(is_external(fm.get('action') or '') for fm in forms if (fm.get('action') or '').strip()))
    inputs = doc.findall('.//input'); f['n_inputs'] = len(inputs)
    f['has_password'] = int(any((i.get('type') or '').lower() == 'password' for i in inputs))
    f['n_hidden_inputs'] = sum((i.get('type') or '').lower() == 'hidden' for i in inputs)
    f['n_iframes'] = len(doc.findall('.//iframe')) + len(doc.findall('.//frame'))
    scripts = doc.findall('.//script'); f['n_scripts'] = len(scripts)
    f['n_external_scripts'] = sum(is_external(s.get('src')) for s in scripts if s.get('src'))
    links = [a.get('href') or '' for a in doc.findall('.//a')]; f['n_links'] = len(links)
    f['n_empty_links'] = sum(1 for h in links if h.strip() in ('', '#', 'javascript:void(0)', 'javascript:;'))
    f['n_external_links'] = sum(is_external(h) for h in links if h.strip() and not h.strip().startswith(('#', 'javascript:', 'mailto:')))
    f['meta_refresh'] = int(any((m.get('http-equiv') or '').lower() == 'refresh' for m in doc.findall('.//meta')))
    f['n_images'] = len(doc.findall('.//img'))
    etree.strip_elements(doc, *DROP_TAGS, with_tail=False)
    body = doc.find('.//body')
    txt = (body if body is not None else doc).text_content()
    txt = WS.sub(' ', _html.unescape(txt)).strip()
    f['text'] = defang(txt[:MAX_TEXT_CHARS]); f['title'] = defang(f['title']); f['ok'] = 1
    return f
# ----- end of copy -----------------------------------------------------------------------


# -----------------------------------------------------------------------------
# read_page(url)
# safe_fetch + page_features; the HTML is dropped before returning.
# -----------------------------------------------------------------------------
def read_page(url: str) -> dict:
    got = safe_fetch(url)
    if not got["ok"]:
        return {"ok": 0, "error": got["error"]}
    f = page_features(got.pop("html"), got["final_url"])
    f["final_url"] = got["final_url"]
    f["error"] = "" if f["ok"] else "the page could not be read as HTML"
    return f
