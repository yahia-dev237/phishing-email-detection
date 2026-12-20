"""
Rule-based detection of web-attack payloads inside a URL or request.

The rules look only at the TEXT of the address (and a POST body, if given); they
never contact the site. They complement the trained model: rules are exact and
explainable for well-known payloads, the model catches disguised variants.

Each rule has a category (SQL injection, XSS, path traversal, ...) so the app can
say WHICH kind of attack it found.
"""
import re
from urllib.parse import unquote_plus

# -----------------------------------------------------------------------------
# normalise()
# Decodes percent-encoding up to 3 times (attackers often double-encode, e.g.
# %2527 -> %27 -> '), lower-cases, and collapses SQL comments used as spaces
# (UNION/**/SELECT). The result is only used for matching.
# -----------------------------------------------------------------------------
def normalise(text: str) -> str:
    s = text or ""
    for _ in range(3):
        decoded = unquote_plus(s)
        if decoded == s:
            break
        s = decoded
    s = s.lower()
    s = re.sub(r"/\*.*?\*/", " ", s)          # inline comments used as spaces
    return re.sub(r"\s+", " ", s)


RULES = {
    "SQL injection": [
        r"\bunion\b.{0,40}\bselect\b",                     # UNION SELECT
        r"['\"`]\s*(or|and)\s*['\"`]?\w*['\"`]?\s*(=|like|<|>)",   # ' OR '1'='1 , ' AND 1=1
        r"\b(or|and)\s+\d+\s*=\s*\d+",                      # OR 1=1
        r"['\"`]\s*;?\s*--",                                # quote then comment
        r";\s*(drop|delete|insert|update|alter|create|truncate|exec)\b",
        r"\b(sleep|benchmark|pg_sleep)\s*\(",               # time-based blind
        r"\bwaitfor\s+delay\b",
        r"\binformation_schema\b|\bsysobjects\b|\bxp_cmdshell\b",
        r"\b(select|insert|delete|update)\s[^/\-]{0,60}?\b(from|into|set|where)\b",  # spaces, not-hyphenated page names
        r"['\"`]\s*\)\s*(or|and)\b",                        # ') OR
        r"\bchar\s*\(\s*\d+",                               # CHAR(39) obfuscation
        r"\bconcat\s*\(|\bgroup_concat\s*\(",
        r"(^|[?&])[\w.\[\]-]+=\s*['\"`]",                   # a parameter value that starts with a quote
    ],
    "Cross-site scripting (XSS)": [
        r"<\s*script\b", r"javascript\s*:", r"vbscript\s*:", r"\bon(error|load|mouseover|focus|click)\s*=",
        r"<\s*(img|svg|iframe|body)\b[^>]*\bon\w+\s*=", r"\balert\s*\(", r"document\.cookie",
        r"data\s*:\s*text/html",
    ],
    "Path traversal / file disclosure": [
        r"(^|[/\\=])\.\.[/\\]", r"/etc/passwd|/etc/shadow|boot\.ini|win\.ini",
        r"\x00",                                            # null byte (%00) cutting a file name
    ],
    "Probing for hidden or backup files": [
        r"\.(bak|old|orig|inc|swp|sav|tmp|sql|env|config|ini|log|cfg)(/?$|[?&#])",
        r"(^|/)(\.git|\.svn|\.htaccess|\.htpasswd|\.ds_store|web\.config|wp-config\.php|phpinfo\.php)\b",
        r"\.\w{1,5}~(/?$|[?&#])",                           # editor backup files: page.jsp~
    ],
    "Server-side include / template injection": [
        r"<!--\s*#\s*(include|exec|echo|config)\b",         # server-side include
        r"\{\{[^}]{0,80}[*(.:|][^}]{0,80}\}\}", r"\$\{[^}]{0,80}[*(.:][^}]{0,80}\}", r"<%.{0,80}%>", r"\$\{jndi:",
    ],
    "Command injection": [
        r"[;|`&]\s*(cat|ls|id|whoami|wget|curl|nc|bash|sh|ping|rm|dir|type|net)(\s|$)",
        r"\$\(\s*\w+", r"\|\|\s*\w+\s*\|\|",
    ],
    "LDAP / XPath injection": [
        r"\*\s*\)\s*\(", r"\)\s*\(\s*[|&!]", r"\(\s*[|&]\s*\(",     # *)(  )(|  (|(
        r"[?&][^&=]*=[^&]*\*[/(]",                          # wildcard filters in a value, e.g. login=k*/ato
        r"\bcount\s*\(\s*/", r"=[^&]*(?<!:)//\s*(user|users|password|\*)\b",
    ],
    "Remote file inclusion": [
        r"=\s*(php|file|expect|zip|phar|gopher|dict)://",
    ],
    "XML external entity (XXE)": [r"<!\s*(entity|doctype)\b"],
    "NoSQL injection": [r"\[\s*\$(ne|gt|lt|regex|where|exists)\s*\]", r"[{,]\s*['\"]?\$(ne|gt|where|regex)['\"]?\s*:"],
    "Format string attack": [r"(%[nxsp]){3,}|%\d*\$[nsx]"],
    "Buffer overflow attempt": [
        r"([^&=\s])\1{150,}",                               # one character repeated 150+ times
        r"(^|[?&])[^&=]+=[^&]{1500,}",                      # one parameter value over 1,500 characters
    ],
    "CRLF / header injection": [r"\r|\n|%0d|%0a"],
}
_COMPILED = {cat: [re.compile(p) for p in pats] for cat, pats in RULES.items()}


# -----------------------------------------------------------------------------
# check_url()
# Returns {"categories": [...], "matches": [(category, pattern), ...]} for one
# URL (plus optional POST body). An empty list means no rule fired.
# -----------------------------------------------------------------------------
def check_url(url: str, body: str = "") -> dict:
    raw = f"{url or ''}?{body}" if body else (url or "")
    crlf_raw = re.search(r"%0d|%0a", raw.lower()) is not None
    s = normalise(raw)
    s = re.sub(r"^[a-z][a-z0-9+.-]*://[^/?#]*", "", s)   # drop scheme + host: rules look at path and parameters
    matches = []
    for cat, pats in _COMPILED.items():
        target = raw.lower() if cat == "CRLF / header injection" else s
        for p in pats:
            if p.search(target) or (cat == "CRLF / header injection" and crlf_raw):
                matches.append((cat, p.pattern))
                break
    cats = [c for c, _ in matches]
    return {"categories": cats, "matches": matches, "is_attack": bool(cats)}


if __name__ == "__main__":
    for u in ["https://shop.example.com/item?id=5",
              "https://shop.example.com/item?id=5%27%20OR%20%271%27=%271",
              "/login?user=admin'--&pwd=x",
              "/search?q=%3Cscript%3Ealert(1)%3C/script%3E",
              "/download?file=../../etc/passwd",
              "/page?id=1 UNION/**/SELECT username,password FROM users"]:
        print(check_url(u)["categories"], "<-", u)
