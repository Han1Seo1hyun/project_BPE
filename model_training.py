import re, math, string
from collections import Counter
from urllib.parse import urlparse, parse_qsl

import pandas as pd

IPV4        = re.compile(r'^(?:\d{1,3}\.){3}\d{1,3}$')
HEX_LIKE    = re.compile(r'(?:%[0-9a-fA-F]{2}){3,}')          # URL-encoding 연속
BASE64_LIKE = re.compile(r'(?:[A-Za-z0-9+/]{4}){12,}={0,2}')  # 긴 base64 의심
SUSPICIOUS  = {"login","verify","secure","update","confirm","bank","gift","bonus","free"}
RISKY_TLDS  = {".zip",".top",".icu",".info",".rest",".tk",".xyz",".cf",".gq",".ml"}

def _entropy(s: str) -> float:
    if not s:
        return 0.0
    c = Counter(s)
    n = len(s)
    return -sum((v/n)*math.log2(v/n) for v in c.values())

def _normalize_url(url: str) -> str:
    u = (url or "").strip()
    if not u:
        return ""
    if "://" not in u:
        u = "http://" + u
    return u

def _get_tld(host: str) -> str:
    host = (host or "").lower().strip(".")
    if "." in host:
        return "." + host.split(".")[-1]
    return ""

def extract_features(url: str) -> dict:
    u = _normalize_url(url)
    p = urlparse(u)

    scheme = p.scheme.lower()
    host   = (p.hostname or "").lower()
    path   = (p.path or "")
    query  = (p.query or "")
    full   = u.lower()

    # 기본 길이/구성
    url_length    = len(u)
    host_length   = len(host)
    path_length   = len(path)
    query_length  = len(query)

    # 비율/카운트
    special_count = sum(1 for ch in u if not ch.isalnum())
    special_ratio = special_count / max(1, url_length)

    digit_count   = sum(ch.isdigit() for ch in u)
    digit_ratio   = digit_count / max(1, url_length)

    dot_host      = host.count(".")
    subdomain_cnt = max(0, dot_host - 1)  # ex) a.b.c.com -> subdomain 2

    hyphen_host   = host.count("-")
    at_symbol     = 1 if "@" in u else 0
    dbl_slash_in_path = 1 if "//" in path else 0

    # 파라미터 개수(대략)
    param_cnt = len(parse_qsl(query)) if query else 0
    path_depth = sum(1 for seg in path.split("/") if seg)

    # 의심 패턴
    has_hex    = 1 if HEX_LIKE.search(full) else 0
    has_b64    = 1 if BASE64_LIKE.search(full) else 0

    # 키워드/리스크
    tokens = re.split(r'[/\.\-_?=&]+', (host + path + query).lower())
    token_set = {t for t in tokens if t}
    suspicious_kw_cnt = sum(1 for t in token_set if t in SUSPICIOUS)

    tld = _get_tld(host)
    risky_tld = 1 if tld in RISKY_TLDS else 0

    # 플래그
    is_https   = 1 if scheme == "https" else 0
    has_port   = 1 if p.port is not None else 0
    host_is_ip = 1 if IPV4.match(host or "") else 0

    # 엔트로피(문자 복잡도)
    ent_full = _entropy(host + path + query)
    ent_host = _entropy(host)
    ent_path = _entropy(path)

    return {
        # 길이/구조
        "url_length": url_length,
        "host_length": host_length,
        "path_length": path_length,
        "query_length": query_length,
        "path_depth": path_depth,
        "num_params": param_cnt,

        # 구성 비율/카운트
        "special_char_count": special_count,
        "special_char_ratio": round(special_ratio, 6),
        "digit_count": digit_count,
        "digit_ratio": round(digit_ratio, 6),
        "dot_count_host": dot_host,
        "subdomain_count": subdomain_cnt,
        "hyphen_count_host": hyphen_host,

        # 플래그류
        "has_https": is_https,
        "has_port": has_port,
        "has_at_symbol": at_symbol,
        "double_slash_in_path": dbl_slash_in_path,
        "host_is_ipv4": host_is_ip,

        # 패턴/리스크
        "has_hex_encoded_seq": has_hex,
        "has_base64_like": has_b64,
        "suspicious_kw_count": suspicious_kw_cnt,
        "risky_tld": risky_tld,

        # 엔트로피
        "entropy_full": round(ent_full, 6),
        "entropy_host": round(ent_host, 6),
        "entropy_path": round(ent_path, 6),
    }

def build_feature_frame(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    feats = df["url"].apply(extract_features).apply(pd.Series)

    if "label" in df.columns:
        feats["label"] = df["label"]
    if "phishing_score" in df.columns:
        feats["phishing_score"] = df["phishing_score"]

    return feats

if __name__ == "__main__":
    features_df = build_feature_frame("training_data.csv")
    features_df.to_csv("training_features.csv", index=False)
    print("샘플 5행 ▶")
    print(features_df.head())

    https_rate = features_df["has_https"].mean()
    print(f"데이터셋 내 HTTPS 비율: {https_rate:.3f}")
