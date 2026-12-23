"""
Importa titulares históricos de FNSPID (https://huggingface.co/datasets/Zihan1004/FNSPID,
licencia CC BY-NC 4.0: solo uso no comercial) a data/registro.db.

Los archivos suman 29 GB, pero están ordenados por ticker: se localiza cada activo por
bisección y se lee solo su tramo. Se guardan titular, enlace y fecha, no los artículos.

Uso: python -m scripts.import_news [TICKER ...]
"""
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import httpx

from src.news_db import connect, save_news
from src.sentiment_model import load_sentiment_model

TICKERS = "KO JNJ PEP PG WMT MCD KMB DUK CL SO ED GIS HSY VZ ABT CPB SYY CLX SPY NVDA".split()
BASE = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/"
# Nombre: (prefijo de fila, final del tramo ordenado, precisión de la bisección en bytes)
FILES = {
    "All_external.csv": ("", 338_000_000, 50_000),
    "nasdaq_exteral_data.csv": (r"[\d.]*,", 17_200_000_000, 1_000_000),
}
CHUNK = 8_000_000
client = httpx.Client(follow_redirects=True, timeout=60)


def row_pattern(prefix):
    field = r'("(?:[^"]|"")*"|[^,\n]*)'
    return re.compile(rf"^{prefix}(\d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d) UTC,{field},([A-Z.\-]+),(https?:[^,\s]+),{field},", re.M)


def read(name, start, size):
    for attempt in range(5):
        try:
            r = client.get(BASE + name, headers={"Range": f"bytes={start}-{start + size - 1}"})
            if r.status_code == 206:
                return r.content
        except httpx.HTTPError:
            pass
        time.sleep(2**attempt)
    raise RuntimeError(f"No se pudo leer {name} en la posición {start}")


def ticker_at(name, pattern, position):
    for size in (40_000, 600_000):
        match = pattern.search(read(name, position, size).decode("utf-8", "replace"))
        if match:
            return match.group(3)
    return None


def boundary(name, pattern, end, precision, is_after):
    low, high = 0, end
    while high - low > precision:
        middle = (low + high) // 2
        found = ticker_at(name, pattern, middle)
        if found is not None and is_after(found):
            high = middle
        else:
            low = middle
    return low, high


def publication_day(raw, name):
    """
    La fecha es lo único fiable: casi ninguna fila tiene hora y, en las de Benzinga que la tienen,
    el desfase con Nueva York se restó en vez de sumarse. Ante la duda se elige el día posterior,
    para no dar nunca una noticia por conocida antes de tiempo.
    """
    moment = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")
    if moment.time() == datetime.min.time():
        return moment.date()
    if name == "All_external.csv":
        return (moment + timedelta(hours=5)).date()
    return (moment + timedelta(days=1)).date()


def unquote(text):
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] == '"':
        text = text[1:-1].replace('""', '"')
    return text.strip().strip('"').strip()


def fetch(name, ticker):
    prefix, end, precision = FILES[name]
    pattern = row_pattern(prefix)
    start = boundary(name, pattern, end, precision, lambda t: t >= ticker)[0]
    stop = boundary(name, pattern, end, precision, lambda t: t > ticker)[1] + precision
    with ThreadPoolExecutor(4) as pool:
        parts = pool.map(lambda p: read(name, p, min(CHUNK, stop - p)), range(start, stop, CHUNK))
        text = b"".join(parts).decode("utf-8", "replace")
    return [
        {"title": unquote(m[2]), "url": m[4], "source": unquote(m[5]) or ("Benzinga" if "benzinga" in m[4] else "Nasdaq"),
         "published_at": publication_day(m[1], name).isoformat()}
        for m in pattern.finditer(text) if m[3] == ticker
    ]


def main(tickers):
    model = load_sentiment_model()
    jobs = [(name, ticker) for ticker in tickers for name in FILES]
    with ThreadPoolExecutor(3) as pool:
        for (name, ticker), rows in zip(jobs, pool.map(lambda job: fetch(*job), jobs)):
            with connect() as db:
                new = save_news(db, ticker, rows, model, "fnspid", date_only=True)
            days = [r["published_at"] for r in rows]
            print(ticker, name[:6], len(rows), "filas,", new, "nuevas", min(days, default=""), max(days, default=""), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or TICKERS)
