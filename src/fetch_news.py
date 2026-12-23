from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

COLUMNS = ["datetime", "title", "source", "link", "clean_title"]


def _parse_item(item):
    """Normaliza una noticia de yfinance (formato actual anidado o el antiguo plano)."""
    content = item.get("content")
    if content:
        published = pd.to_datetime(content.get("pubDate"), utc=True, errors="coerce")
        url = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
        source = (content.get("provider") or {}).get("displayName")
        title, link = content.get("title"), url.get("url")
    else:
        published = pd.to_datetime(item.get("providerPublishTime"), unit="s", utc=True, errors="coerce")
        source, title, link = item.get("publisher"), item.get("title"), item.get("link")

    if not title or published is None or pd.isna(published):
        return None
    return {
        "datetime": published,
        "title": title,
        "source": source or "Yahoo",
        "link": link or "",
        "clean_title": title,
    }


def _as_utc(value):
    # Las fechas sin zona horaria se interpretan como hora local.
    return pd.Timestamp(value.astimezone(timezone.utc))


def fetch_news_by_daterange(topic, start_date, end_date):
    """
    Noticias recientes del ticker que encabeza `topic` ("KO stock" -> "KO").
    Yahoo solo ofrece las últimas noticias: no sirve para reconstruir el histórico.
    """
    ticker = topic.split()[0].upper()
    items = yf.Ticker(ticker).get_news(count=100) or []
    start, end = _as_utc(start_date), _as_utc(end_date)
    rows = [row for row in map(_parse_item, items) if row and start <= row["datetime"] <= end]
    return pd.DataFrame(rows, columns=COLUMNS)


def fetch_historical_news(topic, days_back=30):
    """Wrapper por compatibilidad. yfinance solo ofrece noticias recientes limitadas."""
    end_date = datetime.now()
    return fetch_news_by_daterange(topic, end_date - timedelta(days=days_back), end_date)


if __name__ == "__main__":
    print(fetch_historical_news("KO stock", 5))
