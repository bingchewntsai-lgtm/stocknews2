import calendar
import html
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import feedparser
import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# ================= 設定區 =================
RSS_FEEDS = [
    # --- 國際財經與盤中快訊 ---
    "https://search.cnbc.com/rs/search/combinedcms/view.xml?profile=100003114",  # CNBC 國際頭條
    "https://search.cnbc.com/rs/search/combinedcms/view.xml?profile=10000664",   # CNBC 華爾街與金融
    "https://feeds.content.dowjones.io/public/rss/mw_marketpulse",               # MarketWatch 盤中快訊
    "https://feeds.content.dowjones.io/public/rss/RSSMarketsMain",               # 華爾街日報 (WSJ) 市場焦點

    # --- 科技與半導體供應鏈 ---
    "https://search.cnbc.com/rs/search/combinedcms/view.xml?profile=19854910",   # CNBC 科技專區
    "https://news.google.com/rss/search?q=(TSMC+OR+NVIDIA+OR+semiconductor+OR+%22AI+chip%22)+when:1d&hl=en-US&gl=US&ceid=US:en",  # 半導體與 AI 晶片

    # --- 總體經濟、美債與關稅 ---
    "https://news.google.com/rss/search?q=(%22Federal+Reserve%22+OR+%22Treasury+yield%22+OR+CPI+OR+tariff)+when:1d&hl=en-US&gl=US&ceid=US:en",  # 聯準會、美債、通膨與關稅
]

SCORE_THRESHOLD = 8          # 重要度門檻 (1-10)
MAX_NEWS_AGE_HOURS = 3       # 只抓取幾小時內發布的新聞（超過一律忽略，確保即時性）
MAX_CHECK_PER_RUN = 20       # 每次執行最多送給 AI 評估的新聞則數
MAX_RETRIES = 3              # 遇到伺服器塞車(503/429)時的最大重試次數
RETRY_BASE_DELAY = 3         # 重試基礎等待秒數
STATE_FILE = Path("seen_news.json")
MODEL_NAME = "gemini-3.5-flash-lite"
TW_TZ = timezone(timedelta(hours=8))

# 從環境變數讀取金鑰
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

client = genai.Client(api_key=GEMINI_API_KEY)


# ================= 定義 AI 輸出結構 =================
class NewsEvaluation(BaseModel):
    score: int = Field(description="對全球及台美股市的影響力分數 (1到10的整數)")
    is_duplicate: bool = Field(description="是否與近期已推播過的新聞屬於同一事件")
    title_zh: str = Field(description="新聞標題的繁體中文精準翻譯")
    summary: str = Field(description="用1到2句繁體中文總結核心事件")
    impact: str = Field(description="簡短分析對美股、台股供應鏈或美債殖利率的潛在影響")


# ================= 狀態讀寫 =================
def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    "urls": data.get("urls", []),
                    "recent_titles": data.get("recent_titles", []),
                }
        except json.JSONDecodeError:
            pass
    return {"urls": [], "recent_titles": []}


def save_state(state: dict) -> None:
    state["urls"] = state["urls"][-500:]
    state["recent_titles"] = state["recent_titles"][-20:]
    STATE_FILE.write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ================= 時間解析與抓取 =================
def get_published_dt(entry) -> datetime | None:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed:
        return None
    return datetime.fromtimestamp(calendar.timegm(parsed), tz=timezone.utc)


def fetch_unseen_news(seen_urls: set) -> list[dict]:
    unseen = []
    batch_seen = set(seen_urls)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=MAX_NEWS_AGE_HOURS)
    skipped_old = 0

    for feed_url in RSS_FEEDS:
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries[:15]:
                link = entry.get("link", "").strip()
                if not link or link in batch_seen:
                    continue

                pub_dt = get_published_dt(entry)
                # 沒有發布時間，或超過設定時數的舊聞直接略過
                if not pub_dt or pub_dt < cutoff:
                    skipped_old += 1
                    continue

                unseen.append(
                    {
                        "title": entry.get("title", "").strip(),
                        "summary": entry.get("summary", "").strip(),
                        "link": link,
                        "published_dt": pub_dt,
                    }
                )
                batch_seen.add(link)
        except Exception as e:
            print(f"[警告] 無法讀取 RSS {feed_url}: {e}")

    # 依發布時間由新到舊排序，確保最新突發優先評估
    unseen.sort(key=lambda x: x["published_dt"], reverse=True)
    if skipped_old:
        print(f"已過濾掉 {skipped_old} 則超過 {MAX_NEWS_AGE_HOURS} 小時或無時間戳記的舊新聞。")
    return unseen


def evaluate_news(article: dict, recent_titles: list[str]) -> NewsEvaluation | None:
    recent_context = (
        "\n".join(f"- {t}" for t in recent_titles) if recent_titles else "（無）"
    )

    prompt = f"""
你是一位專業的國際總經與科技股市分析師。請評估以下新聞對全球股市（特別是美股、台股、AI與半導體供應鏈、美債殖利率）的重要性。

【評分標準】
- 9-10 分：突發黑天鵝、重大關稅/出口禁令、聯準會意外利率決議、重磅總經數據(CPI/非農/PCE)大幅偏離預期。
- 7-8 分：科技或半導體巨頭(NVIDIA、TSMC、Apple、Microsoft 等)重大財報/資本支出消息、美債殖利率劇烈波動、大型併購。
- 1-6 分：一般分析師觀點、單一中小型股漲跌、例行盤後回顧、個人理財專欄、無實質影響的市場雜訊。

【近期已推播過的新聞標題】
{recent_context}

如果以下新進新聞與上述近期推播屬於「同一件事的重複報導」，請將 is_duplicate 設為 true。

【待評估新聞】
標題：{article['title']}
摘要：{article['summary'][:500]}
"""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=NewsEvaluation,
                    temperature=0.1,
                ),
            )
            return NewsEvaluation.model_validate_json(response.text)
        except Exception as e:
            err_msg = str(e)
            is_transient = any(
                code in err_msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
            )
            if is_transient and attempt < MAX_RETRIES:
                wait_sec = RETRY_BASE_DELAY * attempt
                print(f"[重試 {attempt}/{MAX_RETRIES}] 伺服器暫時忙碌，等待 {wait_sec} 秒後重試...")
                time.sleep(wait_sec)
            else:
                print(f"[錯誤] Gemini 評估失敗: {e}")
                return None
    return None


def send_telegram(ev: NewsEvaluation, link: str, pub_dt: datetime) -> bool:
    badge = "🔴" if ev.score >= 9 else "🟠"
    pub_str = pub_dt.astimezone(TW_TZ).strftime("%m/%d %H:%M")
    text = (
        f"{badge} <b>【重大度 {ev.score}/10】{html.escape(ev.title_zh)}</b>\n"
        f"🕒 <i>{pub_str}（台灣時間）</i>\n\n"
        f"📌 <b>核心事件：</b>{html.escape(ev.summary)}\n"
        f"📊 <b>市場影響：</b>{html.escape(ev.impact)}\n\n"
        f"🔗 <a href=\"{link}\">閱讀原文</a>"
    )
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        if resp.ok:
            print(f"  ✅ 已推播至 Telegram：{ev.title_zh}")
            return True
        print(f"[錯誤] Telegram 發送失敗: {resp.text}")
        return False
    except Exception as e:
        print(f"[錯誤] Telegram 連線異常: {e}")
        return False


# ================= 主流程 =================
def main():
    state = load_state()
    seen_urls = set(state["urls"])
    unseen_articles = fetch_unseen_news(seen_urls)

    if not unseen_articles:
        print(f"最近 {MAX_NEWS_AGE_HOURS} 小時內沒有新進新聞。")
        return

    print(f"抓到 {len(unseen_articles)} 則即時新新聞，本次最多評估 {MAX_CHECK_PER_RUN} 則。")

    for article in unseen_articles[:MAX_CHECK_PER_RUN]:
        ev = evaluate_news(article, state["recent_titles"])
        if not ev:
            continue

        state["urls"].append(article["link"])
        pub_str = article["published_dt"].astimezone(TW_TZ).strftime("%m/%d %H:%M")
        print(f"[{pub_str} | {ev.score}/10 | 重複:{ev.is_duplicate}] {ev.title_zh}")

        if ev.score >= SCORE_THRESHOLD and not ev.is_duplicate:
            if send_telegram(ev, article["link"], article["published_dt"]):
                state["recent_titles"].append(ev.title_zh)

        time.sleep(1.5)

    save_state(state)


if __name__ == "__main__":
    main()
