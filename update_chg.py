import json
import os
import time
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf

JST = timezone(timedelta(hours=9))

# マイ銘柄（34銘柄・材料単位で細分化）
MY_ITEMS = [
    ("8035", "東京エレクトロン", "半導体装置・検査", "製造装置"),
    ("6857", "アドバンテスト", "半導体装置・検査", "テスター"),
    ("6146", "ディスコ", "半導体装置・検査", "切断装置"),
    ("6920", "レーザーテック", "半導体装置・検査", "検査装置"),
    ("285A", "キオクシア", "メモリ", "NAND"),
    ("6501", "日立製作所", "総合電機・AV", "重電/IT"),
    ("6758", "ソニーG", "総合電機・AV", "センサー/AV"),
    ("186A", "アストロスケール", "宇宙", "デブリ除去"),
    ("9348", "ispace", "宇宙", "月面探査"),
    ("5595", "QPS研究所", "宇宙", "SAR衛星"),
    ("290A", "Synspective", "宇宙", "SAR衛星"),
    ("7011", "三菱重工業", "防衛・航空", "ロケット/防衛"),
    ("7013", "IHI", "防衛・航空", "航空エンジン"),
    ("9201", "日本航空", "空運", "航空"),
    ("9202", "ANAHD", "空運", "航空"),
    ("7203", "トヨタ自動車", "自動車", "完成車"),
    ("7201", "日産自動車", "自動車", "完成車"),
    ("7270", "SUBARU", "自動車", "完成車"),
    ("7261", "マツダ", "自動車", "完成車"),
    ("9984", "ソフトバンクG", "通信・IT", "投資/通信"),
    ("9433", "KDDI", "通信・IT", "通信"),
    ("7974", "任天堂", "ゲーム・エンタメ", "ゲーム機/IP"),
    ("9766", "コナミG", "ゲーム・エンタメ", "ゲーム"),
    ("2160", "ジーエヌアイG", "バイオ創薬", "創薬"),
    ("4588", "オンコリス", "バイオ創薬", "創薬"),
    ("4519", "中外製薬", "製薬", "大手製薬"),
    ("4503", "アステラス製薬", "製薬", "大手製薬"),
    ("4502", "武田薬品工業", "製薬", "大手製薬"),
    ("4661", "オリエンタルランド", "テーマパーク", "TDR"),
    ("8136", "サンリオ", "キャラ・IP", "IP"),
    ("6098", "リクルートHD", "人材", "求人/情報"),
    ("8801", "三井不動産", "不動産", "デベロッパー"),
    ("8802", "三菱地所", "不動産", "デベロッパー"),
    ("1928", "積水ハウス", "住宅", "ハウスメーカー"),
]

# TOPIX側でも優先的にチャート生成したい追加コード（必要に応じて追記）
EXTRA_CHART_CODES = ["9278", "8281"]


def norm_code(c):
    return str(c or "").replace(".T", "").replace(".t", "").strip().upper()


def load_csv_if_exists(path):
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path, dtype=str).fillna("")
    items = []
    for _, r in df.iterrows():
        code = norm_code(r.get("code", ""))
        if not code:
            continue
        items.append((
            code,
            str(r.get("name", code)).strip(),
            str(r.get("sector", "その他")).strip(),
            str(r.get("tag", "")).strip(),
        ))
    return items


def to_sectors(items):
    order = []
    bucket = {}
    for code, name, sector, tag in items:
        if sector not in bucket:
            bucket[sector] = []
            order.append(sector)
        bucket[sector].append([code, name, tag])
    return [{"name": s, "items": bucket[s]} for s in order]


def _extract_ohlc(df, ticker, total_tickers):
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = set(df.columns.get_level_values(0))
        lvl1 = set(df.columns.get_level_values(1))
        if ticker in lvl0:
            sub = df[ticker]
        elif ticker in lvl1:
            sub = df.xs(ticker, level=1, axis=1)
        else:
            return None
    else:
        sub = df if total_tickers == 1 else None
    if sub is None or sub.empty:
        return None
    if not all(col in sub.columns for col in ["Open", "High", "Low", "Close"]):
        return None
    return sub[["Open", "High", "Low", "Close"]].dropna()


def fetch_rates_and_prices_batch(codes, chunk_size=100):
    rates = {}
    prices = {}
    unique_codes = sorted({norm_code(c) for c in codes if norm_code(c)})
    for i in range(0, len(unique_codes), chunk_size):
        chunk = unique_codes[i:i + chunk_size]
        tickers = [f"{c}.T" for c in chunk]
        try:
            df = yf.download(
                tickers,
                period="5d",
                auto_adjust=False,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if df is None or df.empty:
                continue
            for c, t in zip(chunk, tickers):
                try:
                    sub_ohlc = _extract_ohlc(df, t, len(tickers))
                    if sub_ohlc is None or sub_ohlc.empty:
                        continue
                    sub = sub_ohlc["Close"].dropna()
                    if len(sub) >= 1:
                        last_c = float(sub.iloc[-1])
                        if last_c > 0:
                            prices[c] = round(last_c, 2)
                    if len(sub) >= 2:
                        prev_c = float(sub.iloc[-2])
                        last_c = float(sub.iloc[-1])
                        if prev_c != 0:
                            pct = round((last_c - prev_c) / prev_c * 100, 2)
                            if abs(pct) <= 100:
                                rates[c] = pct
                except Exception:
                    pass
        except Exception as e:
            print(f"batch error {i}: {e}")
    return rates, prices


def _build_payload(sub):
    def pack(frame, limit):
        rows = []
        for ts, r in frame.tail(limit).iterrows():
            dt = pd.Timestamp(ts).strftime("%Y-%m-%d")
            rows.append({
                "time": dt,
                "open": round(float(r["Open"]), 2),
                "high": round(float(r["High"]), 2),
                "low": round(float(r["Low"]), 2),
                "close": round(float(r["Close"]), 2),
            })
        return rows

    w_df = sub.resample("W-FRI").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()
    m_df = sub.resample("ME").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()

    payload = {
        "1d": pack(sub, 120),
        "1w": pack(w_df, 104),
        "1M": pack(m_df, 60),
    }
    return payload if payload["1d"] else None


def export_charts_json(codes, out_dir="charts"):
    os.makedirs(out_dir, exist_ok=True)
    unique_codes = sorted({norm_code(c) for c in codes if norm_code(c)})
    chunk_size = 30
    written = 0
    missing = []

    for i in range(0, len(unique_codes), chunk_size):
        chunk = unique_codes[i:i + chunk_size]
        tickers = [f"{c}.T" for c in chunk]
        try:
            df = yf.download(
                tickers,
                period="2y",
                interval="1d",
                auto_adjust=False,
                group_by="ticker",
                threads=False,
                progress=False,
            )
        except Exception as e:
            print(f"chart batch error {i}: {e}")
            missing.extend(chunk)
            continue

        for c, t in zip(chunk, tickers):
            try:
                sub = _extract_ohlc(df, t, len(tickers))
                payload = _build_payload(sub) if sub is not None and not sub.empty else None
                if not payload:
                    missing.append(c)
                    continue
                with open(os.path.join(out_dir, f"{c}.json"), "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
                written += 1
            except Exception:
                missing.append(c)

    # 取りこぼし銘柄を単体フォールバックで再取得
    recovered = 0
    still_missing = []
    for c in sorted(set(missing)):
        try:
            single = yf.download(
                f"{c}.T",
                period="2y",
                interval="1d",
                auto_adjust=False,
                progress=False,
            )
            sub = _extract_ohlc(single, f"{c}.T", 1)
            payload = _build_payload(sub) if sub is not None and not sub.empty else None
            if payload:
                with open(os.path.join(out_dir, f"{c}.json"), "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
                written += 1
                recovered += 1
            else:
                still_missing.append(c)
            time.sleep(0.15)
        except Exception:
            still_missing.append(c)

    print(f"charts exported: {written} (recovered: {recovered}), missing: {len(still_missing)}")
    if still_missing:
        print("missing sample:", still_missing[:20])


def main():
    nk225_items = load_csv_if_exists("nikkei225.csv")
    topix_items = load_csv_if_exists("topix
