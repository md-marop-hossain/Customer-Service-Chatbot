import csv, json, time, requests, os

API = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")
APIKEY = os.getenv("RAG_API_KEY", "")
CID = os.getenv("COLLECTION_ID", "default")

headers = {"X-API-Key": APIKEY} if APIKEY else {}

def pages_from_answer(ans: str):
    import re
    return sorted(set(int(p) for p in re.findall(r"\(Page\s*(\d+)\)", ans)))

gold = []
with open("eval/qa.csv", newline="", encoding="utf-8") as f:
    r = csv.DictReader(f)
    for row in r:
        gold.append(row)

ok = 0
for row in gold:
    q = row["question"]
    payload = {"question": q, "session_id": "eval", "collection_id": CID}
    t0 = time.time()
    res = requests.post(f"{API}/chat", json=payload, headers=headers, timeout=120)
    lat = round((time.time() - t0)*1000, 1)
    if res.status_code != 200:
        print("ERR", q)
        continue
    data = res.json()
    ans = data.get("answer","")
    used = pages_from_answer(ans)
    target = [int(x) for x in row["acceptable_pages"].split(";") if x]
    attrib_ok = any(p in target for p in used) if target else True
    ok += 1 if attrib_ok else 0
    print(json.dumps({"q": q, "attrib": attrib_ok, "lat_ms": lat, "pages": used, "target": target}))
print(f"Attribution OK: {ok}/{len(gold)}")