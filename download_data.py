import requests
import os

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/114.0.0.0 Safari/537.36"
}

def download_questionary_pages(start_qid=1, end_qid=1000, output_dir='HTML files'):
    os.makedirs(output_dir, exist_ok=True)

    for qid in range(start_qid, end_qid + 1):
        url = f"https://daf-yomi.com/Questionary.aspx?qid={qid}"
        output_path = os.path.join(output_dir, f"Questionary_{qid}.html")

        print(f"🌐 Trying qid={qid}...")

        try:
            res = requests.get(url, headers=HEADERS)
            res.encoding = 'utf-8'

            if res.status_code == 200 and "arrQ[countQ++]" in res.text:
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(res.text)
                print(f"✅ Saved: {output_path}")
            else:
                print(f"⏭️ Skipped qid={qid} (status {res.status_code}, no questions)")

        except Exception as e:
            print(f"❌ Error for qid={qid}: {e}")

if __name__ == "__main__":
    download_questionary_pages(1000, 1300)
