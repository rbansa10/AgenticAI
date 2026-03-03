import os
import requests
import time
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse  # ← THIS WAS MISSING
from pathlib import Path
import re
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)  # ← Suppress warnings

def download_law_commission_reports(download_dir="law_reports"):
    Path(download_dir).mkdir(exist_ok=True)
    
    base_url = "https://lawcommissionofindia.nic.in"
    start_url = f"{base_url}/law-commission-reports/"
    
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    })
    session.verify = False
    
    print("📋 Getting main reports page...")
    resp = session.get(start_url, timeout=20)
    resp.raise_for_status()
    
    soup = BeautifulSoup(resp.content, 'html.parser')
    
    # Find the reports table
    table = soup.find('table')
    pdf_count = 0
    
    # Process each row
    rows = table.find_all('tr')[1:]  # Skip header
    for i, row in enumerate(rows):
        cells = row.find_all(['td', 'th'])
        if len(cells) >= 3:
            click_cell = cells[-1]  # Last column
            click_link = click_cell.find('a', string=re.compile(r'Click Here', re.I))
            
            if click_link:
                href = click_link['href']
                report_url = urljoin(base_url, href)
                
                print(f"\n🔍 [{i+1}] {report_url}")
                
                try:
                    resp = session.get(report_url, timeout=20)
                    resp.raise_for_status()
                    report_soup = BeautifulSoup(resp.content, 'html.parser')
                    
                    # Get ALL "Click Here" and PDF links
                    report_links = report_soup.find_all('a', href=True)
                    for link in report_links:
                        href = link['href']
                        text = link.get_text().lower()
                        
                        if 'click here' in text or href.lower().endswith('.pdf'):
                            pdf_url = urljoin(report_url, href)
                            if download_pdf(session, pdf_url, download_dir):
                                pdf_count += 1
                    
                    time.sleep(1)
                    
                except Exception as e:
                    print(f"❌ {e}")
    
    print(f"\n✅ Complete! {pdf_count} PDFs downloaded.")

def download_pdf(session, pdf_url, download_dir):
    parsed = urlparse(pdf_url)
    filename = os.path.basename(parsed.path) or f"report_{int(time.time())}.pdf"
    
    filepath = os.path.join(download_dir, filename)
    if os.path.exists(filepath):
        print("⏭️ Skip duplicate")
        return False
    
    try:
        resp = session.get(pdf_url, timeout=60, stream=True)
        resp.raise_for_status()
        
        with open(filepath, 'wb') as f:
            for chunk in resp.iter_content(8192):
                f.write(chunk)
        
        print(f"📥 {filename}")
        return True
    except Exception as e:
        print(f"❌ {e}")
        return False

if __name__ == "__main__":
    download_law_commission_reports()
