from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page();page.goto('about:blank');page.set_content('<div>Mock (M,50y) 0000001</div><button id="1y">1Y</button><input id="cbstack" type="checkbox"><div id="items"></div><iframe id="iframe1"></iframe>');page.add_script_tag(path=str(root/'timeline.js'))
 page.evaluate('''()=>{for(const [label,cls,tooltip,title] of [
 ['外','darkgreen','2026/03/11 Mock surgery<br>手術開始：2026-03-11 09:33:00<br>手術結束：2026-03-11 13:41:00',null],
 ['化','lightgreen','2026/10/06 Mock regimen C9D1~C10D1 C9D1=2026/10/06; C10D1=2026/10/27',null],
 ['外','darkgreen','2026/03/11 Mock surgery<br>手術開始：2026-03-12 23:50:00<br>手術結束：2026-03-13 01:20:00',null],
 ['外','darkgreen','2026/03/11 Mock surgery<br>手術開始：2026-02-30 09:33:00',null],
 ['外','darkgreen','2026/03/11 Mock surgery<br>手術開始：2026-03-11 09:33:00','2026/03/11 手術開始：2026-03-11 10:33:00'],
 ['化','lightgreen','2026/10/06 Mock regimen C9D1=2026/10/06','2026/10/07 Mock regimen'],
 ['外','lightorange','2026/11/24_門診',null],
 ['導','darkgreen','2026/11/24_Mock catheter',null],
 ['電','darkblue','2026/11/24_ECG',null]
 ]){const e=document.createElement('div');e.className='vis-item vis-box '+cls;const c=document.createElement('span');c.className='vis-item-content';c.textContent=label;e.append(c);e['vis-item']={dom:{box:e},getTitle:()=>tooltip};if(title)e.title=title;document.getElementById('items').append(e);}}''')
 r=page.evaluate('()=>prepareTimeline(location.origin,"0000001",{year:"2025-12-11",today:"2026-12-11"},true,true)');assert r['ok'],r
 h=page.evaluate('()=>readPDFEventHints(location.origin,"0000001",true)');assert h['ok'],h
 dates={x['token']:(x['date'],x.get('time')) for x in h['hints']}
 tokens=page.locator('#items > div').evaluate_all('(els)=>els.map(e=>e.getAttribute("data-clinical-pdf-event-v067"))')
 assert [dates.get(t) for t in tokens]==[('2026-03-11','09:33:00'),('2026-10-06',None),('2026-03-12','23:50:00'),None,None,None,('2026-11-24',None),('2026-11-24',None),('2026-11-24',None)],h
 b.close();print('PASS surgery start vs end, cross-midnight, invalid/conflicting start, chemo repeated and multiple cycle dates, OPD collision and existing PDF dates')
