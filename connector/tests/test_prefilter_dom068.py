from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']); page=b.new_page();page.goto('about:blank');page.set_content('<div>Mock (M,50y) 0000001</div><button id="1y">1Y</button><input id="cbstack" type="checkbox"><div id="items"></div><iframe id="iframe1"></iframe>');page.add_script_tag(path=str(root/'timeline.js'))
 page.evaluate('''()=>{for(const [label,cls,tooltip,title] of [['外','vis-box lightorange','2025/11/01_門診',null],['內','vis-box lightred','2026/11/01_急診',null],['影核','vis-box darkblue','2026/05/01_CT',null],['影核','vis-box darkblue','2026/05/01_CT','2026/11/01'],['驗','vis-box lightviolet','2026/01/01_LAB',null],['病','vis-box darkblue','2025/01/01_病理',null],['外','vis-range lightpink','2025/01/01_住院',null],['電','vis-box darkblue','2026/05/01_ECG',null],['超','vis-box darkblue',null,null]]){const e=document.createElement('div');e.className='vis-item '+cls;const c=document.createElement('span');c.className='vis-item-content';c.textContent=label;e.append(c);if(title)e.title=title;if(tooltip)e['vis-item']={dom:cls.includes('vis-range')?{range:e}:{box:e},getTitle:()=>tooltip};document.getElementById('items').append(e);}}''')
 r=page.evaluate('()=>prepareTimeline(location.origin,"0000001",{year:"2025-12-11",today:"2026-12-11"},true,true)');assert r['ok'] and len(r['events'])==9,r
 h=page.evaluate('()=>readPDFEventHints(location.origin,"0000001",true)');assert h['ok'],h
 dates={x['token']:x['date'] for x in h['hints']};assert len(dates)==7,h
 assert all(e['eventToken'] in dates for e in r['events'] if e['type'] in ['OPD','ER','Admission','Lab','Pathology'])
 assert len([e for e in r['events'] if e['type']=='Imaging' and e['eventToken'] in dates])==1
 page.evaluate('()=>clearTimelineState()');assert page.locator('[data-clinical-pdf-event-v067]').count()==0
 b.close();print('PASS actual DOM: all event markers, tooltip extraction, conflict fallback, cleanup')
