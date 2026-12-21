from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page();page.goto('about:blank');page.set_content('''<div id="header">Mock (M,50y) 0000001</div><button id="1y">1Y</button><input id="cbstack" type="checkbox"><div id="items"></div><iframe id="iframe1"></iframe>''');page.add_script_tag(path=str(root/'timeline.js'))
 page.evaluate('''()=>{const cases=[['超','2026/11/24_新心臟超音波報告',null],['電',null,'2026/12/03_ECG'],['鏡','2026/11/25_內視鏡','2026/11/26_內視鏡'],['超','2026/02/30_無效日期',null],['電','2026/11/23_2026/11/24',null],['超',null,null],['鏡','<b>2026/11/27</b>_內視鏡',null],['驗','2026/11/23_LAB',null]];for(const [label,tooltip,title] of cases){const el=document.createElement('div');el.className='vis-item vis-box darkblue';const c=document.createElement('span');c.className='vis-item-content';c.textContent=label;el.append(c);if(title)el.title=title;if(tooltip)el['vis-item']={dom:{box:el},getTitle:()=>tooltip};document.getElementById('items').append(el);}}''')
 r=page.evaluate('()=>prepareTimeline(location.origin,"0000001",{year:"2025-12-11",today:"2026-12-11"},true,true)');assert r['ok'],r
 tokens=[x['pdfToken'] for x in r['events'] if x['type']=='PDF'];assert len(tokens)==7 and len(set(tokens))==7,r
 h=page.evaluate('()=>readPDFEventHints(location.origin,"0000001")');assert h=={'ok':True,'hints':[{'token':tokens[i],'date':d} for i,d in [(0,'2026-11-24'),(1,'2026-12-03'),(6,'2026-11-27')]]},h
 for label in ['Mock [禁] (M,50y) 0000001','Mock (M,50y) 0000001［禁］','Mock 【禁】 (M,50y) 0000001']:
  page.evaluate('(s)=>document.getElementById("header").textContent=s',label)
  assert page.evaluate('()=>probeTimeline(location.origin,"0000001")')['ok']
  assert page.evaluate('()=>readPDFEventHints(location.origin,"0000001")')==h
 page.evaluate('()=>document.getElementById("header").textContent="Mock [禁] 限制查閱 (M,50y) 0000001"')
 assert page.evaluate('()=>probeTimeline(location.origin,"0000001")')['code']=='restricted'
 assert page.evaluate('()=>readPDFEventHints(location.origin,"0000001")')['code']=='restricted'
 print('PASS standalone timeline display marker, explicit access restriction retained')
 page.evaluate('()=>document.getElementById("header").textContent="Mock (M,50y) 0000002"');assert page.evaluate('()=>readPDFEventHints(location.origin,"0000001")')['code']=='timeline_patient_mismatch'
 page.evaluate('()=>clearTimelineState()');assert page.locator('[data-clinical-pdf-event-v067]').count()==0
 b.close()
 print('PASS Chromium DOM: actual vis-item tooltip shape, title fallback, invalid/ambiguous/conflicting dates, markup, patient check, marker cleanup')
