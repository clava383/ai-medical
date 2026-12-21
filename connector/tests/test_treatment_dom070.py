from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page();page.goto('about:blank')
 page.set_content('<div>Mock (M,50y) 0000001</div><button id="1y">1Y</button><input id="cbstack" type="checkbox"><div id="items"></div><iframe id="iframe1"></iframe>');page.add_script_tag(path=str(root/'timeline.js'))
 page.evaluate('''()=>{for(const [label,cls] of [['外','lightorange'],['外','darkgreen'],['放','lightgreen'],['導','darkgreen'],['化','lightgreen'],['電','darkblue']]){const e=document.createElement('div');e.className='vis-item vis-box '+cls;const c=document.createElement('span');c.className='vis-item-content';c.textContent=label;e.append(c);e['vis-item']={dom:{box:e},getTitle:()=> '2026/11/24_Mock'};document.getElementById('items').append(e);}}''')
 r=page.evaluate('()=>prepareTimeline(location.origin,"0000001",{year:"2025-12-11",today:"2026-12-11"},true,true)');assert r['ok'] and r['raw']['Treatment']==4 and r['raw']['OPD']==1 and r['raw']['PDF']==1,r
 h=page.evaluate('()=>readPDFEventHints(location.origin,"0000001",true)');assert len(h['hints'])==6,h
 assert all(e.get('pdfToken') for e in r['events'] if e['type']=='Treatment')
 page.set_content((root/'preview.html').read_text().split('<script')[0]);page.evaluate('''()=>{window.r={ok:true,status:'done',stage:'done',done:2,total:2,errors:[],records:[],examinations:[{type:'Treatment',date:'2026-11-24',key:'auto-1',sections:[{label:'外｜Mock operation',text:'LOCAL TREATMENT TEXT'}]},{type:'Lab',date:'2026-12-02',sections:[{label:'Lab',text:'Mock Lab'}]}]};window.chrome={runtime:{sendMessage:async()=>r}};}''');page.add_script_tag(path=str(root/'record-map.js'));page.add_script_tag(path=str(root/'preview.js'));page.wait_for_selector('#treatments > details');assert page.locator('#treatments details[open]').count()==0;assert 'LOCAL TREATMENT TEXT' in page.locator('#mapped-records').text_content();page.locator('#treatments > details > summary').click();page.locator('#treatments details details > summary').click();assert page.get_by_text('LOCAL TREATMENT TEXT',exact=True).is_visible();b.close()
 print('PASS treatment event DOM, OPD label collision, tooltip binding, collapsed treatment preview and mapping')
