from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']); page=b.new_page();page.goto('about:blank')
 page.set_content('<title>Clinical AI Workspace</title><div>Mock (M,50y) 0000001</div><button id="1y">1Y</button><button id="2y">2Y</button><button id="4y">4Y</button><input id="cbstack" type="checkbox"><div id="items"></div><iframe id="iframe1"></iframe><span id="his-retrieval-config" data-state="ready" data-version="1"></span>')
 page.add_script_tag(path=str(root/'timeline.js'));page.add_script_tag(path=str(root/'workspace.js'))
 page.evaluate('''()=>{window.chosen=[];for(const id of ['1y','2y','4y'])document.getElementById(id).onclick=()=>chosen.push(id);for(const [label,cls] of [['外','lightorange'],['外','darkgreen'],['導','darkgreen'],['放','lightgreen'],['化','lightgreen'],['驗','lightviolet'],['影核','darkblue'],['超','darkblue'],['電','darkblue'],['鏡','darkblue'],['病','darkblue']]){const e=document.createElement('div');e.className='vis-item vis-box '+cls;const c=document.createElement('span');c.className='vis-item-content';c.textContent=label;e.append(c);document.getElementById('items').append(e);}document.getElementById('his-retrieval-config').dataset.settings=JSON.stringify({ER:'OFF'});}''')
 assert page.evaluate('()=>readRetrievalSettings080(location.origin)').get('settings')=={'ER':'OFF'}
 r=page.evaluate('()=>prepareTimeline(location.origin,"0000001",{view:"4Y"},true,true)');assert r['ok'],r
 assert page.evaluate('()=>chosen')==['4y'];assert page.locator('#cbstack').is_checked()
 assert sorted(e['category'] for e in r['events'] if 'category' in e)==['Catheterization','EKG','Endoscopy','Imaging','Oncology','Oncology','Surgery'];assert r['raw']['OPD']==1
 b.close();print('PASS real Chromium DOM: 4Y control, Stack, all report categories, OPD 外 not surgery, settings marker read')
