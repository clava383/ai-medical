from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page();page.goto('about:blank')
 page.set_content('''<title>Clinical AI Workspace</title><span id="his-v05-approval" data-enabled="1" data-refresh="1"></span><div id="his-current-case"><ul><li><strong>病歷號 MRN:</strong> 0000001</li><li><strong>Case ID:</strong> 11111111-1111-1111-1111-111111111111</li><li><strong>Status:</strong> Active</li></ul></div><div id="his-import-payload"><textarea></textarea></div><div id="his-record-status">Waiting</div><button id="his-apply-records">Apply imported records</button>''')
 page.add_script_tag(path=str(root/'record-import.js'))
 page.evaluate('''()=>{window.id='11111111-1111-1111-1111-111111111111';window.clicks=0;document.querySelector('#his-apply-records').onclick=()=>{clicks++;document.querySelector('#his-import-payload textarea').value='';document.getElementById('his-record-status').textContent='Portal Import Status｜已匯入：最新重新擷取資料';};}''')
 probe=lambda:page.evaluate('()=>workspaceImportTarget(location.origin,null,null,null,0,"refresh-probe",true)')
 assert probe()=={'ok':True,'caseId':'11111111-1111-1111-1111-111111111111','mrn':'0000001'}
 run=lambda mrn='0000001',raw=None,mode='stage': page.evaluate('([m,r,a])=>workspaceImportTarget(location.origin,m,id,r,0,a,true)',[mrn,raw,mode])
 assert run()['ok'];assert run('0000002')['code']=='import_case';assert run(raw='mock JSON')['ok'];assert run(raw='different')['code']=='import_existing'
 page.evaluate("document.querySelector('#his-current-case li:nth-child(2)').lastChild.textContent=' 22222222-2222-2222-2222-222222222222'");assert run(raw='mock JSON',mode='apply')['code']=='import_case';assert page.evaluate('clicks')==0
 page.evaluate("document.querySelector('#his-current-case li:nth-child(2)').lastChild.textContent=' 11111111-1111-1111-1111-111111111111'");assert run(raw='mock JSON',mode='apply')['submitted'];assert run(mode='verify')['applied'];assert page.evaluate('clicks')==1
 page.evaluate("document.querySelector('#his-current-case li:nth-child(3)').lastChild.textContent=' Discharged'");assert probe()['code']=='import_case'
 page.evaluate("document.querySelector('#his-current-case li:nth-child(3)').lastChild.textContent=' Active';document.getElementById('his-v05-approval').dataset.refresh='0'");assert probe()['code']=='import_refresh_version'
 b.close();print('PASS existing Case refresh without creation receipt, MRN/Case switching, archived case, old version, draft protection and explicit apply')
