from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);pg=b.new_page(viewport={'width':1440,'height':1000});pg.goto('about:blank');pg.set_content((root/'tests/monitor082_fixture.html').read_text());pg.add_script_tag(path=str(root/'record-import.js'))
 assert pg.locator('#his-bridge-transport').evaluate("e=>getComputedStyle(e).clipPath")!='none'
 assert pg.locator('#his-import-payload textarea').evaluate('e=>e.getClientRects().length')>0
 assert pg.locator('#his-apply-records').evaluate('e=>e.getClientRects().length')>0
 probe=pg.evaluate('()=>workspaceImportTarget(location.origin,null,null,null,0,"refresh-probe",true)');assert probe['ok'],probe
 pg.evaluate('''()=>{window.mockStatus={ok:true,status:'running',stage:'逐筆讀取病歷及檢查報告；請勿操作 Portal 時間軸',total:11,done:6,errors:[{index:4,type:'PDF',code:'pdf_engine_missing'}],counts:{OPD:5,PDF:6},read:{OPD:3,PDF:3},skipped:{OPD:2},raw:{OPD:7,PDF:6},accepted:{},outside:{},examResults:{},examOutside:{},unknown:{},hintKnown:{},protectedDates:{}};window.chrome={runtime:{sendMessage:async msg=>msg.type==='workspace:retrieval-status'?(msg.mrn==='0000001'?window.mockStatus:{ok:true,status:'idle'}):{ok:true}}};}''')
 pg.add_script_tag(path=str(root/'workspace-status.js'));pg.evaluate('()=>clinicalStatus082.start()');pg.wait_for_function("document.getElementById('his-monitor-status').textContent.includes('6 / 11')");assert pg.locator('#his-monitor-progress').evaluate('e=>[e.value,e.max]')==[6,11];assert 'PDF.js' in pg.locator('#his-monitor-errors').text_content();assert pg.locator('#his-monitor-issues').evaluate('e=>e.open')
 pg.evaluate("()=>{mockStatus={...mockStatus,status:'partial',stage:'擷取停止',done:7,importOutcome:'import_unconfirmed',importSubmitted:true}}")
 pg.wait_for_function("document.getElementById('his-monitor-import').textContent.includes('結果未確認')");assert '4 筆尚未處理' in pg.locator('#his-monitor-errors').text_content();pg.get_by_role('button',name='進階除錯',exact=True).click();assert pg.locator('#his-bridge-transport').evaluate("e=>getComputedStyle(e).clipPath")=='none';pg.get_by_role('button',name='關閉進階除錯').click()
 pg.evaluate("()=>{document.querySelector('#his-current-case li').lastChild.textContent=' 0000002'}");pg.wait_for_function("document.getElementById('his-monitor-status').textContent==='等待開始擷取。'");assert not pg.locator('#his-monitor-errors').text_content()
 pg.evaluate("()=>{document.querySelector('#his-current-case li').lastChild.textContent=' 0000001'}");pg.wait_for_function("document.getElementById('his-monitor-status').textContent.includes('7 / 11')")
 pg.evaluate("()=>{mockStatus={ok:true,status:'idle'}}");pg.wait_for_function("document.getElementById('his-monitor-status').textContent.includes('已失效')")
 # Mock native callback verifies CSS clipping doesn't break staging and click.
 pg.evaluate("()=>{window.clicks=0;document.getElementById('his-apply-records').onclick=()=>{clicks++;document.querySelector('#his-import-payload textarea').value='';document.getElementById('his-record-status').textContent='Portal Import Status｜已匯入：mock';}}")
 args=['0000001','11111111-1111-1111-1111-111111111111','synthetic payload'];stage=pg.evaluate('([mrn,id,p])=>workspaceImportTarget(location.origin,mrn,id,p,0,"stage",true)',args);assert stage['ok'],stage
 apply=pg.evaluate('([mrn,id,p])=>workspaceImportTarget(location.origin,mrn,id,p,0,"apply",true)',args);assert apply['ok'],apply
 assert pg.evaluate('clicks')==1;assert pg.evaluate('([mrn,id])=>workspaceImportTarget(location.origin,mrn,id,null,0,"verify",true)',args[:2])['applied'];b.close()
 print('PASS mock browser monitor: progress, errors, partial, unconfirmed, case switch, expired preview, debug visibility, clipped transport and synthetic click')
