from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
source=(root/'er-consult.js').read_text()
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page()
 page.set_content('''<table><tr><td><a id="NTUHWeb1_NotifyDrRecord_ctl02_SelectButton" href="#">查詢</a></td></tr></table>
 <input id="NTUHWeb1_TextboxMainPurpose" type="text" readonly value="For synthetic symptom">
 <textarea id="NTUHWeb1_TextboxDescription" readonly>Line 1 &lt; Lab&gt;\n  Line 2</textarea>
 <textarea id="NTUHWeb1_TextboxReplyContent" readonly>Mock history</textarea><textarea id="NTUHWeb1_TextboxDiagnosis" readonly>Mock diagnosis</textarea><textarea id="NTUHWeb1_TextboxSuggestion" readonly>Mock suggestion</textarea>''')
 def call(mode,extra={}):
  return page.evaluate('''({source,args})=>new Function('location',source+';return erConsultDOM')({origin:args[1]})(...args)''',{'source':source,'args':[mode,'https://ehisaw.ntuh.gov.tw','0000001','2026-11-30','09:00:00',extra]})
 lst=call('list');extra={'ids':lst['ids'],'id':lst['ids'][0],'signature':lst['signature']}
 r=call('read',extra);assert r['purpose']=='For synthetic symptom' and r['description']=='Line 1 < Lab>\n  Line 2';assert r['diagnosis']=='Mock diagnosis'
 entry=page.evaluate('''({source,r})=>new Function(source+';return erConsultEntry')()(r)''',{'source':source,'r':r});assert entry['purpose']==r['purpose'] and entry['description']==r['description']
 purpose=page.locator('#NTUHWeb1_TextboxMainPurpose');desc=page.locator('#NTUHWeb1_TextboxDescription')
 purpose.evaluate('e=>e.value=""');assert call('read',extra)['purpose']==''
 purpose.evaluate('e=>e.value="MRN: 0000002"');assert call('read',extra)['code']=='er_consult_patient'
 purpose.evaluate('e=>e.value="ok"');desc.evaluate('e=>e.value="x".repeat(99999)');assert call('read',extra)['code']=='er_consult_size'
 desc.evaluate('e=>{e.value="ok";e.readOnly=false}');assert call('read',extra)['code']=='er_consult_description'
 desc.evaluate('e=>e.remove()');assert 'description' not in call('read',extra)
 page.goto('about:blank');page.set_content((root/'er-test.html').read_text().split('<script')[0]);page.evaluate('''entries=>{window.chrome={runtime:{sendMessage:async()=>({ok:true,status:'done',stage:'done',entries})}};}''',[entry,{**entry,'purpose':'','description':None}]);page.add_script_tag(path=str(root/'er-test-preview.js'));page.wait_for_selector('#entries details');assert page.locator('#entries details').count()==2
 assert page.locator('#entries h3').all_text_contents()==['照會主旨','照會內容','病情描述','診斷','建議事項']*2
 assert page.locator('#entries pre').all_text_contents()[:2]==[r['purpose'],r['description']]
 assert page.locator('#entries pre').all_text_contents()[5:7]==['（原欄位空白）','（未取得此欄位）']
 b.close();print('PASS request input, textarea, exact text, entry mapping, missing/empty, readonly, MRN, total limit and five-field preview')
