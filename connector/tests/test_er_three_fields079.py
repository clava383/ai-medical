from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
source=(root/'er-consult.js').read_text()
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']); page=b.new_page()
 page.set_content('''<table><tr><td>Mock department 1</td><td><a id="NTUHWeb1_NotifyDrRecord_ctl02_SelectButton" href="#">查詢</a></td></tr><tr><td>Mock department 2</td><td><a id="NTUHWeb1_NotifyDrRecord_ctl03_SelectButton" href="#">查詢</a></td></tr></table><textarea id="NTUHWeb1_TextboxReplyContent" readonly>Mock history\n  second line</textarea><textarea id="NTUHWeb1_TextboxDiagnosis" readonly>Mock diagnosis</textarea><textarea id="NTUHWeb1_TextboxSuggestion" readonly>Mock suggestion</textarea><textarea id="other">UNRELATED</textarea>''')
 def call(mode,extra={}):
  return page.evaluate('''({source,args})=>new Function('location',source+';return erConsultDOM')({origin:args[1]})(...args)''',{'source':source,'args':[mode,'https://ehisaw.ntuh.gov.tw','0000001','2026-12-01','09:00:00',extra]})
 lst=call('list');assert lst['ok'] and len(lst['ids'])==2
 extra={'ids':lst['ids'],'id':lst['ids'][0],'signature':lst['signature']}
 assert call('read',extra)=={'ok':True,'text':'Mock history\n  second line','diagnosis':'Mock diagnosis','suggestion':'Mock suggestion'}
 page.locator('#NTUHWeb1_TextboxDiagnosis').evaluate('(e)=>e.value=""');assert call('read',extra)['diagnosis']==''
 page.locator('#NTUHWeb1_TextboxSuggestion').evaluate('(e)=>e.value="MRN: 0000002"');assert call('read',extra)['code']=='er_consult_patient'
 page.locator('#NTUHWeb1_TextboxSuggestion').evaluate('(e)=>e.value="x".repeat(100001)');assert call('read',extra)['code']=='er_consult_suggestion'
 page.locator('#NTUHWeb1_TextboxSuggestion').evaluate('(e)=>e.remove()');assert call('read',extra)['code']=='er_consult_suggestion'
 page.goto('about:blank');page.set_content((root/'er-test.html').read_text().split('<script')[0]);page.evaluate('''()=>{window.chrome={runtime:{sendMessage:async()=>({ok:true,status:'done',stage:'done',entries:[{text:'Mock history',diagnosis:'Mock diagnosis',suggestion:'Mock suggestion'},{text:'Mock history',diagnosis:'Other diagnosis',suggestion:''}]})}};}''');page.add_script_tag(path=str(root/'er-test-preview.js'));page.wait_for_selector('#entries details');assert page.locator('#entries details').count()==2;assert page.locator('#entries h3').all_text_contents()==['照會主旨','照會內容','病情描述','診斷','建議事項']*2;assert '（原欄位空白）' in page.locator('#entries').text_content();assert 'Mock suggestion' in page.locator('#entries').text_content()
 b.close()
 print('PASS three readonly fields, original line breaks, blank, missing, overlimit, mismatch, independent preview labels and multiple reports')
