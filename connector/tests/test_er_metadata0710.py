from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
source=(root/'er-consult.js').read_text()
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page()
 page.set_content('''<table><tr><td><a id="NTUHWeb1_NotifyDrRecord_ctl02_SelectButton" href="#">查詢</a></td></tr></table>
 <span id="NTUHWeb1_lblViewNOTResult">急診一般照會<br>序號：1001, 開立者：測試甲<br>照會申請時間：2026/11/30 17:37<br>預計照會時間：2026/11/30 17:38<br>醫師訪視時間：2026/11/30 17:56<br>最新回覆更新時間：2026/12/01 08:24<br><br>被照會者: 外科部(神經外科急診、緊急照會), R測試乙/VS測試丙<br>最近異動無發送簡訊紀錄</span>
 <span id="NTUHWeb1_lblPreviousReply">***以下為回覆內容***<br>上次回覆者: 測試丙(000000)回覆時間: 2026/12/01 08:23使用電腦: 192.0.2.1<br></span>
 <textarea id="NTUHWeb1_TextboxReplyContent" readonly>Mock history</textarea><textarea id="NTUHWeb1_TextboxDiagnosis" readonly>Mock diagnosis</textarea><textarea id="NTUHWeb1_TextboxSuggestion" readonly>Mock suggestion</textarea>''')
 def call(mode,extra={}):
  return page.evaluate('''({source,args})=>new Function('location',source+';return erConsultDOM')({origin:args[1]})(...args)''',{'source':source,'args':[mode,'https://ehisaw.ntuh.gov.tw','0000001','2026-11-30','09:00:00',extra]})
 lst=call('list');extra={'ids':lst['ids'],'id':lst['ids'][0],'signature':lst['signature']}
 r=call('read',extra);assert r['department']=='外科部(神經外科急診、緊急照會)',r;assert r['requestTime']=='2026-11-30 17:37';assert r['replyTime']=='2026-12-01 08:23';assert r['replyTimeSource']=='reply';assert r['serial']=='1001';assert '測試' not in str(r) and '192.0.2.1' not in str(r)
 page.locator('#NTUHWeb1_lblPreviousReply').evaluate('(e)=>e.innerText=""');r2=call('read',extra);assert r2['replyTime']=='2026-12-01 08:24' and r2['replyTimeSource']=='latestUpdate'
 page.locator('#NTUHWeb1_lblViewNOTResult').evaluate('e=>e.innerText="序號: 1002\\n被照會者: 神經部, 測試甲\\n照會申請時間: 2026/02/30 17:37"');r3=call('read',extra);assert r3['requestTime']=='' and r3['replyTime']=='' and r3['department']=='神經部'
 assert page.evaluate('''({source,a,b})=>new Function(source+';return erConsultSame')()(a,b)''',{'source':source,'a':r,'b':r2});assert not page.evaluate('''({source,a,b})=>new Function(source+';return erConsultSame')()(a,b)''',{'source':source,'a':r,'b':r3})
 page.goto('about:blank');page.set_content((root/'er-test.html').read_text().split('<script')[0]);page.evaluate('''entries=>{window.chrome={runtime:{sendMessage:async()=>({ok:true,status:'done',stage:'done',entries})}};}''',[r,r3]);page.add_script_tag(path=str(root/'er-test-preview.js'));page.wait_for_selector('#entries details');assert page.locator('#entries details').count()==2;out=page.locator('#entries').text_content();assert '照會 外科部(神經外科急診、緊急照會)' in out and '照會時間：2026-11-30 17:37' in out and '回覆時間：2026-12-01 08:23' in out and '回覆時間：未確認／未提供' in out
 b.close();print('PASS metadata labels, valid dates, fallback, missing dates, serial duplicate check, multi-report preview')
