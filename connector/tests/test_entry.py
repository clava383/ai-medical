from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
 page=b.new_page()
 page.set_content('''<table><tr><th>病</th><th>入</th><th>操作</th></tr>
 <tr><td>0000001</td><td>2026/11/20</td><td><a id="NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_ctl02_LinkEMRTimeLine" title="EMR時間軸" href="javascript:__doPostBack('NTUHWeb1$QueryInPatientPersonAccountControl1$DataGridAccountList$ctl02$LinkEMRTimeLine','')">時</a></td></tr>
 <tr><td>0000001</td><td>2026/02/28</td><td><a id="NTUHWeb1_QueryInPatientPersonAccountControl1_DataGridAccountList_ctl03_LinkEMRTimeLine" title="EMR時間軸" href="javascript:__doPostBack('NTUHWeb1$QueryInPatientPersonAccountControl1$DataGridAccountList$ctl03$LinkEMRTimeLine','')">時</a></td></tr></table><script>window.calls=[];window.__doPostBack=(...args)=>calls.push(args);</script>''')
 page.add_script_tag(path=str(root/'timeline.js'))
 r=page.evaluate('()=>openTimelineEntry("null","0000001","2026/11/20")');assert r['ok'],r
 page.wait_for_timeout(200)
 assert page.evaluate('calls')==[['NTUHWeb1$QueryInPatientPersonAccountControl1$DataGridAccountList$ctl02$LinkEMRTimeLine','']]
 assert page.evaluate('()=>openTimelineEntry("null","0000001","")')['code']=='timeline_link_ambiguous'
 assert page.evaluate('()=>openTimelineEntry("null","9999999","2026/11/20")')['code']=='timeline_link'
 page.evaluate('delete window.__doPostBack');assert page.evaluate('()=>openTimelineEntry("null","0000001","2026/11/20")')['code']=='timeline_postback_missing'
 print('PASS two-row verified latest admission and exact PostBack; reject ambiguity, wrong MRN, missing function')
 page.set_content('<h1>EMR TimeLine</h1><div>虛構病人(M, 2000/01/01, 26y) 0000001</div><button id="1y">1Y</button><input id="cbstack" type="checkbox">')
 page.add_script_tag(path=str(root/'timeline.js'))
 assert page.evaluate('()=>probeTimeline("null","0000001")')['ok']
 assert page.evaluate('()=>probeTimeline("null","9999999")')['code']=='timeline_patient_mismatch'
 page.locator('div').evaluate('(e)=>e.textContent="未知表頭"');assert page.evaluate('()=>probeTimeline("null","0000001")')['code']=='timeline_header'
 print('PASS visible timeline header identity verification and rejection')
 b.close()
