from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page()
 # No network navigation: use a synthetic location only for the injected
 # function's origin/path checks while exercising the real Chromium DOM.
 origin='https://ehisaw.ntuh.gov.tw';source=(root/'er-consult.js').read_text()
 def setup(html):
  page.goto('about:blank');page.set_content(html)
 def call(mode,extra=None,time='09:00:00',date='2026-12-01'):
  return page.evaluate('''({source,args})=>new Function('location',source+';return erConsultDOM')({origin:args[1],pathname:'/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx'})(...args)''',{'source':source,'args':[mode,origin,'0000001',date,time,extra or {}]})
 # The homepage shortcut must match the supplied visible button, not the old menu.
 button='<a type="button" href="https://ehisaw.ntuh.gov.tw/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx?SESSION=SYNTHETIC" class="btn btn-danger" target="_self" onclick="event.preventDefault();window.clicked=true"> 急診醫療</a>'
 setup(button+'<a href="https://ehisaw.ntuh.gov.tw/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx" target="_self">急診醫療</a>')
 assert call('homeEntry')['ok'];page.wait_for_timeout(150);assert not page.evaluate('!!window.clicked')
 assert call('entry')['ok'];page.wait_for_timeout(150);assert page.evaluate('window.clicked')
 setup(button+button);assert call('entry')['code']=='er_consult_home_ambiguous'
 setup(button.replace('ehisaw.ntuh.gov.tw','example.invalid'));assert call('entry')['code']=='er_consult_home_button'
 setup('<div style="display:none">'+button+'</div>');assert call('entry')['code']=='er_consult_home_button'
 setup('<form onsubmit="event.preventDefault();window.clicked=true"><input id="ctl00_EmerSimplePatientList1_txtChartNo" type="text"><input type="submit" value="查詢" id="ctl00_EmerSimplePatientList1_QueryPatListButton"></form>')
 assert call('search')['ok'];page.wait_for_timeout(150);assert page.evaluate('window.clicked') and page.locator('#ctl00_EmerSimplePatientList1_txtChartNo').input_value()=='0000001'
 def patient(mrn='0000001',date='2026/12/01',second=False):
  return f'''<input id="ctl00_EmerSimplePatientList1_txtChartNo" value="0000001"><table><tr><td>{mrn}</td><td>{date} 09:00:00</td><td><a id="ctl00_EmerSimplePatientList1_PatientListGrid_ctl02_lbtnName" href="javascript:__doPostBack('ctl00$EmerSimplePatientList1$PatientListGrid$ctl02$lbtnName','')">Mock</a></td></tr>'''+('''<tr><td>0000001</td><td>2026/12/01 08:00:00</td><td><a id="ctl00_EmerSimplePatientList1_PatientListGrid_ctl03_lbtnName" href="javascript:__doPostBack('ctl00$EmerSimplePatientList1$PatientListGrid$ctl03$lbtnName','')">Mock</a></td></tr>''' if second else '')+'</table><script>function __doPostBack(id){window.clicked=id}</script>'
 setup(patient());assert call('patient')['ok'];page.wait_for_timeout(150);assert page.evaluate('window.clicked').endswith('$ctl02$lbtnName')
 setup(patient('0000002'));assert call('patient')['code']=='er_consult_patient'
 setup(patient(date='2026/11/30'));assert call('patient')['code']=='er_consult_visit_date'
 setup(patient(second=True));assert call('patient',time='08:00:00')['code']=='er_consult_visit_time';assert call('patient',{'requireTime':True})['ok'];page.wait_for_timeout(150)
 setup(patient(second=True));selected=call('patient',{'discoverLatest':True},time='',date='');assert selected=={'ok':True,'date':'2026-12-01','time':'09:00:00'};page.wait_for_timeout(150)
 setup(patient('0000002'));assert call('patient',{'discoverLatest':True},time='',date='')['code']=='er_consult_patient'
 def listing(text='Synthetic first line\nSecond line',label='Mock department'):
  return f'''<table><tr><td>{label}</td><td><a id="NTUHWeb1_NotifyDrRecord_ctl02_SelectButton" href='javascript:WebForm_DoPostBackWithOptions(new WebForm_PostBackOptions("NTUHWeb1$NotifyDrRecord$ctl02$SelectButton", "", true, "", "", false, true))'>查詢</a></td></tr></table><textarea id="NTUHWeb1_TextboxReplyContent" readonly>{text}</textarea><textarea id="NTUHWeb1_TextboxDiagnosis" readonly>Mock diagnosis</textarea><textarea id="NTUHWeb1_TextboxSuggestion" readonly>Mock suggestion</textarea><textarea id="OtherBox">DO NOT READ</textarea><script>function WebForm_PostBackOptions(){{}} function WebForm_DoPostBackWithOptions(){{window.selected=true}}</script>'''
 setup(listing());lst=call('list');assert lst['ok'];extra={'ids':lst['ids'],'id':lst['ids'][0],'signature':lst['signature']};assert call('select',extra)['ok'];page.wait_for_timeout(150);assert page.evaluate('window.selected')
 assert call('read',extra)=={'ok':True,'text':'Synthetic first line\nSecond line','diagnosis':'Mock diagnosis','suggestion':'Mock suggestion'}
 setup(listing(label='Different row'));assert call('read',extra)['code']=='er_consult_list_changed'
 setup(listing(text='MRN: 0000002'));assert call('read',extra)['code']=='er_consult_patient'
 page.goto('about:blank');page.set_content((root/'preview.html').read_text().split('<script')[0]);page.evaluate('''()=>{window.r={ok:true,status:'done',stage:'done',done:1,total:1,errors:[],records:[{type:'ER',date:'2026-12-01',sections:[{label:'Physician orders',text:'Mock ER order'}]}],examinations:[],erConsult:{status:'done',date:'2026-12-01',entries:[{text:'LOCAL CONSULT TEXT'}]}};window.chrome={runtime:{sendMessage:async()=>r}};}''');page.add_script_tag(path=str(root/'record-map.js'));page.add_script_tag(path=str(root/'preview.js'));page.wait_for_selector('#records > details:last-child');assert 'LOCAL CONSULT TEXT' in page.locator('#records').text_content();assert 'LOCAL CONSULT TEXT' in page.locator('#mapped-records').text_content();assert 'Mock ER order' in page.locator('#mapped-records').text_content()
 b.close()
 print('PASS synthetic Chromium search controls, top-row MRN/date/time checks, consult list and textarea only, changed list rejection, preview mapped for explicit import')
