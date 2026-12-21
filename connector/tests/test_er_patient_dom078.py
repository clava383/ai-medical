from pathlib import Path
from playwright.sync_api import sync_playwright
source=(Path(__file__).resolve().parents[1]/'er-consult.js').read_text()
origin='https://ehisaw.ntuh.gov.tw'
row=lambda index,name: f'''<tr><td>3604</td><td>3</td><td><a id="ctl00_EmerSimplePatientList1_PatientListGrid_ctl{index}_lbtnName" href="javascript:__doPostBack('ctl00$EmerSimplePatientList1$PatientListGrid$ctl{index}$lbtnName','')">{name}</a></td></tr>'''
header=lambda mrn,date='2026/11/30 15:18': f'<table><tr><td>姓名：Mock</td><td>病: {mrn}</td></tr><tr><td>主診斷: Mock</td><td>檢傷: {date}</td></tr></table>'
form='''<form onsubmit="event.preventDefault();window.queried=true"><input id="ctl00_EmerSimplePatientList1_txtChartNo" type="text"><input type="submit" value="查詢" id="ctl00_EmerSimplePatientList1_QueryPatListButton"></form>'''
script='''<script>function __doPostBack(id){window.clicked=id;}</script>'''
consult='<input type="submit" value="會診" id="ctl00_PatientMenu1_btnConsult" onclick="window.consulted=true">'
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page()
 def setup(html):
  page.goto('about:blank');page.set_content(html)
 def call(mode,extra=None,date='',time=''):
  return page.evaluate('''({source,args})=>new Function('location',source+';return erConsultDOM')({origin:args[1],pathname:'/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx'})(...args)''',{'source':source,'args':[mode,origin,'0000001',date,time,extra or {}]})
 setup(form+'<table id="results">'+row('02','Previous')+'</table><div id="header">'+header('0000002')+'</div>'+consult+script)
 assert call('search',{'trackStandalone':True})['ok'];page.wait_for_timeout(120)
 assert call('testPatient',{'sameDocument':True})['code']=='er_consult_query_stale'
 page.evaluate('(html)=>{document.querySelector("#results").innerHTML=html;document.querySelector("#ctl00_EmerSimplePatientList1_txtChartNo").value=""}',row('02','New')+row('03','Older'))
 assert call('testPatient',{'sameDocument':True})['ok'];page.wait_for_timeout(120);assert page.evaluate('window.clicked').endswith('$ctl02$lbtnName')
 assert call('testVisit',{'sameDocument':True})['code']=='er_consult_selected_stale'
 page.evaluate('(html)=>document.querySelector("#header").innerHTML=html',header('0000001'))
 assert call('testVisit',{'sameDocument':True})=={'ok':True,'date':'2026-11-30','time':'15:18:00'}
 assert call('testConsult',date='2026-11-30',time='15:18:00')['ok'];page.wait_for_timeout(120);assert page.evaluate('window.consulted')
 setup('<table>'+row('02','Mock')+'</table>'+script)
 assert call('testPatient',{'sameDocument':False})['ok'];page.wait_for_timeout(120)
 setup(header('0000002')+consult);assert call('testVisit',{'sameDocument':False})['code']=='er_consult_patient';assert call('testConsult',date='2026-11-30',time='15:18:00')['code']=='er_consult_patient'
 setup(header('0000001','2026/02/30 15:18')+consult);assert call('testVisit',{'sameDocument':False})['code']=='er_consult_selected_date'
 setup(header('0000001')+consult);assert call('testVisit',{'sameDocument':False})['ok'];assert call('testConsult',date='2026-11-29',time='15:18:00')['code']=='er_consult_visit_date'
 setup(form+'<table id="results"></table>'+script);assert call('search',{'trackStandalone':True})['ok'];page.wait_for_timeout(120);assert call('testPatient',{'sameDocument':True})['code']=='er_consult_patient_list';page.evaluate('(html)=>document.querySelector("#results").innerHTML=html',row('02','Mock'));assert call('testPatient',{'sameDocument':True})['ok']
 b.close()
print('PASS blank/old list, same-document updates, fresh navigation, top row, cleared input, post-selection identity and triage, mismatch and stale refusal')
