from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']); page=b.new_page();page.goto('about:blank')
 page.set_content('''<title>Clinical AI Workspace</title><span id="his-v05-approval" data-enabled="1"></span><div id="his-current-case"><ul><li><strong>病歷號 MRN:</strong> 0000001</li><li><strong>Case ID:</strong> 11111111-1111-1111-1111-111111111111</li><li><strong>Status:</strong> Active</li></ul></div><div id="his-created-receipt"><textarea readonly></textarea></div><div id="his-import-payload"><textarea></textarea></div><div id="his-record-status">Waiting</div><button id="his-apply-records">Apply imported records</button>''')
 page.add_script_tag(path=str(root/'record-map.js'));page.add_script_tag(path=str(root/'record-import.js'))
 page.evaluate('''()=>{window.start=Date.now();window.id='11111111-1111-1111-1111-111111111111';document.querySelector('#his-created-receipt textarea').value=JSON.stringify({event:'case_created',case_id:id,mrn:'0000001',created_at:new Date().toISOString()});window.clicks=0;document.querySelector('#his-apply-records').onclick=()=>{clicks++; document.querySelector('#his-import-payload textarea').value='';document.getElementById('his-record-status').textContent='Portal Import Status｜已匯入：outpatient_notes｜略過：無';};}''')
 records=[{'type':'OPD','date':'2026-10-01','sections':[{'label':'Subjective','text':'mock latest'}]}, {'type':'Admission','admit':'2026-10-01','discharge':'2026-10-05','sections':[{'label':'出院病摘','text':'出院診斷\nMock A\n住院經過\nMock course'}]}, {'type':'ER','date':'2026-10-02','sections':[{'label':'Chief complaint','text':'mock ER'}]}, {'type':'OPD','date':'2026-08-01','sections':[{'label':'Subjective','text':'mock early'}]}, {'type':'Admission','admit':'2026-09-01','discharge':'2026-09-05','sections':[{'label':'出院病摘','text':'mock prior'}]}]
 m=page.evaluate('rs=>mapRecords(rs)',records);assert m['counts']=={'Admission':2,'OPD':2,'ER':1};assert m['records']['history_text'].startswith(m['latestAdmission']);assert m['records']['outpatient_notes'].index('mock early')<m['records']['outpatient_notes'].index('mock latest');assert len(m['latestAdmission'])>0
 print('PASS category mapping, chronology, latest admission prefix')
 records[1]['sections'].append({'label':'出院病摘','text':'another version'});assert page.evaluate('rs=>mapRecords(rs).latestAdmission',records)==''
 print('PASS ambiguous multiple discharge versions not automatically diagnosed')
 run=lambda mrn='0000001',raw=None,mode='stage': page.evaluate('([m,r,a])=>workspaceImportTarget(location.origin,m,id,r,start,a)',[mrn,raw,mode])
 assert run()['ok'];assert run('0000002')['code']=='import_case';assert run(raw='synthetic JSON')['ok'];assert page.locator('#his-import-payload textarea').input_value()=='synthetic JSON';assert page.evaluate('clicks')==0
 assert run(raw='different')['code']=='import_existing';assert run(raw='synthetic JSON')['ok']
 page.evaluate("document.getElementById('his-v05-approval').dataset.enabled='0'");assert run()['code']=='import_disabled'
 page.evaluate("document.getElementById('his-v05-approval').dataset.enabled='1';document.querySelector('#his-current-case li:nth-child(2)').lastChild.textContent=' 22222222-2222-2222-2222-222222222222'");assert run()['code']=='import_case'
 print('PASS registered destination approval, case and MRN verification, existing draft protection; staging does not submit')
 page.evaluate("document.querySelector('#his-current-case li:nth-child(2)').lastChild.textContent=' 11111111-1111-1111-1111-111111111111'")
 assert not run(mode='verify')['applied'];assert run(raw='wrong',mode='apply')['code']=='import_existing';assert run(mrn='0000002',raw='synthetic JSON',mode='apply')['code']=='import_case';assert page.evaluate('clicks')==0
 page.evaluate("document.getElementById('his-apply-records').disabled=true");assert run(raw='synthetic JSON',mode='apply')['code']=='import_form'
 page.evaluate("document.getElementById('his-apply-records').disabled=false");assert run(raw='synthetic JSON',mode='apply')['submitted'];assert run(mode='verify')['applied'];assert page.evaluate('clicks')==1
 assert run(raw='synthetic JSON',mode='apply')['code']=='import_existing';assert page.evaluate('clicks')==1
 print('PASS validated one-click submit and success receipt; disabled or changed payload cannot submit')
 b.close()
