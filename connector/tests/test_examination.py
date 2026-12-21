from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
# Entirely synthetic cases, matching only observed layout. No actual patient data.
lab='''<fieldset><legend><h3>Mock Lab</h3></legend><fieldset><legend><h3>BLOOD</h3></legend><table class="AccumulationSheet" id="1"><thead><tr><th rowspan="2">(1/1)</th></tr><tr><th class="Item">Na(mmol/L)</th><th class="Item">K(mmol/L)</th><th class="Item">New Test()</th></tr></thead><tbody><tr><th><span title="SAMPLE-1">2026/12/01 09:00</span></th><td></td><td><span class="below" title="參考值: 3.5-5.1">3.2</span></td><td><span>Negative</span></td></tr><tr><th><span title="SAMPLE-2">2026/12/01 10:00</span></th><td><span>0</span></td><td><span>&gt;5</span></td><td><span>-</span></td></tr></tbody></table></fieldset></fieldset>
<fieldset><legend><h3>BLOOD Peripheral</h3></legend><div class="LoInDateNo">檢體編號:MOCK-A</div><table class="AccumulationSheet BacteriaSheet LabBactericalBlock" id="1"><thead><tr><th rowspan="2">(1/1)</th></tr><tr><th class="Item"><span title="MOCK-A">2026/12/01 09:00</span></th></tr></thead><tbody><tr><th>Culture #1(*)</th><td><span title="報告時間: 2026/12/03 09:00\n說明: Time To Positive: 10 hrs">Mock organism A</span></td></tr><tr><th>Culture #2(*)</th><td><span title="報告時間: 2026/12/03 09:00">Mock organism B</span></td></tr></tbody></table><table class="labAntiBiotic"><tbody><tr><th rowspan="2">Antibiotic</th><th colspan="3"><span acmgrpseqno="1">Culture #1</span></th><th colspan="3"><span acmgrpseqno="2">Culture #2</span></th></tr><tr><th>S/I/R</th><th>MIC</th><th>Note</th><th>S/I/R</th><th>MIC</th><th>Note</th></tr><tr><td>Mock drug 1</td><td>S</td><td>&lt;=1</td><td></td><td>R</td><td>&gt;=64</td><td>Mock note</td></tr><tr><td colspan="7">Legend only</td></tr></tbody></table><div class="LoInDateNo">檢體編號:MOCK-B</div><table class="AccumulationSheet BacteriaSheet"><thead><tr><th></th><th class="Item"><span title="MOCK-B">2026/12/01 09:00</span></th></tr></thead><tbody><tr><th>Culture #1(*)</th><td><span>No growth</span></td></tr></tbody></table></fieldset>'''
def imaging(name='CT mock',find='Mock findings',imp='Mock impression',status='正式報告'):
 return f'''<table id="mock_tblDisplay"><tbody><tr><td><span id="mock_lblExamDate">2026/12/02</span><span id="mock_lblOrderDesc">{name}</span><span id="mock_lblOldAccessNo">MOCK-IMG</span><span id="mock_lblFormalVersion">1</span><span id="mock_lblStatus">{status}</span></td></tr><tr><td><textarea id="mock_TextBox1">{find}</textarea><div class="textarea-size">{find}</div><textarea id="mock_TextBox2">{imp}</textarea></td></tr></tbody></table>'''
pathology='''<table id="mock_tblDisplay"><tbody><tr><td><span id="mock_lblPathCode">MOCK-PATH</span><span id="mock_lblSpecimenGetDate">2026/12/01 00:00</span><span id="mock_lblReportDate">2026/12/03 14:00</span><span id="mock_lblTissue">Mock specimen</span><span id="mock_lblBedDiagnosis">Mock clinical diagnosis</span><span id="mock_lblMalignancy">MALIGNANCY</span><textarea id="mock_TextBox2">Mock complete report\nIHC: mock</textarea><div class="textarea-size">Mock complete report</div></td></tr></tbody></table>'''
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page();page.goto('about:blank');page.set_content('<body></body>');page.add_script_tag(path=str(root/'examination.js'))
 def parse(html,kind):
  return page.evaluate('([html,k])=>__clinicalExamination060.parse(new DOMParser().parseFromString(html,"text/html"),k,"0000001")',[html,kind])
 r=parse(lab,'Lab');assert r['ok'] and not r['warnings'],r
 regular=[x for x in r['examinations'] if x['type']=='Lab'];cult=[x for x in r['examinations'] if x['type']=='Culture'];assert len(regular)==5 and len(cult)==3,r
 assert 'K(mmol/L): 3.2' in regular[0]['sections'][0]['text'] and 'New Test(): Negative' in regular[1]['sections'][0]['text']
 assert 'Na(mmol/L): 0' in regular[2]['sections'][0]['text'];assert 'Mock drug 1 | S | <=1' in cult[0]['sections'][1]['text'];assert 'Mock drug 1 | R | >=64' in cult[1]['sections'][1]['text'];assert len(cult[2]['sections'])==2 and '沒藥敏' in cult[2]['sections'][1]['text']
 print('PASS dynamic LAB headers, sparse cells, zero/text/comparator results, culture transpose, same-time samples, multiple organism-specific susceptibility groups')
 for n in ['CXR mock','KUB mock','CT mock','MRI mock']:
  r=parse(imaging(n),'Imaging');assert r['ok'] and not r['warnings'] and r['examinations'][0]['sections'][0]['text'].count('Mock findings')==1,r
 assert parse(imaging(find='',imp='',status='待判讀'),'Imaging')['warnings']==[]
 assert parse(imaging(imp=''),'Imaging')['warnings']==[]
 r=parse(pathology,'Pathology');assert r['ok'] and 'MALIGNANCY' in r['examinations'][0]['sections'][0]['text'] and r['examinations'][0]['sections'][0]['text'].count('Mock complete report')==1
 assert parse(pathology,'Imaging')['code']=='exam_template_unknown';assert parse('<div class="patientInfo"><table><tr><th>病歷號</th><td>9999999</td></tr></table></div>'+pathology,'Pathology')['code']=='timeline_patient_mismatch'
 assert parse('<div class="patientInfo">Mock [禁]</div>'+pathology,'Pathology')['ok']
 assert parse('<div class="patientInfo">Mock [禁] 限制查閱</div>'+pathology,'Pathology')['code']=='restricted'
 print('PASS standalone exam display marker; explicit restriction blocked')
 print('PASS generic imaging template, pending/blank impression, pathology classification, malignancy and complete text, mismatched MRN blocked')
 # Integration: existing timeline plus new exam events, one PDF event deferred.
 page.set_content('''<button id="1y">1Y</button><input type="checkbox" id="cbstack"><div id="items"></div><iframe id="iframe1"></iframe>''');page.add_script_tag(path=str(root/'timeline.js'));page.add_script_tag(path=str(root/'examination.js'))
 page.evaluate('''([a,b,c])=>{for(const [label,html] of [['驗',a],['影核',b],['病',c],['電','PDF not accessed']]){const e=document.createElement('div');e.className='vis-item vis-box darkblue';const x=document.createElement('div');x.className='vis-item-content';x.textContent=label;e.append(x);e.onclick=()=>{document.getElementById('iframe1').srcdoc=html;};document.getElementById('items').append(e);}}''',[lab,imaging(),pathology]);r=page.evaluate('()=>prepareTimeline(location.origin,"0000001",{year:"2025-12-11",today:"2026-12-11"},true)');assert r['ok'] and [x['type'] for x in r['events']]==['Lab','Imaging','Pathology'] and r['deferredPDF']==1,r
 for i in range(3):
  r=page.evaluate('i=>__clinicalExamination060.read(location.origin,"0000001",i)',i);assert r['ok'],r
 page.evaluate('''()=>{document.querySelector('.vis-item').onclick=()=>{};let n=Date.now();Date.now=()=>n+=2000}''');r=page.evaluate('()=>__clinicalExamination060.read(location.origin,"0000001",0)');assert r['code']=='exam_record_timeout',r
 print('PASS timeline event classification, PDF deferred, iframe updates and stale iframe rejection')
 b.close()
