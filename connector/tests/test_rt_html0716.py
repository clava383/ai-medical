from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
source=(root/'pdf-source.js').read_text()
origin='https://mock.example.invalid'
# Synthetic course report matching the supplied template; no clinical data or credentials.
fields=['SequenceNo','BodyPart','TherapyWay','TherapyEnergy','TherapyTime','TotalDose','StartDate','EndDate','TherapyDays','BodyPartNote','BodyPart2','PartProperty']
values=['1','Synthetic site','Synthetic technique','6MV','2','400 cGy','起:2026/11/18','迄:2026/11/19','2','','M','CTV1']
def detail(n):
 return '<tr>'+''.join(f'<td><span id="r_{n}_lbl{k}">{v if k!="SequenceNo" else n}</span></td>' for k,v in zip(fields,values))+'</tr>'
report='''<div class="reportContent tabFocus"><div class="reportTitle">放射記錄摘要報告</div><div class="patientInfo"><table><tr><th>病歷號</th><td>0000001</td></tr></table></div><select id="r_ddlGroupReports"><option selected value="mock1">2026/11/18 療程 3</option><option value="mock2">2024/01/01 療程 1</option></select><table><tr><th rowspan="5">療程<span id="r_lblTherapyStage">3</span></th><th>ICD9診斷</th><th colspan="2">其他診斷</th><th colspan="2">備註</th><th>治療目的</th></tr><tr><td>Mock</td><td colspan="2"></td><td colspan="2">Synthetic note</td><td>Palliative</td></tr><tr><th>開始日期</th><th>結束日期</th><th>療程日數</th><th>主治醫師</th><th>完成治療</th><th>併發症</th></tr><tr><td><span id="r_lblMaxStageStartDate">2026/11/18</span></td><td><span id="r_lblMaxStageEndDate">2026/11/19</span></td><td>2</td><td>Mock clinician</td><td>已完成</td><td>沒有</td></tr><tr><td colspan="6"><table id="r_grvwReport">'''+detail(1)+detail(2)+'''</table></td></tr></table></div>'''
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page()

 for mode,expected in [('ok','ok'),('noengine','ok'),('mismatch','timeline_patient_mismatch'),('stale','rt_source_stale'),('wrong_course','rt_course_mismatch'),('bad_table','rt_template')]:
  page.goto('about:blank');page.set_content('<p>Mock (M,50y) 0000001</p><button id="ev"><span class="vis-item-content">放</span></button><iframe id="iframe1" srcdoc="&lt;p&gt;Empty report&lt;/p&gt;" width="800" height="600"></iframe>');page.wait_for_load_state('load')
  result=page.evaluate('''async ({source,report,mode})=>{const f=document.getElementById('iframe1'),el=document.getElementById('ev'),mrn='0000001';let clicks=0;const item={type:'Treatment',el,signature:'mock',pdfToken:'test'};el.setAttribute('data-clinical-pdf-event-v067','test');window.__clinicalTimeline040={items:[item],mrn,collect:()=>[item]};if(mode==='stale')f.contentDocument.body.innerHTML=report;el.onclick=()=>{clicks++;if(mode!=='stale')f.contentDocument.body.innerHTML=mode==='mismatch'?report.replace('0000001','0000002'):mode==='bad_table'?report.replace('r_grvwReport','wrong'):report};const fn=new Function(source+';return readPDFSource')();let now=0;const old=Date.now;Date.now=()=>now+=1200;window.fetch=()=>{throw Error('HTML must not fetch')};try{return {...await fn(location.origin,mrn,0,mode==='wrong_course'?'2026-12-01':'2026-11-18',mode!=='noengine'),clicks};}finally{Date.now=old;}}''',{'source':source,'report':report,'mode':mode})
  assert ('ok' if result.get('ok') else result['code'])==expected,(mode,result)
  assert result['clicks']==1
  if expected=='ok':
   assert result['html'] and result['date']=='2026-11-18' and result['courseEnd']=='2026-11-19'
   assert result['text'].count('總劑量：400 cGy')==2 and 'Mock clinician' not in result['text'] and '2024/01/01' not in result['text']
  print('PASS',mode)
 b.close()
