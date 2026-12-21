"""Synthetic culture/antibiogram examples; no real patient data."""
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]

def culture(labels, stamps=('2026/12/14 01:08',), sample='MOCK-SPEC'):
    return '<div class="LoInDateNo">'+sample+'</div><table class="AccumulationSheet BacteriaSheet"><thead><tr><th>(1/1)</th>'+''.join(f'<th class="Item">{s}</th>' for s in stamps)+'</tr></thead><tbody>'+''.join('<tr><th>'+name+'</th>'+''.join(f'<td><span title="報告時間: 2026/12/15 0{i+1}:00">{result}</span></td>' for i in range(len(stamps)))+'</tr>' for name,result in labels)+'</tbody></table>'

def anti(groups, vals, spans=True):
    return '<table class="labAntiBiotic"><tbody><tr><th rowspan="2">Antibiotic</th>'+''.join('<th colspan="3">'+(f'<span acmgrpseqno="{i+1}">{g}</span>' if spans else g)+'</th>' for i,g in enumerate(groups))+'</tr><tr>'+ '<th>(S,I,R)</th><th>MIC(ug/mL)</th><th>Note</th>'*len(groups)+'</tr><tr><td>Drug A</td>'+''.join('<td>'+v+'</td>' for v in vals)+'</tr><tr><td colspan="'+str(1+3*len(groups))+'">Legend</td></tr></tbody></table>'
labels=[('ID+DS Sputum Culture #1(*)','Organism A 3+'),('ID+DS Sputum Culture #2(*)','Gram pos. coccus 1+')]
with sync_playwright() as p:
    b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']); page=b.new_page();page.add_script_tag(path=str(root/'examination.js'));page.add_script_tag(path=str(root/'record-map.js'))
    def parse(html): return page.evaluate('h=>__clinicalExamination060.parse(new DOMParser().parseFromString(h,"text/html"),"Lab","0000001")',html)
    def txt(r,i): return '\n'.join(s['text'] for s in r['examinations'][i]['sections'])
    for spans in (True,False):
        r=parse(culture(labels)+anti(['ID+DS Sputum Culture #1'],['S','&lt;=1',''],spans)); assert not r['warnings'] and len(r['examinations'])==2,r
        assert 'Drug A | S | <=1' in txt(r,0) and '沒藥敏' in txt(r,1) and 'Drug A' not in txt(r,1)
        mapped=page.evaluate('r=>mapRecords([],r.examinations)',r);assert '沒藥敏' in mapped['records']['labs'] and 'Drug A | S | <=1' in mapped['records']['labs']
    print('PASS one antibiogram for two isolates, plain and span headers, Workspace mapping')
    r=parse(culture(labels)+anti(['#2'],['R','8','']));assert not r['warnings'] and '沒藥敏' in txt(r,0) and 'Drug A | R | 8' in txt(r,1)
    r=parse(culture(labels)+anti(['ID+DS Sputum Culture # 2','ID+DS Sputum Culture#1'],['R','8','','','2','']));assert not r['warnings'] and 'Drug A | — | 2' in txt(r,0) and 'Drug A | R | 8' in txt(r,1)
    r=parse(culture(labels)+anti(['#1','#2'],['S','1','','','','']));assert not r['warnings'] and '沒藥敏' in txt(r,1)
    r=parse(culture(labels));assert not r['warnings'] and all('沒藥敏' in txt(r,i) for i in range(2))
    r=parse(culture(labels)+anti(['#1'],['S','1',''])+culture(labels,sample='MOCK-OTHER'));assert not r['warnings'] and '沒藥敏' in txt(r,2)
    print('PASS group order, numbered-only unique match, blank SIR with MIC, empty group, no table, no cross-specimen assignment')
    r=parse(culture([('Culture #1(*)','Organism A'),('Culture #10(*)','Organism B')])+anti(['#10'],['R','8','']));assert not r['warnings'] and '沒藥敏' in txt(r,0) and 'Drug A | R | 8' in txt(r,1)
    r=parse(culture([('Culture A #1(*)','Organism A'),('Culture B #1(*)','Organism B')])+anti(['#1'],['S','1','']));assert 'exam_anti_unlinked' in r['warnings'] and all('藥敏對應未確認' in '\n'.join(s['text'] for s in x['sections']) for x in r['examinations'] if x['sections'][0]['label']=='Culture')
    r=parse(culture(labels)+anti(['ID+DS Sputum Culture #1'],['S','1','']).replace('<td>1</td>',''));assert 'exam_anti_layout' in r['warnings'] and all('藥敏對應未確認' in txt(r,i) for i in range(2))
    r=parse(culture(labels,('2026/12/14 01:08','2026/12/14 03:00'))+anti(['#1'],['S','1','']));assert 'exam_anti_unlinked' in r['warnings']
    assert not any(s['label']=='Antibiotic susceptibility' and 'Drug A' in s['text'] for x in r['examinations'] for s in x['sections'])
    print('PASS #1 vs #10, ambiguous labels, malformed rows, multi-date ambiguity not guessed')
    b.close()
