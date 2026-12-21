from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
source=(root/'er-consult.js').read_text()
base='https://ehisaw.ntuh.gov.tw/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx'
menu='''<ul><li><a class="dropdown-toggle" data-toggle="dropdown" href="#" onclick="event.preventDefault();window.medClicks=(window.medClicks||0)+1;document.getElementById('med').hidden=false">醫療系統 <span class="caret"></span></a><ul id="med" hidden><li><a href="#" onclick="event.preventDefault();window.emClicks=(window.emClicks||0)+1;document.getElementById('em').hidden=false">急診系統 </a><ul id="em" hidden><li><a href="'''+base+'''" target="_self" onclick="event.preventDefault();window.entry=(window.entry||0)+1">急診醫療</a></li></ul></li></ul></li></ul>'''
shortcut=f'<a class="btn btn-danger" type="button" target="_self" href="{base}" onclick="event.preventDefault();window.shortcut=true">急診醫療</a>'
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page()
 def setup(html):
  page.goto('about:blank');page.set_content(html)
 def call(mode,origin='https://portal.ntuh.gov.tw'):
  return page.evaluate('''({source,mode,origin})=>new Function('location',source+';return erConsultDOM')({origin,pathname:'/General/NewRedirect.aspx'})(mode,origin,'0000001','','',{})''',{'source':source,'mode':mode,'origin':origin})
 for html in [menu,menu+shortcut]:
  setup(html);assert call('menuEntry')['code']=='er_consult_menu_emergency';assert call('menuMedical')['ok'];page.wait_for_timeout(120)
  assert call('menuMedical')['ok'];page.wait_for_timeout(120);assert page.evaluate('window.medClicks')==1
  assert call('menuEntry')['code']=='er_consult_menu_entry';assert call('menuEmergency')['ok'];page.wait_for_timeout(120)
  assert call('menuEmergency')['ok'];page.wait_for_timeout(120);assert page.evaluate('window.emClicks')==1
  assert call('menuEntry')['ok'];page.wait_for_timeout(120);assert page.evaluate('window.entry')==1;assert not page.evaluate('!!window.shortcut')
 setup(shortcut);assert call('menuMedical')['code']=='er_consult_menu_medical'
 setup(menu+menu);assert call('menuMedical')['code']=='er_consult_menu_ambiguous'
 setup(menu.replace(' hidden','').replace(base,'https://example.invalid/'));assert call('menuEntry')['code']=='er_consult_menu_entry'
 setup(menu.replace(' hidden',''));assert call('menuMedical','https://example.invalid')['code']=='er_consult_origin'
 b.close()
 print('PASS menu route without shortcut, with shortcut, hidden controls, pre-open menus, ambiguity, wrong origin/endpoint')
