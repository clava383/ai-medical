from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
source=(root/'er-consult.js').read_text()
ward='https://ihisaw.ntuh.gov.tw/WebApplication/InPatient/Ward/RedirectToNewMenuLayout.aspx'
portal='https://portal.ntuh.gov.tw/General/Redirect.aspx'
css='<style>.dropdown-menu{display:none} li:hover > ul.dropdown-menu{display:block} ul{list-style:none}</style>'
menu=f'''<ul><li><a class="dropdown-toggle" data-toggle="dropdown" href="#">醫療系統</a><ul class="dropdown-menu"><li><a href="#">診間病房</a><ul class="dropdown-menu"><li><a id="ward" href="{ward}" target="_self" onclick="event.preventDefault();window.clicked=true">病房作業</a></li></ul></li></ul></li></ul>'''
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page()
 def setup(html):
  page.goto('about:blank');page.set_content(html);page.mouse.move(1200,650)
 def call(mode,origin='https://portal.ntuh.gov.tw',path='/General/NewRedirect.aspx'):
  return page.evaluate('''({source,mode,origin,path})=>new Function('location',source+';return erConsultDOM')({origin,pathname:path})(mode,origin,'','','',{})''',{'source':source,'mode':mode,'origin':origin,'path':path})
 setup(css+menu)
 for mode in ['wardMenuMedical','wardMenuSub','wardMenuEntry']:
  assert call(mode)['ok'],mode
  page.wait_for_timeout(130)
 assert page.evaluate('window.clicked')
 for invalid in [menu.replace('id="ward"','id="ward" aria-disabled="true"'),menu.replace(ward,'https://example.invalid/'),menu.replace('診間病房','其他'),menu.replace('id="ward"','id="ward" style="display:none"')]:
  setup(css+invalid);assert not call('wardMenuEntry')['ok'];page.wait_for_timeout(130);assert not page.evaluate('!!window.clicked')
 origin='https://ehisaw.ntuh.gov.tw';path='/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx'
 link=f'<a href="{portal}" onclick="event.preventDefault();window.clicked=true">Portal</a>'
 setup(link);assert call('erHome',origin,path)['ok'];page.wait_for_timeout(130);assert page.evaluate('window.clicked')
 setup(link+link);assert not call('erHome',origin,path)['ok']
 setup(link.replace(portal,'https://example.invalid/'));assert not call('erHome',origin,path)['ok']
 setup(link);assert not call('erHome',origin,'/consult')['ok']
 setup('<img id="PortalImg" width="20" height="20" onclick="window.clicked=true">');assert not call('home','https://ihisaw.ntuh.gov.tw','/EMRTimeLine.aspx')['ok']
 b.close()
 print('PASS ward hover link, denied/foreign/ambiguous links rejected, ER Portal return, timeline excluded')
