from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1]
source=(root/'er-consult.js').read_text()
entry='https://ehisaw.ntuh.gov.tw/WebApplication/Emergency/EmergencyConfirmDiagnosisOrder.aspx'
css='''<style>.dropdown-menu{display:none} li:hover > ul.dropdown-menu{display:block} ul{list-style:none} </style>'''
menu=f'''<ul><li id="medrow"><a class="dropdown-toggle" data-toggle="dropdown" href="#">醫療系統 <span class="caret"></span></a><ul id="top" class="dropdown-menu"><li id="emrow"><a href="#">急診系統 </a><ul id="sub" class="dropdown-menu"><li><a id="entry" href="{entry}" target="_self" onclick="event.preventDefault();window.entryCount=(window.entryCount||0)+1">急診醫療</a></li></ul></li></ul></li></ul>'''
shortcut=f'<a class="btn btn-danger" href="{entry}" target="_self" onclick="event.preventDefault();window.shortcut=true">急診醫療</a>'
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox','--disable-dev-shm-usage']);page=b.new_page()
 def setup(html):
  page.goto('about:blank');page.set_content(html);page.mouse.move(1200,650)
 def call(mode):
  return page.evaluate('''({source,mode})=>new Function('location',source+';return erConsultDOM')({origin:'https://portal.ntuh.gov.tw',pathname:'/General/NewRedirect.aspx'})(mode,'https://portal.ntuh.gov.tw','0000001','','',{})''',{'source':source,'mode':mode})
 def run():
  for mode in ['menuMedical','menuEmergency','menuEntry']:
   result=call(mode); assert result['ok'], (mode,result);page.wait_for_timeout(130)
  return result
 # Pure CSS :hover without a real pointer move into either menu.
 setup(css+menu+shortcut);assert not page.locator('#entry').is_visible();assert run()['via']=='hover-menu-link';assert page.evaluate('window.entryCount')==1;assert not page.locator('#entry').is_visible();assert not page.evaluate('!!window.shortcut')
 # Actual mouse hover produces visible menus; the visible link is preferred.
 setup(css+menu);page.locator('#medrow > a').hover();page.locator('#emrow > a').hover();assert page.locator('#entry').is_visible();assert 'via' not in run();assert page.evaluate('window.entryCount')==1
 # JS hover-only menu with no click handler or CSS hover rule.
 js_menu=menu.replace('id="medrow"','id="medrow" onmouseenter="document.querySelector(\'#top\').hidden=false"').replace('id="emrow"','id="emrow" onmouseenter="document.querySelector(\'#sub\').hidden=false"').replace('id="top"','id="top" hidden').replace('id="sub"','id="sub" hidden')
 setup(js_menu);assert run()['ok'];assert page.evaluate('window.entryCount')==1
 # Explicit hiding or denial is not ordinary CSS menu collapse.
 for blocked in [menu.replace('id="sub"','id="sub" hidden'),menu.replace('id="sub"','id="sub" aria-hidden="true"'),menu.replace('id="entry"','id="entry" aria-disabled="true"'),menu.replace('id="entry"','id="entry" style="display:none"'),menu.replace('id="sub"','id="sub" class="hidden"'),menu.replace(entry,'https://example.invalid/'),menu.replace('id="entry"','id="entry" class="btn"'),menu.replace('id="sub"','id="sub" inert')]:
  setup(css+blocked);assert not call('menuEntry')['ok'];page.wait_for_timeout(100);assert not page.evaluate('!!window.entryCount')
 # CSS display:none with no hover rule is not an accessible collapsed menu.
 setup('<style>.dropdown-menu{display:none}</style>'+menu);assert not call('menuEntry')['ok']
 # An ambiguous pair of same destinations must not be activated.
 setup(css+menu.replace('</li></ul></li></ul>',f'<li><a href="{entry}" target="_self">急診醫療</a></li></li></ul></li></ul>',1));assert not call('menuEntry')['ok']
 b.close()
 print('PASS pure CSS hover route, real pointer hover, JS hover-only, red shortcut ignored, explicit restriction/unknown/ambiguous routes rejected')
