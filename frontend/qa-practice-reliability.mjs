// Real app/router/Supabase SDK, all backend requests intercepted. No real accounts.
import puppeteer from 'puppeteer'
import { createServer } from 'node:http'
import { readFile, writeFile, mkdir } from 'node:fs/promises'
import { join, extname } from 'node:path'
const output = process.env.QA_EVIDENCE || '/tmp/evater-practice-evidence'
await mkdir(output, { recursive: true })
const server = createServer(async (req,res) => {
  let path = new URL(req.url,'http://local').pathname, data
  try { data = await readFile(join('dist',path)) } catch { path='/index.html'; data=await readFile('dist/index.html') }
  res.setHeader('Content-Type', ({'.js':'application/javascript','.css':'text/css','.png':'image/png','.html':'text/html','.svg':'image/svg+xml'})[extname(path)] || 'application/octet-stream')
  res.end(data)
})
await new Promise(r=>server.listen(0,'127.0.0.1',r))
const origin=`http://127.0.0.1:${server.address().port}`
const browser=await puppeteer.launch({executablePath:'/usr/bin/google-chrome',headless:true,args:['--no-sandbox']})
const results=[], unexpected=[], pageErrors=[]
const user={id:'00000000-0000-4000-8000-000000000099',email:'fixture@example.invalid',aud:'authenticated',role:'authenticated',created_at:'2026-11-01T00:00:00Z',app_metadata:{provider:'email'},user_metadata:{}}
const session={access_token:'fixture-not-a-real-token',refresh_token:'fixture-not-a-real-refresh-token',expires_at:Math.floor(Date.now()/1000)+3600,expires_in:3600,token_type:'bearer',user}
const key='sb-qfxrfwgipsygoozlnkwb-auth-token'
const assert=(x,m)=>{if(!x)throw Error(m)}
const click=async(page,text)=>{const h=await page.evaluateHandle(t=>[...document.querySelectorAll('button')].find(b=>b.textContent.includes(t)),text);assert(h.asElement(),'No button '+text);await h.asElement().click()}
const chapter={id:'22222222-2222-4222-8222-222222222222',sequence_number:1,title:'Exploring the Investigative World of Science'}
const question={id:'fixture-question',concept_id:'fixture-concept',question_type:'mcq_single',question_text:'Local fixture: Which number is even?',options:[{id:'A',text:'Two'},{id:'B',text:'Three'}],difficulty:'easy',cognitive_level:'recall',skill_tags:[],misconception_tags:[],question_style:'direct',estimated_time_seconds:30,maximum_marks:1}
const test={test_id:'fixture-test',block_number:1,block_size:1,question_count:1,questions:[question],routing:{difficulty:'easy',focus_concept_ids:[],status:'on_track'}}
const result={test_id:'fixture-test',block_number:1,block_score:1,block_total:1,percentage:100,results:[{question_id:question.id,is_correct:true,marks_awarded:1,maximum_marks:1,selected_option_id:'A',correct_option_id:'A'}],mastery_updates:[],next_block:null,completed:true}
try {
for(const width of [320,390,1280])for(const scenario of ['start-success','chapters-retry','start-retry','submit-retry','submit-unauthorized','slow-start','slow-submit','revoked']){
 const context=await browser.createBrowserContext(),page=await context.newPage();await page.setViewport({width,height:900});page.setDefaultTimeout(5000)
 let starts=0,submits=0,chapters=0;const payloads=[]
 page.on('pageerror',e=>pageErrors.push(e.message));await page.evaluateOnNewDocument((k,s)=>localStorage.setItem(k,JSON.stringify(s)),key,session)
 await page.setRequestInterception(true)
 page.on('request',async r=>{
  const u=new URL(r.url());if(u.origin===origin)return r.continue();if(['data:','blob:'].includes(u.protocol))return r.continue()
  const headers={'access-control-allow-origin':'*','access-control-allow-headers':'*','access-control-allow-methods':'GET,POST,OPTIONS','x-supabase-api-version':'2024-01-01','access-control-expose-headers':'x-supabase-api-version'}
  const respond=(status,body)=>r.respond({status,headers,contentType:'application/json',body:JSON.stringify(body)})
  if(r.method()==='OPTIONS')return r.respond({status:204,headers})
  if(u.hostname.endsWith('.supabase.co')){
   if(u.pathname==='/auth/v1/user')return scenario==='revoked'?respond(403,{code:'session_not_found',msg:'Session from session_id claim in JWT does not exist'}):respond(200,user)
   if(u.pathname==='/rest/v1/Users')return respond(200,{id:'fixture-profile',created_by:user.id,name:'Fixture Learner',user_name:'Fixture Learner',email:user.email,grade:8,credits:100,school:'Fixture School'})
   if(u.pathname.startsWith('/rest/v1/'))return respond(200,[])
  }
  if(u.hostname.endsWith('.modal.run')){
   if(u.pathname==='/api/v1/chapters'){chapters++;return scenario==='chapters-retry'&&chapters===1?respond(503,{detail:'Fixture chapters unavailable'}):respond(200,{chapters:[chapter]})}
   if(u.pathname==='/api/v1/tests'){starts++;payloads.push(JSON.parse(r.postData()));if(scenario==='slow-start')await new Promise(r=>setTimeout(r,1000));return scenario==='start-retry'&&starts===1?respond(503,{detail:'Fixture start unavailable'}):respond(200,test)}
   if(u.pathname.endsWith('/submit')){submits++;payloads.push(JSON.parse(r.postData()));if(scenario==='slow-submit')await new Promise(r=>setTimeout(r,1000));if(submits===1&&['submit-retry','submit-unauthorized'].includes(scenario))return respond(scenario==='submit-unauthorized'?401:503,{detail:scenario==='submit-unauthorized'?'Fixture session expired':'Fixture submit unavailable'});return respond(200,result)}
   return respond(200,[])
  }
  if(['fonts.googleapis.com','fonts.gstatic.com'].includes(u.hostname))return r.abort();unexpected.push({scenario,host:u.hostname,path:u.pathname});return r.abort()
 })
 try{
  await page.goto(origin+'/practice',{waitUntil:'networkidle0'})
  if(scenario==='revoked'){await page.waitForSelector('input[type=email]');assert(new URL(page.url()).pathname==='/auth','Revoked session not redirected');}
  else{
   if(scenario==='chapters-retry'){await page.waitForFunction(()=>document.body.innerText.includes('Fixture chapters unavailable'));await click(page,'Retry')}
   await page.waitForFunction(()=>[...document.querySelectorAll('button')].some(b=>b.textContent.includes('Start Practice')&&!b.disabled));await click(page,'Start Practice')
   if(scenario==='slow-start'){await page.waitForFunction(()=>[...document.querySelectorAll('button')].find(b=>b.textContent.includes('Start Practice'))?.disabled);await new Promise(r=>setTimeout(r,50));assert(starts===1,'Expected exactly one in-flight start');await page.screenshot({path:join(output,`${width}-${scenario}.png`),fullPage:true})}
   if(scenario==='start-retry'){await page.waitForFunction(()=>document.body.innerText.includes('Fixture start unavailable'));await click(page,'Start Practice')}
   await page.waitForFunction(()=>document.body.innerText.includes('Local fixture: Which number is even?'))
   await click(page,'Two');await click(page,'Finish test')
   if(scenario==='slow-submit'){await page.waitForFunction(()=>document.body.innerText.includes('Scoring your answers'));await page.screenshot({path:join(output,`${width}-${scenario}.png`),fullPage:true});assert(submits===1,'Expected exactly one in-flight submit');assert(await page.evaluate(()=>[...document.querySelectorAll('button')].find(b=>b.textContent.includes('Finish test'))?.disabled),'Finish remained enabled during scoring')}
   if(['submit-retry','submit-unauthorized'].includes(scenario)){await page.waitForFunction(()=>document.body.innerText.includes('Fixture submit unavailable')||document.body.innerText.includes('Fixture session expired'));assert(await page.evaluate(()=>document.body.innerText.includes('Local fixture: Which number is even?')),'Lost question on failure');await page.screenshot({path:join(output,`${width}-${scenario}.png`),fullPage:true});await click(page,'Finish test')}
   await page.waitForFunction(()=>document.body.innerText.toLowerCase().includes('test complete'));assert(starts===(scenario==='start-retry'?2:1),'Wrong start count');assert(submits===(['submit-retry','submit-unauthorized'].includes(scenario)?2:1),'Wrong submit count');assert(payloads.filter(p=>p.answers).every(p=>p.answers[0].answer==='A'),'Answer lost/changed')
  }
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'Horizontal overflow');if(scenario==='start-success'||scenario==='revoked')await page.screenshot({path:join(output,`${width}-${scenario}.png`),fullPage:true});results.push({width,scenario,status:'PASS',starts,submits,chapters});console.log(width,scenario,'PASS')
 }catch(e){results.push({width,scenario,status:'FAIL',reason:e.message,starts,submits,chapters});console.log(width,scenario,'FAIL',e.message);await page.screenshot({path:join(output,`${width}-${scenario}-FAIL.png`),fullPage:true})}
 await context.close()
}
}finally{await browser.close();server.close();await writeFile(join(output,'results.json'),JSON.stringify({results,unexpected,pageErrors},null,2));console.log(JSON.stringify({results,unexpected,pageErrors},null,2))}
if(results.some(r=>r.status!=='PASS')||unexpected.length||pageErrors.length)process.exitCode=1
