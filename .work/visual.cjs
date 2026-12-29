const {chromium}=require('playwright'), assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 try{
 const page=await browser.newPage({viewport:{width:1440,height:900}});
 const errors=[];page.on('pageerror',e=>errors.push(e.message));page.setDefaultTimeout(5000);
 await page.goto('http://127.0.0.1:5188/');
 await page.waitForSelector('.decision');
 async function check(name){
  await page.screenshot({path:'.work/'+name+'.png'});
  console.log(name,await page.locator('.decision').textContent(), await page.evaluate(()=>[document.body.scrollWidth,document.body.scrollHeight,...[...document.querySelectorAll('.path')].map(x=>[x.scrollWidth,x.clientWidth])]));
 }
 const click=async text=>page.getByRole('button',{name:text,exact:true}).click();
 const decision=async name=>page.locator('.decision',{hasText:name}).waitFor();
 await check('app');await click('证据冲突');await decision('暂不归因');await check('conflict');
 await page.locator('[data-index="1"]').click();
 await click('未知现象');await page.locator('.empty').waitFor();
 await click('清空');await click('振动异常');await click('开始推理');await decision('暂不归因');
 await click('轴承温度升高');await click('开始推理');await decision('轴承磨损');
 await click('知识库');await page.locator('[data-card="F04"]').click();await decision('温度传感器故障');
 await click('对比实验');await check('compare');
 const d=page.waitForEvent('download');await page.locator('a[download]').click();console.log((await d).suggestedFilename());
 await click('推理工作台');await page.setViewportSize({width:390,height:844});await check('mobile');
 assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})();
