const {chromium}=require('playwright'), fs=require('node:fs');
const sleep=t=>new Promise(r=>setTimeout(r,t));
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true});
 const page=await browser.newPage({viewport:{width:1440,height:960}});
 page.setDefaultTimeout(4000);
 const frames=[];let recording=true;
 try{
 await page.goto('http://127.0.0.1:5188/');
 await page.waitForSelector('.decision');
 await page.evaluate(()=>{
  const cursor=document.createElement('div'), caption=document.createElement('div');
  cursor.id='cursor';caption.id='caption';
  cursor.style='position:fixed;top:-50px;left:-50px;border:3px solid #ee7642;border-radius:50%;width:28px;height:28px;background:#ee764230;pointer-events:none;z-index:2000;box-shadow:0 0 0 2px #fff9';
  caption.style='position:fixed;bottom:0;left:0;right:0;text-align:center;font:500 23px/72px Microsoft YaHei;background:#102736;color:#fff;pointer-events:none;border-top:3px solid #4de2bf;z-index:1999';
  document.body.append(cursor,caption);
  addEventListener('mousemove',e=>{cursor.style.top=e.clientY-14+'px';cursor.style.left=e.clientX-14+'px'});
  addEventListener('mousedown',()=>cursor.animate([{transform:'scale(.65)',background:'#ee7642aa'},{transform:'scale(1.6)'},{transform:'scale(1)'}],{duration:460}));
 });
 const caption=async t=>page.evaluate(text=>document.querySelector('#caption').textContent=text,t);
 let x=400,y=165;
 const move=async (a,b,ms=500)=>{
  let t=Date.now();
  for(let s=0;s<1;){s=Math.min(1,(Date.now()-t)/ms);const u=s*s*(3-2*s);await page.mouse.move(x+(a-x)*u,y+(b-y)*u);await sleep(24)}
  x=a;y=b;
 };
 const click=async locator=>{const r=await locator.boundingBox();await move(r.x+r.width*.55,r.y+r.height*.55);await page.mouse.click(x,y);await sleep(480)};
 const button=t=>page.getByRole('button',{name:t,exact:true});
 await caption('输送线故障推理　｜　用一条记录追踪可能受影响的部件');
 fs.mkdirSync('.work/frames',{recursive:true});
 const record=(async()=>{while(recording){
   const t=Date.now();const file='frames/'+String(frames.length).padStart(5,'0')+'.jpg';
   await page.screenshot({path:'.work/'+file,type:'jpeg',quality:94});
   frames.push({t,file});await sleep(Math.max(0,70-Date.now()+t))
 }})();
 await sleep(2100);
 await move(198,312);await caption('本地 Qwen 预先将口语短语映射到标准信号');
 await move(670,465,1000);await sleep(1700);
 await caption('A* 找到从轴承温升到生产线的七跳路径');
 await move(1302,504,2200);await sleep(1200);
 await caption('切换候选项，比较同类和异类记录提供的证据');
 await click(page.locator('[data-index="1"]'));await sleep(1900);
 await click(button('线索不足'));await caption('只有振动异常时，系统暂不归因');
 await move(697,290);await sleep(1800);
 await caption('补充轴承温度升高，再次推理');
 await click(button('轴承温度升高'));await click(button('开始推理'));
 await page.locator('.decision',{hasText:'轴承磨损'}).waitFor();await sleep(2400);
 await click(button('证据冲突'));await caption('过载和打滑两组规则同时命中，系统保留判断');
 await move(715,300);await sleep(2600);
 await click(button('知识库'));await caption('知识库包含六类故障，每类有两条核心信号和两条辅助信号');
 await sleep(2300);await click(page.locator('[data-card="F03"]'));
 await caption('从知识卡载入两条信号，验证皮带张力不足的路径');
 await sleep(2900);
 await click(button('对比实验'));await caption('341 条合成测试记录中，正确归因 180 条，正确拒答 80 条');
 await move(1185,238,1200);await sleep(2600);
 await caption('引入拒答后，已答错误率从 37.20% 降至 13.46%，回答覆盖率也随之下降');
 await move(954,643,800);await sleep(900);await move(956,737,700);await sleep(2300);
 await page.evaluate(()=>window.scrollTo({top:document.body.scrollHeight,behavior:'smooth'}));await sleep(700);
 await caption('冲突组仍有 20 条误答，语义误配会让部分证据丢失');
 await sleep(3000);await page.evaluate(()=>window.scrollTo({top:0,behavior:'smooth'}));await sleep(700);
 await caption('逐条预测可下载复核。全部实验均为教学仿真。');
 const d=page.waitForEvent('download');await click(page.locator('a[download]'));await d;await sleep(1900);
 recording=false;await record;
 const t1=Date.now();console.log(frames.length,(t1-frames[0].t)/1000);
 fs.writeFileSync('.work/frames.txt',frames.map(({file,t},i)=>"file '"+file+"'\nduration "+(((frames[i+1]?.t||t1)-t)/1000).toFixed(3)).join('\n')+'\n');
 }finally{recording=false;await browser.close()}
})();
